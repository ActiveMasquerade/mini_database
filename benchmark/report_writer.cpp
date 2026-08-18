#include "report_writer.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <sys/resource.h>

namespace vectorlite::bench {
namespace {

// --- A very small JSON reader ------------------------------------------------
//
// Google Benchmark's output is machine-generated and shallow: an object with a
// "benchmarks" array of flat objects whose values are strings or numbers. A
// dependency for that would be hard to justify under SPEC 22.9, and this parser
// only has to be right about the subset that appears there — which is checked
// by report_writer_test against real captured output.

class JsonReader {
 public:
  explicit JsonReader(std::string_view text) : text_(text) {}

  // Advances to just past the next `"key":` at the current nesting level or
  // deeper, returning false at end of input.
  [[nodiscard]] bool Ok() const noexcept { return position_ <= text_.size(); }

  void SkipSpace() {
    while (position_ < text_.size() &&
           std::isspace(static_cast<unsigned char>(text_[position_])) != 0) {
      ++position_;
    }
  }

  [[nodiscard]] char Peek() {
    SkipSpace();
    return position_ < text_.size() ? text_[position_] : '\0';
  }

  bool Consume(char expected) {
    if (Peek() != expected) {
      return false;
    }
    ++position_;
    return true;
  }

  // Reads a JSON string, resolving the escapes Google Benchmark can emit.
  [[nodiscard]] std::optional<std::string> ReadString() {
    if (!Consume('"')) {
      return std::nullopt;
    }
    std::string out;
    while (position_ < text_.size()) {
      const char c = text_[position_++];
      if (c == '"') {
        return out;
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (position_ >= text_.size()) {
        return std::nullopt;
      }
      const char escape = text_[position_++];
      switch (escape) {
        case 'n':
          out.push_back('\n');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 'u':
          // Not produced by Google Benchmark; kept as-is rather than guessed
          // at.
          out.append("\\u");
          break;
        default:
          out.push_back(escape);
          break;
      }
    }
    return std::nullopt;
  }

  // Skips one complete value, whatever its type. This is what lets the reader
  // ignore the parts of the output it has no use for without understanding
  // them.
  bool SkipValue() {
    switch (Peek()) {
      case '"':
        return ReadString().has_value();
      case '{':
        return SkipContainer('{', '}');
      case '[':
        return SkipContainer('[', ']');
      case '\0':
        return false;
      default: {
        const std::size_t start = position_;
        while (position_ < text_.size() && text_[position_] != ',' &&
               text_[position_] != '}' && text_[position_] != ']') {
          ++position_;
        }
        return position_ > start;
      }
    }
  }

  // Reads one flat object as key/value pairs, with values kept as text. Nested
  // objects and arrays are skipped, since no benchmark field uses them.
  [[nodiscard]] std::optional<std::vector<std::pair<std::string, std::string>>>
  ReadFlatObject() {
    if (!Consume('{')) {
      return std::nullopt;
    }
    std::vector<std::pair<std::string, std::string>> fields;
    if (Consume('}')) {
      return fields;
    }
    while (true) {
      auto key = ReadString();
      if (!key.has_value() || !Consume(':')) {
        return std::nullopt;
      }
      if (Peek() == '"') {
        auto value = ReadString();
        if (!value.has_value()) {
          return std::nullopt;
        }
        fields.emplace_back(std::move(*key), std::move(*value));
      } else if (Peek() == '{' || Peek() == '[') {
        if (!SkipValue()) {
          return std::nullopt;
        }
      } else {
        SkipSpace();
        const std::size_t start = position_;
        if (!SkipValue()) {
          return std::nullopt;
        }
        fields.emplace_back(std::move(*key), std::string(text_.substr(
                                                 start, position_ - start)));
      }
      if (Consume(',')) {
        continue;
      }
      return Consume('}') ? std::optional(std::move(fields)) : std::nullopt;
    }
  }

  // Positions the reader at the value of a top-level key.
  bool SeekTopLevelKey(std::string_view key) {
    if (!Consume('{')) {
      return false;
    }
    while (true) {
      auto name = ReadString();
      if (!name.has_value() || !Consume(':')) {
        return false;
      }
      if (*name == key) {
        return true;
      }
      if (!SkipValue() || !Consume(',')) {
        return false;
      }
    }
  }

 private:
  bool SkipContainer(char open, char close) {
    if (!Consume(open)) {
      return false;
    }
    int depth = 1;
    while (position_ < text_.size() && depth > 0) {
      const char c = text_[position_];
      if (c == '"') {
        if (!ReadString().has_value()) {
          return false;
        }
        continue;
      }
      if (c == open) {
        ++depth;
      } else if (c == close) {
        --depth;
      }
      ++position_;
    }
    return depth == 0;
  }

  std::string_view text_;
  std::size_t position_ = 0;
};

std::optional<double> AsNumber(const std::string& text) {
  try {
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    return consumed == 0 ? std::nullopt : std::optional(value);
  } catch (...) {
    // The parser hands over raw text, so a malformed number is possible input
    // rather than a programming error; report it as "not a number".
    return std::nullopt;
  }
}

std::string Utc8601Now() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t seconds = std::chrono::system_clock::to_time_t(now);
  std::tm parts{};
#if defined(_WIN32)
  gmtime_s(&parts, &seconds);
#else
  gmtime_r(&seconds, &parts);
#endif
  char buffer[32];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &parts);
  return buffer;
}

// The compiler this binary was built with, which is the same one that built the
// benchmark it is reporting on: both come out of one CMake configure.
std::string CompilerName() {
#if defined(__clang__)
  return "clang-" + std::to_string(__clang_major__);
#elif defined(__GNUC__)
  return "gcc-" + std::to_string(__GNUC__);
#else
  return "unknown";
#endif
}

void WriteJsonString(std::ostream& out, std::string_view text) {
  out << '"';
  for (const char c : text) {
    switch (c) {
      case '"':
        out << "\\\"";
        break;
      case '\\':
        out << "\\\\";
        break;
      case '\n':
        out << "\\n";
        break;
      default:
        out << c;
        break;
    }
  }
  out << '"';
}

}  // namespace

std::optional<RunResult> BuildRunResult(
    const std::string& raw_google_benchmark_json_path,
    const std::string& project, const std::string& commit,
    const std::string& branch, const std::string& ci_run_url,
    const std::vector<std::pair<std::string, MetricMapping>>& name_map) {
  std::ifstream in(raw_google_benchmark_json_path, std::ios::binary);
  if (!in) {
    std::cerr << "report_writer: cannot open " << raw_google_benchmark_json_path
              << "\n";
    return std::nullopt;
  }
  std::stringstream buffer;
  buffer << in.rdbuf();
  const std::string text = buffer.str();

  JsonReader reader(text);
  if (!reader.SeekTopLevelKey("benchmarks")) {
    std::cerr << "report_writer: no \"benchmarks\" array in "
              << raw_google_benchmark_json_path << "\n";
    return std::nullopt;
  }
  if (!reader.Consume('[')) {
    std::cerr << "report_writer: \"benchmarks\" is not an array\n";
    return std::nullopt;
  }

  RunResult result;
  result.project = project;
  result.commit = commit;
  result.branch = branch;
  result.ci_run_url = ci_run_url;
  result.timestamp = Utc8601Now();
  result.compiler = CompilerName();

  std::vector<std::string> seen;
  if (reader.Peek() != ']') {
    while (true) {
      auto fields = reader.ReadFlatObject();
      if (!fields.has_value()) {
        std::cerr << "report_writer: malformed benchmark entry\n";
        return std::nullopt;
      }

      const auto find = [&fields](std::string_view key) -> const std::string* {
        for (const auto& [name, value] : *fields) {
          if (name == key) {
            return &value;
          }
        }
        return nullptr;
      };

      const std::string* name = find("name");
      if (name != nullptr) {
        seen.push_back(*name);
        bool mapped = false;
        for (const auto& [benchmark_name, mapping] : name_map) {
          if (benchmark_name != *name) {
            continue;
          }
          // A mapping either reads a counter the benchmark emitted (which is
          // how percentiles arrive, since Google Benchmark reports only means)
          // or the benchmark's own wall time.
          const std::string* raw = mapping.counter.empty()
                                       ? find("real_time")
                                       : find(mapping.counter);
          if (raw == nullptr) {
            std::cerr << "report_writer: " << *name << " has no "
                      << (mapping.counter.empty() ? "real_time"
                                                  : mapping.counter)
                      << "\n";
            continue;
          }
          const auto value = AsNumber(*raw);
          if (!value.has_value()) {
            std::cerr << "report_writer: " << *name << " reported a "
                      << "non-numeric value\n";
            continue;
          }
          result.metrics.push_back(Metric{mapping.schema_name, *value,
                                          mapping.unit,
                                          mapping.higher_is_better});
          mapped = true;
        }
        // SPEC 23: an unmapped benchmark is a warning, not a failure, so adding
        // a BENCHMARK() never breaks CI — but it also never reaches the
        // dashboard, which is what the warning is for.
        if (!mapped) {
          std::cerr << "report_writer: no schema mapping for benchmark '"
                    << *name << "'; it will not appear on the dashboard\n";
        }
      }

      if (reader.Consume(',')) {
        continue;
      }
      break;
    }
  }

  for (const auto& [benchmark_name, mapping] : name_map) {
    if (std::find(seen.begin(), seen.end(), benchmark_name) == seen.end()) {
      std::cerr << "report_writer: mapping expects benchmark '"
                << benchmark_name << "' but the run did not produce it\n";
    }
  }
  return result;
}

void AppendPeakRssMetric(RunResult& result) {
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    return;
  }
  // ru_maxrss is kilobytes on Linux and bytes on macOS.
#if defined(__APPLE__)
  const double megabytes =
      static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
#else
  const double megabytes = static_cast<double>(usage.ru_maxrss) / 1024.0;
#endif
  result.metrics.push_back(Metric{"rss_peak_mb", megabytes, "MB", false});
}

bool WriteRunResult(const RunResult& result, const std::string& out_path) {
  std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
  if (!out) {
    std::cerr << "report_writer: cannot write " << out_path << "\n";
    return false;
  }

  const auto field = [&out](std::string_view key, std::string_view value) {
    out << "  ";
    WriteJsonString(out, key);
    out << ": ";
    WriteJsonString(out, value);
    out << ",\n";
  };

  out << "{\n";
  field("project", result.project);
  field("commit", result.commit);
  field("branch", result.branch);
  field("timestamp", result.timestamp);
  field("ci_run_url", result.ci_run_url);
  field("compiler", result.compiler);
  field("build_type", result.build_type);
  out << "  \"metrics\": [\n";
  for (std::size_t i = 0; i < result.metrics.size(); ++i) {
    const Metric& metric = result.metrics[i];
    out << "    { \"name\": ";
    WriteJsonString(out, metric.name);
    out << ", \"value\": " << metric.value << ", \"unit\": ";
    WriteJsonString(out, metric.unit);
    out << ", \"higher_is_better\": "
        << (metric.higher_is_better ? "true" : "false") << " }";
    out << (i + 1 == result.metrics.size() ? "\n" : ",\n");
  }
  out << "  ]\n}\n";
  return out.good();
}

}  // namespace vectorlite::bench

// tests/vector/vector_test.cpp
//
// SPEC 18 requires cosine correctness against hand-computed fixtures and top-K
// accuracy, which are M8's exit criteria. The hand-computed cases matter more
// than they look: a distance kernel that is wrong by a constant factor still
// ranks correctly, so a test that only checks ordering would pass while the
// numbers were nonsense — and `vector_search_recall_at_10` (SPEC 14) is
// measured against these numbers.

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "storage/database.hpp"
#include "support/temp_database.hpp"
#include "vector/distance.hpp"
#include "vector/hnsw.hpp"
#include "vector/vector_index.hpp"

namespace vectorlite {
namespace {

std::vector<std::byte> KeyBytes(const std::string& text) {
  std::vector<std::byte> bytes;
  bytes.reserve(text.size());
  for (const char c : text) {
    bytes.push_back(static_cast<std::byte>(c));
  }
  return bytes;
}

// --- Distance kernels (hand-computed fixtures) ------------------------------

TEST(DistanceTest, DotProductMatchesHandComputation) {
  const std::vector<float> a = {1.0F, 2.0F, 3.0F};
  const std::vector<float> b = {4.0F, 5.0F, 6.0F};
  // 1*4 + 2*5 + 3*6 = 32
  EXPECT_FLOAT_EQ(DotProduct(a, b), 32.0F);
}

// The kernel unrolls by four, so a length that is not a multiple of four is
// where a mishandled tail would show up.
TEST(DistanceTest, DotProductHandlesEveryTailLength) {
  for (std::size_t size = 1; size <= 13; ++size) {
    std::vector<float> a(size, 2.0F);
    std::vector<float> b(size, 3.0F);
    EXPECT_FLOAT_EQ(DotProduct(a, b), 6.0F * static_cast<float>(size))
        << "size " << size;
  }
}

TEST(DistanceTest, SquaredNormMatchesHandComputation) {
  const std::vector<float> v = {3.0F, 4.0F};
  EXPECT_FLOAT_EQ(SquaredNorm(v), 25.0F);
}

TEST(DistanceTest, IdenticalVectorsHaveZeroCosineDistance) {
  const std::vector<float> v = {1.0F, 2.0F, 3.0F, 4.0F};
  EXPECT_NEAR(CosineSimilarity(v, v), 1.0F, 1e-6F);
  EXPECT_NEAR(CosineDistance(v, v), 0.0F, 1e-6F);
}

// A scaled copy points the same way, which is the property that distinguishes
// cosine from Euclidean distance.
TEST(DistanceTest, ScaleDoesNotChangeCosineDistance) {
  const std::vector<float> v = {1.0F, 2.0F, 3.0F};
  const std::vector<float> scaled = {10.0F, 20.0F, 30.0F};
  EXPECT_NEAR(CosineDistance(v, scaled), 0.0F, 1e-6F);
}

TEST(DistanceTest, OrthogonalVectorsAreDistanceOne) {
  const std::vector<float> a = {1.0F, 0.0F};
  const std::vector<float> b = {0.0F, 1.0F};
  EXPECT_NEAR(CosineSimilarity(a, b), 0.0F, 1e-6F);
  EXPECT_NEAR(CosineDistance(a, b), 1.0F, 1e-6F);
}

TEST(DistanceTest, OppositeVectorsAreDistanceTwo) {
  const std::vector<float> a = {1.0F, 2.0F};
  const std::vector<float> b = {-1.0F, -2.0F};
  EXPECT_NEAR(CosineSimilarity(a, b), -1.0F, 1e-6F);
  EXPECT_NEAR(CosineDistance(a, b), 2.0F, 1e-6F);
}

// cos = (1*1 + 0*1) / (1 * sqrt(2)) = 0.7071..., so distance = 0.2928...
TEST(DistanceTest, FortyFiveDegreesMatchesHandComputation) {
  const std::vector<float> a = {1.0F, 0.0F};
  const std::vector<float> b = {1.0F, 1.0F};
  EXPECT_NEAR(CosineSimilarity(a, b), 0.70710678F, 1e-6F);
  EXPECT_NEAR(CosineDistance(a, b), 0.29289322F, 1e-6F);
}

TEST(DistanceTest, ZeroVectorsAreMaximallyUnrelatedRatherThanNaN) {
  const std::vector<float> zero = {0.0F, 0.0F, 0.0F};
  const std::vector<float> v = {1.0F, 2.0F, 3.0F};
  EXPECT_FALSE(std::isnan(CosineDistance(zero, v)));
  EXPECT_FLOAT_EQ(CosineSimilarity(zero, v), 0.0F);
  EXPECT_FLOAT_EQ(CosineDistance(zero, zero), 1.0F);
}

// The hoisted-norm form is what the scan actually calls, so it has to agree
// with the straightforward one.
TEST(DistanceTest, HoistedNormFormAgreesWithTheDirectForm) {
  std::mt19937_64 rng(1234);
  std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
  for (int trial = 0; trial < 100; ++trial) {
    const auto a = RandomVector(64, rng, distribution);
    const auto b = RandomVector(64, rng, distribution);
    const float norm = std::sqrt(SquaredNorm(b));
    EXPECT_NEAR(CosineDistanceWithNorm(a, b, norm), CosineDistance(a, b), 1e-5F)
        << "trial " << trial;
  }
}

// The vectorized kernel is only a valid optimization if it computes the same
// thing as the reference (SPEC 22.8). A hand-computed fixture proves the scalar
// path; this proves whichever path the build selected agrees with it over
// inputs no fixture would cover — including every tail length, which is where a
// mis-sized cleanup loop hides.
TEST(DistanceTest, SelectedKernelAgreesWithTheScalarReference) {
  std::mt19937_64 rng(99);
  std::uniform_real_distribution<float> distribution(-4.0F, 4.0F);
  for (std::size_t size = 1; size <= 200; ++size) {
    const auto a = RandomVector(size, rng, distribution);
    const auto b = RandomVector(size, rng, distribution);
    const float reference = ScalarDotProduct(a, b);
    const float selected = DotProduct(a, b);
    // Not exact equality: the kernels sum in a different order, and floating
    // point addition is not associative. A relative tolerance is the strongest
    // claim that is actually true.
    const float scale = std::max(1.0F, std::abs(reference));
    EXPECT_NEAR(selected, reference, 1e-4F * scale) << "size " << size;
  }
}

TEST(DistanceTest, SelectedKernelHandlesTheDimensionsSpecFourteenAllows) {
  std::mt19937_64 rng(100);
  std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
  for (const std::size_t dim : {384U, 768U, 1536U}) {
    const auto a = RandomVector(dim, rng, distribution);
    const auto b = RandomVector(dim, rng, distribution);
    EXPECT_NEAR(DotProduct(a, b), ScalarDotProduct(a, b),
                1e-3F * std::max(1.0F, std::abs(ScalarDotProduct(a, b))))
        << "dimension " << dim;
  }
}

TEST(DistanceTest, NamesItsKernel) {
  EXPECT_NE(DistanceKernelName(), nullptr);
  EXPECT_GT(std::string(DistanceKernelName()).size(), 0U);
}

// --- Top-K collection --------------------------------------------------------

TEST(TopKTest, KeepsTheKSmallestDistances) {
  TopKCollector collector(3);
  collector.Offer(KeyBytes("e"), 5.0F);
  collector.Offer(KeyBytes("a"), 1.0F);
  collector.Offer(KeyBytes("d"), 4.0F);
  collector.Offer(KeyBytes("b"), 2.0F);
  collector.Offer(KeyBytes("c"), 3.0F);

  const std::vector<ScoredRow> results = collector.Take();
  ASSERT_EQ(results.size(), 3U);
  EXPECT_EQ(results[0].key, KeyBytes("a"));
  EXPECT_EQ(results[1].key, KeyBytes("b"));
  EXPECT_EQ(results[2].key, KeyBytes("c"));
  EXPECT_FLOAT_EQ(results[0].distance, 1.0F);
}

TEST(TopKTest, ReturnsEverythingWhenFewerThanKCandidates) {
  TopKCollector collector(10);
  collector.Offer(KeyBytes("a"), 2.0F);
  collector.Offer(KeyBytes("b"), 1.0F);
  const std::vector<ScoredRow> results = collector.Take();
  ASSERT_EQ(results.size(), 2U);
  EXPECT_EQ(results[0].key, KeyBytes("b"));
}

TEST(TopKTest, ZeroKReturnsNothing) {
  TopKCollector collector(0);
  collector.Offer(KeyBytes("a"), 1.0F);
  EXPECT_TRUE(collector.Take().empty());
}

TEST(TopKTest, ReportsTheDistanceToBeat) {
  TopKCollector collector(2);
  EXPECT_TRUE(std::isinf(collector.worst_distance()));
  collector.Offer(KeyBytes("a"), 1.0F);
  EXPECT_TRUE(std::isinf(collector.worst_distance()));
  collector.Offer(KeyBytes("b"), 3.0F);
  EXPECT_TRUE(collector.full());
  EXPECT_FLOAT_EQ(collector.worst_distance(), 3.0F);
  collector.Offer(KeyBytes("c"), 2.0F);
  EXPECT_FLOAT_EQ(collector.worst_distance(), 2.0F);
}

// Ties must not depend on the order the corpus happened to be scanned in, or
// recall becomes irreproducible between runs.
TEST(TopKTest, TiesBreakDeterministicallyOnTheKey) {
  TopKCollector ascending(2);
  ascending.Offer(KeyBytes("a"), 1.0F);
  ascending.Offer(KeyBytes("b"), 1.0F);
  ascending.Offer(KeyBytes("c"), 1.0F);

  TopKCollector descending(2);
  descending.Offer(KeyBytes("c"), 1.0F);
  descending.Offer(KeyBytes("b"), 1.0F);
  descending.Offer(KeyBytes("a"), 1.0F);

  EXPECT_EQ(ascending.Take(), descending.Take());
}

// --- Exact search ------------------------------------------------------------

TEST(ExactSearchTest, RanksByCosineDistance) {
  const std::vector<float> query = {1.0F, 0.0F};
  ExactVectorSearch search(query, 3);

  const std::vector<float> same = {2.0F, 0.0F};        // distance 0
  const std::vector<float> diagonal = {1.0F, 1.0F};    // distance ~0.293
  const std::vector<float> orthogonal = {0.0F, 1.0F};  // distance 1
  const std::vector<float> opposite = {-1.0F, 0.0F};   // distance 2

  search.Consider(KeyBytes("opposite"), opposite);
  search.Consider(KeyBytes("orthogonal"), orthogonal);
  search.Consider(KeyBytes("same"), same);
  search.Consider(KeyBytes("diagonal"), diagonal);

  const std::vector<ScoredRow> results = search.Take();
  ASSERT_EQ(results.size(), 3U);
  EXPECT_EQ(results[0].key, KeyBytes("same"));
  EXPECT_EQ(results[1].key, KeyBytes("diagonal"));
  EXPECT_EQ(results[2].key, KeyBytes("orthogonal"));
  EXPECT_NEAR(results[0].distance, 0.0F, 1e-6F);
  EXPECT_NEAR(results[1].distance, 0.29289322F, 1e-6F);
  EXPECT_EQ(search.considered(), 4U);
}

TEST(ExactSearchTest, IgnoresMismatchedDimensions) {
  const std::vector<float> query = {1.0F, 0.0F};
  ExactVectorSearch search(query, 5);
  const std::vector<float> wrong = {1.0F, 0.0F, 0.0F};
  search.Consider(KeyBytes("wrong"), wrong);
  EXPECT_TRUE(search.Take().empty());
}

// --- Recall ------------------------------------------------------------------

TEST(RecallTest, IdenticalResultsGiveFullRecall) {
  const std::vector<ScoredRow> exact = {
      {KeyBytes("a"), 0.1F}, {KeyBytes("b"), 0.2F}, {KeyBytes("c"), 0.3F}};
  EXPECT_DOUBLE_EQ(RecallAtK(exact, exact, 3), 1.0);
}

TEST(RecallTest, MissingResultsReduceRecallProportionally) {
  const std::vector<ScoredRow> exact = {{KeyBytes("a"), 0.1F},
                                        {KeyBytes("b"), 0.2F},
                                        {KeyBytes("c"), 0.3F},
                                        {KeyBytes("d"), 0.4F}};
  const std::vector<ScoredRow> approximate = {{KeyBytes("a"), 0.1F},
                                              {KeyBytes("x"), 0.2F},
                                              {KeyBytes("c"), 0.3F},
                                              {KeyBytes("y"), 0.4F}};
  EXPECT_DOUBLE_EQ(RecallAtK(exact, approximate, 4), 0.5);
}

// Recall is set membership, not position: a reordering within the top-k is
// still a hit, which is what the SPEC 14 threshold means.
TEST(RecallTest, OrderWithinTheTopKDoesNotMatter) {
  const std::vector<ScoredRow> exact = {{KeyBytes("a"), 0.1F},
                                        {KeyBytes("b"), 0.2F}};
  const std::vector<ScoredRow> reordered = {{KeyBytes("b"), 0.2F},
                                            {KeyBytes("a"), 0.1F}};
  EXPECT_DOUBLE_EQ(RecallAtK(exact, reordered, 2), 1.0);
}

TEST(RecallTest, EmptyExactResultIsFullRecall) {
  EXPECT_DOUBLE_EQ(RecallAtK({}, {}, 10), 1.0);
}

// --- End to end through the database
// ------------------------------------------

class VectorDatabaseTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = testing_support::TempDirForCurrentTest("vector");
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_);
    path_ = dir_ / "vectorlite.db";
    OpenDatabase();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  void OpenDatabase() {
    db_.reset();
    DatabaseOptions options;
    options.logger = Logger(LogLevel::kOff, NullSink());
    auto db = Database::Create(path_, options);
    ASSERT_TRUE(db.has_value()) << db.error().ToString();
    db_ = std::make_unique<Database>(std::move(*db));
  }

  ResultSet Run(const std::string& sql) {
    auto result = db_->Execute(sql);
    EXPECT_TRUE(result.has_value())
        << sql << "\n  -> "
        << (result.has_value() ? "" : result.error().ToString());
    return result.value_or(ResultSet{});
  }

  std::filesystem::path dir_;
  std::filesystem::path path_;
  std::unique_ptr<Database> db_;
};

TEST_F(VectorDatabaseTest, StoresAndReadsBackAVectorColumn) {
  Run("CREATE TABLE docs (id INTEGER PRIMARY KEY, embedding VECTOR(384));");
  std::vector<float> embedding(384);
  for (std::size_t i = 0; i < embedding.size(); ++i) {
    embedding[i] = static_cast<float>(i) * 0.5F;
  }
  ASSERT_TRUE(db_->InsertVector("docs", 1, embedding).has_value());

  const ResultSet result = Run("SELECT * FROM docs;");
  ASSERT_EQ(result.rows.size(), 1U);
  ASSERT_EQ(result.rows[0].size(), 2U);
  EXPECT_EQ(result.rows[0][0], Value::Integer(1));
  ASSERT_EQ(result.rows[0][1].type(), ValueType::kVector);
  EXPECT_EQ(result.rows[0][1].vector(), embedding);
}

TEST_F(VectorDatabaseTest, VectorsSurviveReopen) {
  Run("CREATE TABLE docs (id INTEGER PRIMARY KEY, embedding VECTOR(384));");
  const std::vector<float> embedding(384, 0.25F);
  ASSERT_TRUE(db_->InsertVector("docs", 7, embedding).has_value());
  ASSERT_TRUE(db_->Close().has_value());

  OpenDatabase();
  const ResultSet result = Run("SELECT * FROM docs;");
  ASSERT_EQ(result.rows.size(), 1U);
  EXPECT_EQ(result.rows[0][1].vector(), embedding);
}

// The M8 exit criterion covers all three widths SPEC 13 permits, and the widest
// is the interesting one: 1536 float32s is 6144 bytes, more than a whole page,
// so it only stores at all because of overflow chains (RFC 0006).
TEST_F(VectorDatabaseTest, StoresEveryPermittedDimension) {
  for (const std::uint32_t dim : {384U, 768U, 1536U}) {
    const std::string table = "docs_" + std::to_string(dim);
    Run("CREATE TABLE " + table +
        " (id INTEGER PRIMARY KEY, embedding VECTOR(" + std::to_string(dim) +
        "));");

    std::vector<float> embedding(dim);
    for (std::size_t i = 0; i < embedding.size(); ++i) {
      embedding[i] = static_cast<float>(i % 17) - 8.0F;
    }
    ASSERT_TRUE(db_->InsertVector(table, 1, embedding).has_value())
        << "dimension " << dim;

    const ResultSet result = Run("SELECT * FROM " + table + ";");
    ASSERT_EQ(result.rows.size(), 1U) << "dimension " << dim;
    ASSERT_EQ(result.rows[0][1].type(), ValueType::kVector)
        << "dimension " << dim;
    EXPECT_EQ(result.rows[0][1].vector(), embedding) << "dimension " << dim;

    // And the search path, which reads the same bytes through a different
    // route: VectorScan decodes the column in place rather than materializing
    // the whole row.
    auto top = db_->VectorTopK(table, "embedding", embedding, 1);
    ASSERT_TRUE(top.has_value()) << "dimension " << dim;
    ASSERT_EQ(top->size(), 1U) << "dimension " << dim;
    EXPECT_NEAR(top->front().distance, 0.0F, 1e-5F) << "dimension " << dim;
  }
}

TEST_F(VectorDatabaseTest, WidestVectorsSurviveDeleteAndReinsert) {
  Run("CREATE TABLE docs (id INTEGER PRIMARY KEY, embedding VECTOR(1536));");
  const std::vector<float> first(1536, 0.5F);
  const std::vector<float> second(1536, -1.25F);

  for (std::int64_t id = 1; id <= 40; ++id) {
    ASSERT_TRUE(db_->InsertVector("docs", id, first).has_value());
  }
  Run("DELETE FROM docs WHERE id < 21;");
  for (std::int64_t id = 41; id <= 60; ++id) {
    ASSERT_TRUE(db_->InsertVector("docs", id, second).has_value());
  }

  const ResultSet result = Run("SELECT id FROM docs;");
  EXPECT_EQ(result.rows.size(), 40U);

  // Reading every row back proves the chains freed by the delete were not the
  // ones the surviving rows point at.
  const ResultSet all = Run("SELECT * FROM docs;");
  ASSERT_EQ(all.rows.size(), 40U);
  for (const Row& row : all.rows) {
    ASSERT_EQ(row[1].type(), ValueType::kVector);
    ASSERT_EQ(row[1].vector().size(), 1536U);
    EXPECT_EQ(row[1].vector(), row[0].integer() > 40 ? second : first)
        << "row " << row[0].integer();
  }
}

TEST_F(VectorDatabaseTest, RejectsAWrongDimension) {
  Run("CREATE TABLE docs (id INTEGER PRIMARY KEY, embedding VECTOR(384));");
  const std::vector<float> too_short(100, 1.0F);
  auto status = db_->InsertVector("docs", 1, too_short);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kTypeMismatch);
}

TEST_F(VectorDatabaseTest, TopKFindsTheNearestRows) {
  Run("CREATE TABLE docs (id INTEGER PRIMARY KEY, embedding VECTOR(384));");

  // Row i points mostly along axis i, so a query along axis 3 must rank row 3
  // first, and the rest are all orthogonal to it.
  for (int i = 0; i < 10; ++i) {
    std::vector<float> embedding(384, 0.0F);
    embedding[static_cast<std::size_t>(i)] = 1.0F;
    ASSERT_TRUE(db_->InsertVector("docs", i, embedding).has_value());
  }

  std::vector<float> query(384, 0.0F);
  query[3] = 1.0F;
  auto results = db_->VectorTopK("docs", "embedding", query, 3);
  ASSERT_TRUE(results.has_value()) << results.error().ToString();
  ASSERT_EQ(results->size(), 3U);
  EXPECT_NEAR((*results)[0].distance, 0.0F, 1e-6F);
  EXPECT_NEAR((*results)[1].distance, 1.0F, 1e-6F);

  // The winner must be row 3, identified through its primary key.
  const Key expected = KeyBuilder().AddInteger(3).Build();
  EXPECT_EQ((*results)[0].key, std::vector<std::byte>(expected.bytes().begin(),
                                                      expected.bytes().end()));
}

TEST_F(VectorDatabaseTest, TopKRejectsAMismatchedQueryDimension) {
  Run("CREATE TABLE docs (id INTEGER PRIMARY KEY, embedding VECTOR(384));");
  const std::vector<float> query(768, 1.0F);
  auto results = db_->VectorTopK("docs", "embedding", query, 10);
  ASSERT_FALSE(results.has_value());
  EXPECT_EQ(results.error().code(), ErrorCode::kTypeMismatch);
}

TEST_F(VectorDatabaseTest, TopKIgnoresRowsWithNoEmbedding) {
  Run("CREATE TABLE docs (id INTEGER PRIMARY KEY, embedding VECTOR(384));");
  Run("INSERT INTO docs (id) VALUES (1), (2);");
  std::vector<float> embedding(384, 0.0F);
  embedding[0] = 1.0F;
  ASSERT_TRUE(db_->InsertVector("docs", 3, embedding).has_value());

  auto results = db_->VectorTopK("docs", "embedding", embedding, 10);
  ASSERT_TRUE(results.has_value()) << results.error().ToString();
  // Only the row that actually has an embedding is a candidate.
  EXPECT_EQ(results->size(), 1U);
}

// The exhaustive scan is the correctness oracle for everything that comes
// later, so it is checked against an independently computed ranking over a
// corpus large enough to span many pages.
TEST_F(VectorDatabaseTest, ExactSearchAgreesWithABruteForceRanking) {
  constexpr std::size_t kDim = 384;
  constexpr int kRows = 500;
  Run("CREATE TABLE docs (id INTEGER PRIMARY KEY, embedding VECTOR(384));");

  std::mt19937_64 rng(20260810);
  std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
  std::vector<std::vector<float>> corpus;
  corpus.reserve(kRows);
  for (int i = 0; i < kRows; ++i) {
    corpus.push_back(RandomVector(kDim, rng, distribution));
    ASSERT_TRUE(db_->InsertVector("docs", i, corpus.back()).has_value());
  }
  const auto query = RandomVector(kDim, rng, distribution);

  auto results = db_->VectorTopK("docs", "embedding", query, 10);
  ASSERT_TRUE(results.has_value()) << results.error().ToString();
  ASSERT_EQ(results->size(), 10U);

  // Independent ranking, computed here rather than by the engine.
  std::vector<std::pair<float, int>> expected;
  expected.reserve(kRows);
  for (int i = 0; i < kRows; ++i) {
    expected.emplace_back(
        CosineDistance(corpus[static_cast<std::size_t>(i)], query), i);
  }
  std::ranges::sort(expected);

  for (std::size_t rank = 0; rank < 10; ++rank) {
    const Key key = KeyBuilder().AddInteger(expected[rank].second).Build();
    EXPECT_EQ((*results)[rank].key,
              std::vector<std::byte>(key.bytes().begin(), key.bytes().end()))
        << "rank " << rank;
    EXPECT_NEAR((*results)[rank].distance, expected[rank].first, 1e-5F)
        << "rank " << rank;
  }

  // Results must come back sorted by distance, which is what makes "top-K"
  // meaningful to a caller that only reads the first few.
  for (std::size_t i = 1; i < results->size(); ++i) {
    EXPECT_LE((*results)[i - 1].distance, (*results)[i].distance);
  }
}

// --- HNSW (SPEC 14 phase 2) --------------------------------------------------

namespace {

std::vector<std::vector<float>> RandomCorpus(std::size_t count, std::size_t dim,
                                             std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
  std::vector<std::vector<float>> corpus;
  corpus.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    corpus.push_back(RandomVector(dim, rng, distribution));
  }
  return corpus;
}

// Vectors drawn around a set of centroids, which is what an embedding corpus
// actually looks like: documents about the same thing land near each other.
//
// This distinction is not cosmetic. In 384 dimensions, uniformly random vectors
// are all nearly orthogonal to each other, so the tenth nearest neighbour is
// barely nearer than the thousandth and there is no neighbourhood for a graph
// to navigate. HNSW's recall on such data is poor no matter how it is tuned —
// that is a property of the data, not of the index — so measuring the SPEC 14
// gate against uniform noise would be measuring the wrong thing.
// UniformNoiseIsHardForAnyGraphIndex below pins that fact down rather than
// leaving it as folklore.
std::vector<std::vector<float>> ClusteredCorpus(std::size_t count,
                                                std::size_t dim,
                                                std::size_t clusters,
                                                std::uint64_t seed,
                                                float spread = 0.35F) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> gaussian(0.0F, 1.0F);

  std::vector<std::vector<float>> centroids(clusters,
                                            std::vector<float>(dim, 0.0F));
  for (std::vector<float>& centroid : centroids) {
    for (float& component : centroid) {
      component = gaussian(rng);
    }
  }

  std::uniform_int_distribution<std::size_t> pick(0, clusters - 1);
  std::vector<std::vector<float>> corpus;
  corpus.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    std::vector<float> vector = centroids[pick(rng)];
    for (float& component : vector) {
      component += spread * gaussian(rng);
    }
    corpus.push_back(std::move(vector));
  }
  return corpus;
}

std::vector<ScoredRow> ExactTopK(const std::vector<std::vector<float>>& corpus,
                                 std::span<const float> query, std::size_t k) {
  ExactVectorSearch search(query, k);
  for (std::size_t i = 0; i < corpus.size(); ++i) {
    search.Consider(KeyBytes(std::to_string(i)), corpus[i]);
  }
  return search.Take();
}

}  // namespace

TEST(HnswTest, EmptyIndexReturnsNothing) {
  const HnswIndex index(4);
  auto results = index.Search(std::vector<float>{1.0F, 0.0F, 0.0F, 0.0F}, 5);
  ASSERT_TRUE(results.has_value());
  EXPECT_TRUE(results->empty());
}

TEST(HnswTest, RejectsAMismatchedDimension) {
  HnswIndex index(4);
  const std::vector<float> wrong{1.0F, 2.0F};
  auto status = index.Add(KeyBytes("a"), wrong);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kTypeMismatch);

  auto search = index.Search(wrong, 1);
  ASSERT_FALSE(search.has_value());
  EXPECT_EQ(search.error().code(), ErrorCode::kTypeMismatch);
}

TEST(HnswTest, FindsTheExactMatchOfEveryStoredVector) {
  HnswIndex index(8);
  const auto corpus = RandomCorpus(200, 8, 11);
  for (std::size_t i = 0; i < corpus.size(); ++i) {
    ASSERT_TRUE(index.Add(KeyBytes(std::to_string(i)), corpus[i]).has_value());
  }
  ASSERT_EQ(index.size(), corpus.size());

  // A stored vector must be its own nearest neighbour at distance zero; if the
  // graph cannot even find that, nothing else it returns means anything.
  for (std::size_t i = 0; i < corpus.size(); ++i) {
    auto results = index.Search(corpus[i], 1);
    ASSERT_TRUE(results.has_value());
    ASSERT_EQ(results->size(), 1U) << "query " << i;
    EXPECT_EQ(results->front().key, KeyBytes(std::to_string(i)))
        << "query " << i;
    EXPECT_NEAR(results->front().distance, 0.0F, 1e-5F) << "query " << i;
  }
}

TEST(HnswTest, ResultsAreSortedByDistance) {
  HnswIndex index(16);
  const auto corpus = RandomCorpus(300, 16, 12);
  for (std::size_t i = 0; i < corpus.size(); ++i) {
    ASSERT_TRUE(index.Add(KeyBytes(std::to_string(i)), corpus[i]).has_value());
  }
  auto results = index.Search(corpus[7], 10);
  ASSERT_TRUE(results.has_value());
  ASSERT_EQ(results->size(), 10U);
  for (std::size_t i = 1; i < results->size(); ++i) {
    EXPECT_LE((*results)[i - 1].distance, (*results)[i].distance) << "at " << i;
  }
}

TEST(HnswTest, ZeroVectorsDoNotPoisonTheGraph) {
  HnswIndex index(8);
  const std::vector<float> zero(8, 0.0F);
  for (int i = 0; i < 5; ++i) {
    ASSERT_TRUE(index.Add(KeyBytes("z" + std::to_string(i)), zero).has_value());
  }
  std::vector<float> real(8, 0.0F);
  real[0] = 1.0F;
  ASSERT_TRUE(index.Add(KeyBytes("real"), real).has_value());

  auto results = index.Search(real, 1);
  ASSERT_TRUE(results.has_value());
  ASSERT_EQ(results->size(), 1U);
  EXPECT_EQ(results->front().key, KeyBytes("real"));
}

TEST(HnswTest, BuildsMoreThanOneLayer) {
  HnswIndex index(8);
  const auto corpus = RandomCorpus(2000, 8, 13);
  for (std::size_t i = 0; i < corpus.size(); ++i) {
    ASSERT_TRUE(index.Add(KeyBytes(std::to_string(i)), corpus[i]).has_value());
  }
  // With M=16 the expected population falls by ~16x per layer, so 2000 nodes
  // should reach at least three. A single-layer graph would still answer
  // queries, just linearly, so this is what catches the hierarchy silently
  // collapsing.
  EXPECT_GE(index.layer_count(), 3U) << "layers: " << index.layer_count();
}

// SPEC 14's gate: HNSW may only replace exact search as the default once
// recall@10 is at least 0.95 against the exact baseline. This is that
// measurement at unit-test scale; the benchmark publishes it at the full 10k.
TEST(HnswTest, RecallAtTenMeetsTheSpecFourteenThreshold) {
  constexpr std::size_t kCount = 5000;
  constexpr std::size_t kDim = 384;
  constexpr std::size_t kQueries = 20;
  constexpr std::size_t kK = 10;

  const auto corpus = ClusteredCorpus(kCount, kDim, 100, 20260811);
  HnswIndex index(kDim);
  for (std::size_t i = 0; i < corpus.size(); ++i) {
    ASSERT_TRUE(index.Add(KeyBytes(std::to_string(i)), corpus[i]).has_value());
  }

  const auto queries = ClusteredCorpus(kQueries, kDim, 100, 7);
  double total = 0.0;
  std::size_t total_distances = 0;
  for (const auto& query : queries) {
    const std::vector<ScoredRow> exact = ExactTopK(corpus, query, kK);
    auto approximate = index.Search(query, kK);
    ASSERT_TRUE(approximate.has_value());
    total += RecallAtK(exact, *approximate, kK);
    total_distances += index.last_search_distance_count();
  }
  const double recall = total / static_cast<double>(kQueries);
  EXPECT_GE(recall, 0.95) << "recall@10 = " << recall;

  // And the reason for having it at all: a search must touch far fewer vectors
  // than the corpus holds, or it is an exhaustive scan with extra steps.
  const double average_distances =
      static_cast<double>(total_distances) / static_cast<double>(kQueries);
  EXPECT_LT(average_distances, static_cast<double>(kCount) / 2.0)
      << "distance computations per query: " << average_distances;
}

// The counterpart to the test above, and the reason it uses a clustered corpus.
// Uniformly random vectors in 384 dimensions are all roughly equidistant, so a
// graph index has nothing to navigate and degrades towards an exhaustive scan
// with worse recall. Asserting it keeps the limitation visible: a future change
// that appears to "fix" HNSW on noise is far more likely to have broken the
// recall measurement.
TEST(HnswTest, UniformNoiseIsHardForAnyGraphIndex) {
  constexpr std::size_t kCount = 3000;
  constexpr std::size_t kDim = 384;
  constexpr std::size_t kK = 10;

  const auto corpus = RandomCorpus(kCount, kDim, 5);
  HnswIndex index(kDim);
  for (std::size_t i = 0; i < corpus.size(); ++i) {
    ASSERT_TRUE(index.Add(KeyBytes(std::to_string(i)), corpus[i]).has_value());
  }

  const auto queries = RandomCorpus(10, kDim, 6);
  double total = 0.0;
  std::size_t total_distances = 0;
  for (const auto& query : queries) {
    const std::vector<ScoredRow> exact = ExactTopK(corpus, query, kK);
    auto approximate = index.Search(query, kK);
    ASSERT_TRUE(approximate.has_value());
    total += RecallAtK(exact, *approximate, kK);
    total_distances += index.last_search_distance_count();
  }
  const double recall = total / static_cast<double>(queries.size());
  const double fraction = static_cast<double>(total_distances) /
                          static_cast<double>(queries.size() * kCount);

  // No threshold on recall here — the point is that the search has to visit a
  // large share of the corpus to get anywhere, which is the observable form of
  // "there is no neighbourhood structure".
  EXPECT_GT(fraction, 0.25) << "recall " << recall << " while visiting "
                            << fraction << " of the corpus";
}

TEST(HnswTest, HigherEfImprovesOrHoldsRecall) {
  constexpr std::size_t kCount = 2000;
  constexpr std::size_t kDim = 64;
  const auto corpus = RandomCorpus(kCount, kDim, 31);
  HnswIndex index(kDim);
  for (std::size_t i = 0; i < corpus.size(); ++i) {
    ASSERT_TRUE(index.Add(KeyBytes(std::to_string(i)), corpus[i]).has_value());
  }

  const auto queries = RandomCorpus(20, kDim, 32);
  const auto measure = [&](std::size_t ef) {
    double total = 0.0;
    for (const auto& query : queries) {
      const std::vector<ScoredRow> exact = ExactTopK(corpus, query, 10);
      auto approximate = index.Search(query, 10, ef);
      EXPECT_TRUE(approximate.has_value());
      total +=
          RecallAtK(exact, approximate.value_or(std::vector<ScoredRow>{}), 10);
    }
    return total / static_cast<double>(queries.size());
  };

  // ef is the recall/latency dial, so widening it must not make recall worse.
  EXPECT_GE(measure(128), measure(16) - 1e-9);
}

}  // namespace
}  // namespace vectorlite

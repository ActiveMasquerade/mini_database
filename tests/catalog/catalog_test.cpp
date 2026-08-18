// tests/catalog/catalog_test.cpp
//
// The catalog (SPEC 5.2, M4 exit criteria: "catalog persists across reopen").
// The point of these tests is that schemas survive a restart, that they travel
// through the ordinary B+Tree/Pager path rather than a side channel, and that
// the constraints a schema has to satisfy are rejected at definition time
// instead of at first use.

#include "catalog/catalog.hpp"

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "support/temp_database.hpp"

namespace vectorlite {
namespace {

constexpr char kTag[] = "catalog";

class CatalogTest : public testing_support::TempDatabaseTest<kTag> {
 protected:
  void SetUp() override {
    testing_support::TempDatabaseTest<kTag>::SetUp();
    OpenPager();
  }

  [[nodiscard]] Catalog OpenCatalog() {
    auto catalog = Catalog::Open(pager());
    EXPECT_TRUE(catalog.has_value())
        << (catalog.has_value() ? "" : catalog.error().ToString());
    return catalog.value_or(Catalog::Open(pager()).value());
  }

  // A two-column table with an INTEGER PRIMARY KEY, the shape most tests want.
  [[nodiscard]] static TableSchema DocsSchema(std::string name = "docs") {
    TableSchema schema;
    schema.name = std::move(name);
    schema.columns = {
        ColumnSchema{"id", ColumnType::Integer(), /*nullable=*/false,
                     /*primary_key=*/true},
        ColumnSchema{"title", ColumnType::Text(), true, false},
    };
    return schema;
  }
};

TEST_F(CatalogTest, OpensAndRecordsItsRootInTheDatabaseHeader) {
  EXPECT_FALSE(pager().catalog_root().IsValid());
  Catalog catalog = OpenCatalog();
  EXPECT_TRUE(catalog.root().IsValid());
  EXPECT_EQ(pager().catalog_root(), catalog.root());
}

TEST_F(CatalogTest, ReopeningFindsTheSameCatalogTree) {
  const PageId first = OpenCatalog().root();
  const PageId second = OpenCatalog().root();
  EXPECT_EQ(first, second);
}

TEST_F(CatalogTest, CreatesATableAndAllocatesItsDataTree) {
  Catalog catalog = OpenCatalog();
  TableSchema schema = DocsSchema();
  ASSERT_TRUE(catalog.CreateTable(schema).has_value());
  EXPECT_TRUE(schema.root.IsValid());
  EXPECT_NE(schema.root, catalog.root());

  auto loaded = catalog.GetTable("docs");
  ASSERT_TRUE(loaded.has_value()) << loaded.error().ToString();
  EXPECT_EQ(*loaded, schema);
}

TEST_F(CatalogTest, TableSchemaSurvivesReopen) {
  TableSchema schema = DocsSchema();
  schema.columns.push_back(
      ColumnSchema{"embedding", ColumnType::Vector(768), true, false});
  {
    Catalog catalog = OpenCatalog();
    ASSERT_TRUE(catalog.CreateTable(schema).has_value());
    ASSERT_TRUE(pager().Flush().has_value());
  }

  // A genuine restart: the pager is destroyed and the file reread.
  OpenPager();
  Catalog reopened = OpenCatalog();
  auto loaded = reopened.GetTable("docs");
  ASSERT_TRUE(loaded.has_value()) << loaded.error().ToString();
  EXPECT_EQ(*loaded, schema);
  EXPECT_EQ((*loaded).columns[2].type, ColumnType::Vector(768));
  EXPECT_EQ((*loaded).primary_key_index(), 0U);
}

TEST_F(CatalogTest, MissingTableIsRecoverable) {
  Catalog catalog = OpenCatalog();
  auto missing = catalog.GetTable("nope");
  ASSERT_FALSE(missing.has_value());
  EXPECT_EQ(missing.error().code(), ErrorCode::kTableNotFound);
  EXPECT_FALSE(missing.error().is_fatal());
}

TEST_F(CatalogTest, DuplicateTableNameIsRejected) {
  Catalog catalog = OpenCatalog();
  TableSchema first = DocsSchema();
  ASSERT_TRUE(catalog.CreateTable(first).has_value());

  TableSchema second = DocsSchema();
  auto status = catalog.CreateTable(second);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kTableAlreadyExists);
}

TEST_F(CatalogTest, RejectsDuplicateColumnNames) {
  Catalog catalog = OpenCatalog();
  TableSchema schema;
  schema.name = "t";
  schema.columns = {ColumnSchema{"x", ColumnType::Integer(), true, false},
                    ColumnSchema{"x", ColumnType::Text(), true, false}};
  auto status = catalog.CreateTable(schema);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kInvalidArgument);
}

TEST_F(CatalogTest, RejectsMoreThanOnePrimaryKey) {
  Catalog catalog = OpenCatalog();
  TableSchema schema;
  schema.name = "t";
  schema.columns = {ColumnSchema{"a", ColumnType::Integer(), false, true},
                    ColumnSchema{"b", ColumnType::Integer(), false, true}};
  auto status = catalog.CreateTable(schema);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kConstraintViolation);
}

// SPEC 13 permits only three embedding widths without an RFC.
TEST_F(CatalogTest, RejectsUnsupportedVectorDimensions) {
  Catalog catalog = OpenCatalog();
  TableSchema schema;
  schema.name = "t";
  schema.columns = {ColumnSchema{"v", ColumnType::Vector(512), true, false}};
  auto status = catalog.CreateTable(schema);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kUnsupportedSyntax);
}

TEST_F(CatalogTest, AcceptsEverySupportedVectorDimension) {
  Catalog catalog = OpenCatalog();
  for (const std::uint32_t dim : {384U, 768U, 1536U}) {
    TableSchema schema;
    schema.name = "t" + std::to_string(dim);
    schema.columns = {ColumnSchema{"v", ColumnType::Vector(dim), true, false}};
    EXPECT_TRUE(catalog.CreateTable(schema).has_value()) << dim;
  }
}

TEST_F(CatalogTest, ListsTablesInNameOrder) {
  Catalog catalog = OpenCatalog();
  for (const char* name : {"zebra", "alpha", "middle"}) {
    TableSchema schema = DocsSchema(name);
    ASSERT_TRUE(catalog.CreateTable(schema).has_value());
  }

  auto tables = catalog.ListTables();
  ASSERT_TRUE(tables.has_value()) << tables.error().ToString();
  ASSERT_EQ(tables->size(), 3U);
  EXPECT_EQ((*tables)[0].name, "alpha");
  EXPECT_EQ((*tables)[1].name, "middle");
  EXPECT_EQ((*tables)[2].name, "zebra");
}

// The (kind, name) key layout is what keeps this a bounded range scan; if
// tables and indexes interleaved, one listing would see the other's rows.
TEST_F(CatalogTest, ListingsDoNotSeeEachOthersEntries) {
  Catalog catalog = OpenCatalog();
  TableSchema table = DocsSchema();
  ASSERT_TRUE(catalog.CreateTable(table).has_value());

  IndexSchema index;
  index.name = "docs_title";
  index.table = "docs";
  index.columns = {"title"};
  ASSERT_TRUE(catalog.CreateIndex(index).has_value());

  auto tables = catalog.ListTables();
  ASSERT_TRUE(tables.has_value()) << tables.error().ToString();
  EXPECT_EQ(tables->size(), 1U);

  auto indexes = catalog.ListIndexes();
  ASSERT_TRUE(indexes.has_value()) << indexes.error().ToString();
  EXPECT_EQ(indexes->size(), 1U);
}

TEST_F(CatalogTest, IndexSchemaSurvivesReopen) {
  IndexSchema index;
  {
    Catalog catalog = OpenCatalog();
    TableSchema table = DocsSchema();
    ASSERT_TRUE(catalog.CreateTable(table).has_value());

    index.name = "docs_by_title";
    index.table = "docs";
    index.columns = {"title", "id"};
    index.unique = true;
    ASSERT_TRUE(catalog.CreateIndex(index).has_value());
    ASSERT_TRUE(pager().Flush().has_value());
  }

  OpenPager();
  Catalog reopened = OpenCatalog();
  auto loaded = reopened.GetIndex("docs_by_title");
  ASSERT_TRUE(loaded.has_value()) << loaded.error().ToString();
  EXPECT_EQ(*loaded, index);
}

TEST_F(CatalogTest, IndexOnAMissingTableIsRejected) {
  Catalog catalog = OpenCatalog();
  IndexSchema index;
  index.name = "orphan";
  index.table = "nope";
  index.columns = {"x"};
  auto status = catalog.CreateIndex(index);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kTableNotFound);
}

TEST_F(CatalogTest, IndexOnAMissingColumnIsRejected) {
  Catalog catalog = OpenCatalog();
  TableSchema table = DocsSchema();
  ASSERT_TRUE(catalog.CreateTable(table).has_value());

  IndexSchema index;
  index.name = "bad";
  index.table = "docs";
  index.columns = {"nonexistent"};
  auto status = catalog.CreateIndex(index);
  ASSERT_FALSE(status.has_value());
  EXPECT_EQ(status.error().code(), ErrorCode::kColumnNotFound);
}

TEST_F(CatalogTest, IndexesOnTableFiltersByTable) {
  Catalog catalog = OpenCatalog();
  TableSchema docs = DocsSchema("docs");
  TableSchema notes = DocsSchema("notes");
  ASSERT_TRUE(catalog.CreateTable(docs).has_value());
  ASSERT_TRUE(catalog.CreateTable(notes).has_value());

  for (const auto& [name, table] :
       std::vector<std::pair<std::string, std::string>>{
           {"i_docs_1", "docs"}, {"i_docs_2", "docs"}, {"i_notes", "notes"}}) {
    IndexSchema index;
    index.name = name;
    index.table = table;
    index.columns = {"title"};
    ASSERT_TRUE(catalog.CreateIndex(index).has_value());
  }

  auto on_docs = catalog.IndexesOnTable("docs");
  ASSERT_TRUE(on_docs.has_value()) << on_docs.error().ToString();
  EXPECT_EQ(on_docs->size(), 2U);
  auto on_notes = catalog.IndexesOnTable("notes");
  ASSERT_TRUE(on_notes.has_value()) << on_notes.error().ToString();
  EXPECT_EQ(on_notes->size(), 1U);
}

TEST_F(CatalogTest, DropTableRemovesItsIndexesToo) {
  Catalog catalog = OpenCatalog();
  TableSchema table = DocsSchema();
  ASSERT_TRUE(catalog.CreateTable(table).has_value());
  IndexSchema index;
  index.name = "docs_title";
  index.table = "docs";
  index.columns = {"title"};
  ASSERT_TRUE(catalog.CreateIndex(index).has_value());

  ASSERT_TRUE(catalog.DropTable("docs").has_value());

  auto exists = catalog.TableExists("docs");
  ASSERT_TRUE(exists.has_value()) << exists.error().ToString();
  EXPECT_FALSE(*exists);
  auto indexes = catalog.ListIndexes();
  ASSERT_TRUE(indexes.has_value()) << indexes.error().ToString();
  EXPECT_TRUE(indexes->empty());
}

TEST_F(CatalogTest, ManyTablesSplitTheCatalogTreeAndStillReadBack) {
  // Enough entries to force the catalog tree past a single leaf, which is what
  // proves the catalog really is going through the B+Tree path rather than
  // fitting incidentally on one page.
  constexpr int kTables = 300;
  {
    Catalog catalog = OpenCatalog();
    for (int i = 0; i < kTables; ++i) {
      TableSchema schema = DocsSchema("table_" + std::to_string(i));
      ASSERT_TRUE(catalog.CreateTable(schema).has_value()) << i;
    }
    ASSERT_TRUE(pager().Flush().has_value());
  }

  OpenPager();
  Catalog reopened = OpenCatalog();
  auto tables = reopened.ListTables();
  ASSERT_TRUE(tables.has_value()) << tables.error().ToString();
  EXPECT_EQ(tables->size(), static_cast<std::size_t>(kTables));

  for (int i = 0; i < kTables; ++i) {
    auto loaded = reopened.GetTable("table_" + std::to_string(i));
    ASSERT_TRUE(loaded.has_value()) << i << ": " << loaded.error().ToString();
    EXPECT_TRUE(loaded->root.IsValid());
  }
}

}  // namespace
}  // namespace vectorlite

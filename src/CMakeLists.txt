# Subsystems are added in dependency order (SPEC 3). Each subdirectory only
# calls target_sources(vectorlite PRIVATE ...) for its own translation units.
add_subdirectory(common)
add_subdirectory(util)
add_subdirectory(storage)
add_subdirectory(pager)
add_subdirectory(btree)
add_subdirectory(vector)
add_subdirectory(wal)
add_subdirectory(transaction)
add_subdirectory(catalog)
add_subdirectory(parser)
add_subdirectory(planner)
add_subdirectory(execution)

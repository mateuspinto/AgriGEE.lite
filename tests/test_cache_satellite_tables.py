"""Every satellite the API accepts must be cacheable.

A source that is exported and listed by ``GET /satellites`` but has no table in
the cache answers a SITS request with a ``CatalogException`` raised from the
*store* path — that is, after Earth Engine has already computed and returned
the rows. Nothing upstream of the store notices, so the failure looks like a
broken data source rather than a missing line in a list.

That is exactly what happened: ``init_cache`` created tables from a
hand-written list, an upstream sync dropped one entry from it, and nine later
additions were never added at all. These tests guard the two halves of the fix
— discovery covering the registry, and the store path creating a table it finds
missing.
"""

import duckdb
import polars as pl
from shapely.geometry import Point

from agrigee_lite.api._satellites import REGISTRY
from agrigee_lite.cache.backend import (
    _default_satellites,
    _ensure_schema_duck,
    _requires_constructor_args,
    store_sits_polars,
)


def _table_names(conn: duckdb.DuckDBPyConnection) -> set[str]:
    return {row[0] for row in conn.execute("SHOW TABLES").fetchall()}


def test_discovery_covers_every_registry_satellite_that_needs_no_arguments() -> None:
    discovered = {satellite.shortName for satellite in _default_satellites()}
    missing = sorted(
        name
        for name, cls in REGISTRY.items()
        if not _requires_constructor_args(cls) and cls().shortName not in discovered
    )
    assert missing == [], f"registry satellites with no cache table: {missing}"


def test_the_two_parameterised_variants_get_their_own_tables() -> None:
    # s2/s2sr and s1a/s1d are separate shortNames reachable only through a
    # constructor argument, so no argument-free discovery finds them.
    discovered = {satellite.shortName for satellite in _default_satellites()}
    assert {"s2", "s2sr", "s1a", "s1d"} <= discovered


def test_a_satellite_with_no_table_gets_one_on_first_write(tmp_path) -> None:
    # TwoSatelliteFusion derives its shortName from its two operands, so it can
    # never be pre-created — the store path is its only route into the cache.
    conn = duckdb.connect(str(tmp_path / "cache.duckdb"))
    _ensure_schema_duck(conn)
    satellite = REGISTRY["Sentinel2"](bands={"red"})
    assert satellite.shortName not in _table_names(conn)

    store_sits_polars(
        conn,
        pl.DataFrame({"timestamp": ["2024-01-05"], "red": [0.25]}),
        Point(-49.58, -16.88),
        "2024-01-01",
        "2024-01-10",
        satellite,
        None,
        1e8,
    )

    assert satellite.shortName in _table_names(conn)

"""
Behaviour tests for MapBiomasTransitionC11.

Like the rest of tests/get, these hit Earth Engine.  The fixtures use a
pasture-to-cropland frontier in Mato Grosso, where the pasture-to-crop
conversion is well documented and heavy, so the assertions can be about shape
and ordering rather than exact areas, which shift between collections.
"""

import polars as pl
import pytest
from shapely.geometry import box

import agrigee_lite as agl

# Hits Earth Engine; skipped unless credentials are configured (see tests/conftest.py).
pytestmark = pytest.mark.integration

# Sorriso, MT — pasture converted to soy through the 1990s and 2000s.
FRONTIER_GEOMETRY = box(-55.90, -12.70, -55.80, -12.60)

PASTURE = (15,)
CROPS = (18, 19, 20, 35, 36, 39, 40, 41, 46, 47, 48, 62)
FOREST = (1, 3, 4, 5, 6, 49)

FIRST_TRANSITION_YEAR = 1986
LAST_TRANSITION_YEAR = 2025


@pytest.fixture(scope="module")
def pasture_to_crop() -> pl.DataFrame:
    return agl.get.sits(
        FRONTIER_GEOMETRY,
        "1900-01-01",
        "2050-01-01",
        agl.sat.MapBiomasTransitionC11(PASTURE, CROPS),
    )


def test_returns_a_single_summary_row(pasture_to_crop: pl.DataFrame) -> None:
    # A static product: one row for the geometry, not one per year.
    assert len(pasture_to_crop) == 1


def test_a_known_conversion_frontier_reports_converted_area(pasture_to_crop: pl.DataFrame) -> None:
    assert pasture_to_crop.get_column("transitionedHectares").to_list()[0] > 0


def test_the_reported_years_fall_inside_the_collection(pasture_to_crop: pl.DataFrame) -> None:
    first = pasture_to_crop.get_column("firstTransitionYear").to_list()[0]
    last = pasture_to_crop.get_column("lastTransitionYear").to_list()[0]
    assert FIRST_TRANSITION_YEAR <= first <= last <= LAST_TRANSITION_YEAR


def test_hectares_follow_the_pixel_count(pasture_to_crop: pl.DataFrame) -> None:
    # 30 m pixels, so one pixel is 0.09 ha. This is the identity the per-year
    # area statistics are built on downstream; if it drifts, every hectare
    # figure the feature reports is wrong.
    pixels = pasture_to_crop.get_column("validPixelsCount").to_list()[0]
    hectares = pasture_to_crop.get_column("transitionedHectares").to_list()[0]
    assert hectares == pytest.approx(pixels * 0.09, rel=1e-6)


def test_a_transition_that_never_happens_reports_zero_rather_than_nothing() -> None:
    # Cropland reverting to mangrove, 500 km inland. A caller has to be able to
    # tell "no transition here" from "the request failed", so this must still
    # return a row.
    series = agl.get.sits(
        FRONTIER_GEOMETRY,
        "1900-01-01",
        "2050-01-01",
        agl.sat.MapBiomasTransitionC11(CROPS, (5,)),
    )
    assert len(series) == 1
    assert series.get_column("transitionedHectares").to_list()[0] == 0
    assert series.get_column("firstTransitionYear").to_list()[0] == 0


def test_source_and_target_are_not_interchangeable() -> None:
    # Forest -> pasture and pasture -> forest are different questions. On a
    # cleared frontier the first must dominate; a symmetric result would mean
    # the source/target remap is being applied to the wrong year.
    cleared = agl.get.sits(
        FRONTIER_GEOMETRY, "1900-01-01", "2050-01-01",
        agl.sat.MapBiomasTransitionC11(FOREST, (15,)),
    ).get_column("transitionedHectares").to_list()[0]
    regrown = agl.get.sits(
        FRONTIER_GEOMETRY, "1900-01-01", "2050-01-01",
        agl.sat.MapBiomasTransitionC11((15,), FOREST),
    ).get_column("transitionedHectares").to_list()[0]
    assert cleared > regrown


def test_empty_class_sets_are_rejected_at_construction() -> None:
    # A silent empty result here would read as "nothing changed", which is a
    # far worse answer than an error.
    with pytest.raises(ValueError):
        agl.sat.MapBiomasTransitionC11((), CROPS)
    with pytest.raises(ValueError):
        agl.sat.MapBiomasTransitionC11(PASTURE, ())

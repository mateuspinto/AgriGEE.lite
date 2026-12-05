"""
Behaviour tests for the Collection 11 annual image stacks.

Like the rest of tests/get, these hit Earth Engine. They use a soy/safrinha
field near Sorriso, MT, which is inside the Agriculture module's ten-state
footprint, so the second-crop assertions have data to work with.

What matters here is the band contract: the consumer downloads these and reads
one map per year out of the archive, so the band *names* are the interface.
"""

import pytest
from shapely.geometry import box

import agrigee_lite as agl

# Hits Earth Engine; skipped unless credentials are configured (see tests/conftest.py).
pytestmark = pytest.mark.integration

# Sorriso, MT — cerrado converted to soy, with a corn safrinha.
FIELD_GEOMETRY = box(-55.86, -12.66, -55.82, -12.62)

# A pasture tract near Barra do Garças, MT — carries mapped pasture vigour,
# which the Sorriso soy field above does not. The vigor asset is masked to
# pasture, so compute() needs a geometry that actually holds some.
PASTURE_GEOMETRY = box(-55.00, -15.50, -54.96, -15.46)

COVERAGE_YEARS = (1985, 2025)
SECOND_CROP_YEARS = (2000, 2025)
PASTURE_VIGOR_YEARS = (2000, 2025)


def _feature(start, end):
    import ee
    return ee.Feature(
        ee.Geometry(FIELD_GEOMETRY.__geo_interface__), {"s": start, "e": end, "0": 1})


def test_coverage_exports_one_band_per_year_named_for_the_year() -> None:
    # The band name is the interface: the consumer reads <year>.tif out of the
    # archive to know which map it is holding.
    image = agl.sat.MapBiomasCoverageImageC11().image(_feature("1985-01-01", "2025-12-31"))
    bands = image.bandNames().getInfo()
    assert bands == [str(year) for year in range(COVERAGE_YEARS[0], COVERAGE_YEARS[1] + 1)]


def test_second_crop_exports_only_the_years_it_maps() -> None:
    image = agl.sat.MapBiomasSecondCropImageC11().image(_feature("1985-01-01", "2025-12-31"))
    bands = image.bandNames().getInfo()
    assert bands[0] == str(SECOND_CROP_YEARS[0])
    assert bands[-1] == str(SECOND_CROP_YEARS[1])


def test_a_narrow_window_costs_a_narrow_export() -> None:
    # Forty-one bands when three were asked for is forty-one bands of download.
    image = agl.sat.MapBiomasCoverageImageC11().image(_feature("2020-01-01", "2022-12-31"))
    assert image.bandNames().getInfo() == ["2020", "2021", "2022"]


def test_a_window_beyond_coverage_is_clipped_to_it() -> None:
    image = agl.sat.MapBiomasCoverageImageC11().image(_feature("1900-01-01", "2100-12-31"))
    bands = image.bandNames().getInfo()
    assert bands[0] == str(COVERAGE_YEARS[0])
    assert bands[-1] == str(COVERAGE_YEARS[1])


def test_a_window_that_misses_the_product_is_rejected() -> None:
    # An empty export would look like "nothing was mapped here", which is the
    # wrong answer to "you asked for years this product does not have".
    with pytest.raises(ValueError):
        agl.sat.MapBiomasSecondCropImageC11().image(_feature("1985-01-01", "1990-12-31"))


def test_coverage_pixels_carry_the_published_class_codes() -> None:
    # A soy field in 2025 must read as Soja (39), not as an index or a fraction.
    series = agl.get.sits(
        FIELD_GEOMETRY, "2025-01-01", "2025-12-31", agl.sat.MapBiomasC11())
    assert series.get_column("class").to_list()[0] in agl.sat.MapBiomasCoverageImageC11().classes


def test_the_two_stacks_do_not_share_a_legend() -> None:
    # Code 1 is Milho in the second-crop product and Floresta in land cover.
    coverage = agl.sat.MapBiomasCoverageImageC11().classes
    second_crop = agl.sat.MapBiomasSecondCropImageC11().classes
    assert coverage[1]["label"] != second_crop[1]["label"]
    assert second_crop[1]["label"] == "Corn"


def test_compute_answers_with_a_fraction_rather_than_an_empty_frame() -> None:
    # These classes exist for /images, but a /sits call must not answer with an
    # empty frame — that reads as "no data here".
    series = agl.get.sits(
        FIELD_GEOMETRY, "2020-01-01", "2025-12-31", agl.sat.MapBiomasCoverageImageC11())
    assert len(series) == 1
    assert series.get_column("class").to_list()[0] in agl.sat.MapBiomasCoverageImageC11().classes
    assert 0 < series.get_column("percent").to_list()[0] <= 1


def test_pasture_vigor_exports_one_band_per_year_named_for_the_year() -> None:
    image = agl.sat.MapBiomasPastureVigorImageC11().image(_feature("2000-01-01", "2025-12-31"))
    bands = image.bandNames().getInfo()
    assert bands == [str(year) for year in range(PASTURE_VIGOR_YEARS[0], PASTURE_VIGOR_YEARS[1] + 1)]


def test_pasture_vigor_window_before_coverage_is_rejected() -> None:
    # The product starts in 2000; a 1990s-only window has no bands to export.
    with pytest.raises(ValueError):
        agl.sat.MapBiomasPastureVigorImageC11().image(_feature("1990-01-01", "1999-12-31"))


def test_pasture_vigor_legend_is_pt_br_three_degradation_classes() -> None:
    # The legend is the cross-repo contract the web degradation panel mirrors:
    # three codes, pt-BR labels, a red (severe) -> green (vigorous) ramp.
    classes = agl.sat.MapBiomasPastureVigorImageC11().classes
    assert set(classes) == {1, 2, 3}
    assert classes[1]["label"] == "Severa"
    assert classes[2]["label"] == "Intermediária"
    assert classes[3]["label"] == "Vigorosa"
    assert classes[1]["color"] != classes[3]["color"]


def test_pasture_vigor_compute_reports_a_vigour_class_over_pasture() -> None:
    # Like the other stacks, /images is the real route, but a /sits call over
    # actual pasture must answer with one of the three codes, not an empty frame.
    series = agl.get.sits(
        PASTURE_GEOMETRY, "2023-01-01", "2023-12-31", agl.sat.MapBiomasPastureVigorImageC11())
    assert len(series) == 1
    assert series.get_column("class").to_list()[0] in agl.sat.MapBiomasPastureVigorImageC11().classes
    assert 0 < series.get_column("percent").to_list()[0] <= 1


def test_compute_reports_no_area_because_the_sits_path_subsamples() -> None:
    # The reason this class reports a share and not hectares: validPixelsCount
    # is the count the reduction ran over, which on a 4.4 km field came back as
    # 655 against 22 201 real pixels. An area derived from it would be wrong by
    # a factor of thirty and look entirely plausible. The share itself is also
    # a subsampled one — see the class docstring; /images is the area-accurate
    # route, and it is what the app uses.
    series = agl.get.sits(
        FIELD_GEOMETRY, "2025-01-01", "2025-12-31", agl.sat.MapBiomasCoverageImageC11())
    assert "mappedHectares" not in series.columns
    assert series.get_column("validPixelsCount").to_list()[0] > 0

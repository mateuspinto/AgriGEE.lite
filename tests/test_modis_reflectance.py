"""
Unit tests for MODIS surface-reflectance scaling.

No Earth Engine calls: ``ee`` inside ``agrigee_lite.sat.modis`` is replaced by a
fake that evaluates the image arithmetic on plain numbers.
"""

import pytest

import agrigee_lite.sat.modis as modis
from agrigee_lite.cache.backend import _compute_params_hash


class _FakeImage:
    def __init__(self, value: float) -> None:
        self.value = value

    def multiply(self, factor: float) -> "_FakeImage":
        return _FakeImage(self.value * factor)

    def addBands(self, other: "_FakeImage", overwrite: bool = False) -> "_FakeImage":
        assert overwrite, "scaled bands must replace the raw digital numbers"
        return other


class _FakeEE:
    @staticmethod
    def Image(img: "_FakeImage") -> "_FakeImage":
        return img

    @staticmethod
    def Number(n: float) -> float:
        return n


@pytest.mark.parametrize(
    "digital_number,reflectance",
    [
        (3000, 0.30),
        (450, 0.045),
        (0, 0.0),
        (-100, -0.01),
        (16000, 1.6),
    ],
)
def test_digital_numbers_become_surface_reflectance(monkeypatch, digital_number, reflectance) -> None:
    monkeypatch.setattr(modis, "ee", _FakeEE)

    assert modis.modis_to_reflectance(_FakeImage(digital_number)).value == pytest.approx(reflectance)


def test_evi2_on_scaled_bands_matches_reflectance_formula(monkeypatch) -> None:
    # EVI2's "+ 1" is not scale-invariant: it is only right on real reflectance.
    monkeypatch.setattr(modis, "ee", _FakeEE)
    red = modis.modis_to_reflectance(_FakeImage(500)).value
    nir = modis.modis_to_reflectance(_FakeImage(3000)).value

    evi2 = 2.5 * (nir - red) / (nir + 2.4 * red + 1)

    assert evi2 == pytest.approx(2.5 * 0.25 / 1.42)


@pytest.mark.parametrize("satellite_class", [modis.ModisDaily, modis.Modis8Days])
def test_scale_factor_is_part_of_the_cache_key(satellite_class) -> None:
    satellite = satellite_class(indices={"ndvi"})
    assert satellite.log_dict()[satellite_class.__name__]["reflectanceScaleFactor"] == modis.MODIS_SR_SCALE_FACTOR

    # A satellite as configured before the fix (no scale attribute) must hash
    # differently, so results cached with the old scaling are not reused.
    legacy = satellite_class(indices={"ndvi"})
    del legacy.reflectanceScaleFactor

    assert _compute_params_hash(satellite, {"mean"}, 1000) != _compute_params_hash(legacy, {"mean"}, 1000)

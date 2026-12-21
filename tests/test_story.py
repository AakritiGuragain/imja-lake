import numpy as np
import pytest

from imja_lake.areas import IMJA, TEST, TRAIN, VALIDATION
from imja_lake.story import FORECAST_YEAR, fit_trend, lake_at_centre, snow_and_ice


def test_lake_at_centre_ignores_other_water():
    probability = np.zeros((IMJA.size, IMJA.size))
    middle = IMJA.size // 2
    probability[middle - 5 : middle + 5, middle - 10 : middle + 10] = 0.9
    probability[:60, :60] = 0.9
    assert lake_at_centre(probability).sum() == 200


def test_no_lake_gives_an_empty_mask():
    assert not lake_at_centre(np.zeros((IMJA.size, IMJA.size))).any()


def test_trend_recovers_growth_that_speeds_up():
    years = np.arange(1990, 2025)

    def truth(year):
        return 0.6 + 0.01 * (year - 1990) + 0.0007 * (year - 1990) ** 2

    noise = np.random.default_rng(0).normal(0, 0.02, len(years))
    trend = fit_trend(years.tolist(), (truth(years) + noise).tolist())
    low, middle, high = trend["forecast"]
    assert low < truth(FORECAST_YEAR) < high
    assert low < middle < high
    assert trend["last_decade_per_year"] > 2 * trend["first_decade_per_year"]
    for year, area in trend["curve"]:
        assert area == pytest.approx(truth(year), abs=0.06)


def test_snow_on_land_and_ice_on_the_lake_are_separate():
    image = np.full((6, 80, 80), 0.1)
    lake = np.zeros((80, 80), bool)
    lake[35:45, 35:45] = True
    image[1][lake], image[3][lake], image[4][lake] = 0.9, 0.9, 0.05
    assert snow_and_ice(image, lake[None]) == (0, 1)


def test_test_area_is_far_from_training_areas():
    for area in TRAIN + VALIDATION:
        east = abs(area.lon - TEST[0].lon) * 98.4  # km per degree at this latitude
        north = abs(area.lat - TEST[0].lat) * 110.8
        assert max(east, north) > (area.size + TEST[0].size) * 0.03 / 2

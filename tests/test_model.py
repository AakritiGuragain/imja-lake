import numpy as np
import pytest
import torch

from imja_lake.model import GREEN, NIR, UNet, features, scores, water_rule


def test_unet_keeps_image_size():
    assert UNet()(torch.zeros(2, 8, 64, 64)).shape == (2, 1, 64, 64)


def test_scores_on_a_worked_example():
    predicted = np.array([1, 1, 1, 0])
    actual = np.array([0, 1, 1, 1])
    result = scores(predicted, actual)
    assert result["iou"] == pytest.approx(2 / 4)
    assert result["precision"] == result["recall"] == pytest.approx(2 / 3)


def test_water_rule_picks_water_over_rock():
    image = np.full((6, 1, 2), 0.2)
    image[GREEN, 0, 0], image[NIR, 0, 0] = 0.1, 0.02
    assert water_rule(image, 0.3).tolist() == [[True, False]]


def test_features_have_no_gaps():
    image = np.full((6, 8, 8), np.nan)
    assert np.isfinite(features(image)).all()

"""数据、指标及关键集成语义的最小回归测试。"""

import numpy as np
import pytest
import torch

from tabm_course.data import load_data
from tabm_course.metrics import regression_scores
from tabm_course.models import build_model, member_loss


def test_split_is_reproducible_and_disjoint(tmp_path):
    data = load_data("diabetes", tmp_path, 42)
    repeated = load_data("diabetes", tmp_path, 42)
    assert data.card == repeated.card
    indices = np.concatenate([data.train, data.val, data.test])
    np.testing.assert_array_equal(np.sort(indices), np.arange(len(data.y)))


def test_metrics_use_original_units():
    y = np.array([1.0, 3.0])
    result = regression_scores(y, np.array([2.0, 1.0]))
    assert result["rmse"] == pytest.approx(np.sqrt(2.5))
    assert result["mae"] == 1.5
    assert result["r2"] == -1.5


def test_member_loss_penalizes_cancelling_errors():
    assert member_loss(torch.tensor([[-1.0, 1.0]]), torch.tensor([0.0])).item() == 1.0


def test_official_tabm_shape():
    cfg = {"width": 32, "blocks": 2, "dropout": 0.1}
    model = build_model("tabm", 8, 4, cfg)
    assert model(torch.ones(5, 8)).shape == (5, 4, 1)

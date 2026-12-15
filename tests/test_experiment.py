"""数据、预处理、指标与集成语义的最小回归测试。"""

import numpy as np
import pytest
import torch

from tabm_course.data import load_data
from tabm_course.metrics import regression_scores
from tabm_course.models import build_model, member_loss, seed_everything
from tabm_course.preprocessing import fit_feature_transform, transform_features


def test_split_is_reproducible_disjoint_and_complete(tmp_path):
    data = load_data("diabetes", tmp_path, 42)
    repeated = load_data("diabetes", tmp_path, 42)
    assert data.card == repeated.card
    assert data.card["sizes"] == {"train": 282, "val": 71, "test": 89}
    indices = np.concatenate([data.train, data.val, data.test])
    np.testing.assert_array_equal(np.sort(indices), np.arange(len(data.y)))


def test_metrics_use_original_units():
    y = np.array([1.0, 3.0])
    result = regression_scores(y, np.array([2.0, 1.0]))
    assert result["rmse"] == pytest.approx(np.sqrt(2.5))
    assert result["mae"] == 1.5
    assert result["r2"] == -1.5


def test_metrics_reject_shape_mismatch():
    with pytest.raises(ValueError, match="aligned"):
        regression_scores(np.array([1.0, 2.0]), np.array([1.0]))


def test_member_loss_penalizes_cancelling_errors():
    loss = member_loss(torch.tensor([[-1.0, 1.0]]), torch.tensor([0.0]))
    assert loss.item() == 1.0


def test_official_tabm_shape():
    cfg = {"width": 32, "blocks": 2, "dropout": 0.1}
    model = build_model("tabm", 8, 4, cfg)
    assert model(torch.ones(5, 8)).shape == (5, 4, 1)


def test_mlp_shape():
    cfg = {"width": 32, "blocks": 2, "dropout": 0.1}
    model = build_model("mlp", 8, 1, cfg)
    assert model(torch.ones(5, 8)).shape == (5, 1)


def test_quantile_transform_is_fit_on_training_data():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(300, 4))
    shifted = rng.normal(loc=10.0, size=(50, 4))
    transformer = fit_feature_transform(train, "quantile", 0)
    train_t = transform_features(transformer, train)
    shifted_t = transform_features(transformer, shifted)
    assert train_t.shape == train.shape
    assert shifted_t.shape == shifted.shape
    assert abs(train_t.mean()) < 0.15
    assert abs(train_t.std() - 1.0) < 0.15
    assert np.isfinite(shifted_t).all()
    assert shifted_t.mean() > 1.0


def test_seed_everything_repeats_initialization():
    seed_everything(7)
    first = torch.randn(3)
    seed_everything(7)
    second = torch.randn(3)
    assert torch.equal(first, second)

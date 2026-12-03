"""回归指标定义。"""

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from tabm_course.data import FloatArray


def regression_scores(y: FloatArray, pred: FloatArray) -> dict[str, float]:
    """用原始目标单位计算 RMSE、MAE，并记录无量纲 R²。"""
    if y.ndim != 1 or y.shape != pred.shape:
        raise ValueError("Expected aligned one-dimensional targets and predictions")
    if not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("Non-finite targets or predictions")
    return {
        "rmse": float(root_mean_squared_error(y, pred)),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
    }

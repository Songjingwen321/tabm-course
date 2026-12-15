"""特征预处理。所有变换只在训练集上拟合，避免验证集和测试集泄漏。"""

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.preprocessing import QuantileTransformer, StandardScaler

FloatArray = NDArray[np.float64]
TransformKind = Literal["quantile", "standard"]


def fit_feature_transform(
    x_train: FloatArray, kind: TransformKind, seed: int
) -> QuantileTransformer | StandardScaler:
    """在训练集上拟合特征变换。

    Args:
        x_train: 形状为 (n_train, n_features) 的训练特征。
        kind: ``quantile`` 使用分位数正态化，``standard`` 使用标准化。
        seed: 分位数变换的随机种子。

    Returns:
        已拟合的 sklearn 变换器。

    Raises:
        ValueError: 变换类型未知，或输入不是二维有限数组。
    """
    if x_train.ndim != 2 or not np.isfinite(x_train).all():
        raise ValueError("Expected a finite two-dimensional training matrix")
    if kind == "quantile":
        n_quantiles = min(1000, len(x_train))
        return QuantileTransformer(
            n_quantiles=n_quantiles,
            output_distribution="normal",
            subsample=min(100_000, len(x_train)),
            random_state=seed,
        ).fit(x_train)
    if kind == "standard":
        return StandardScaler().fit(x_train)
    raise ValueError(f"Unknown feature transform: {kind}")


def transform_features(
    transformer: QuantileTransformer | StandardScaler, x: FloatArray
) -> FloatArray:
    """用已在训练集上拟合的变换器处理给定特征矩阵。"""
    return np.asarray(transformer.transform(x), dtype=np.float64)

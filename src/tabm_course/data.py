"""加载回归数据、固定划分并生成数据指纹。"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import fetch_california_housing, load_diabetes

FloatArray = NDArray[np.float64]
Indices = NDArray[np.int64]


@dataclass(frozen=True)
class Dataset:
    """数值输入 x 为 (N, D)，连续目标 y 为 (N,)。"""

    x: FloatArray
    y: FloatArray
    train: Indices
    val: Indices
    test: Indices
    card: dict[str, Any]


def load_data(name: str, cache: Path, split_seed: int) -> Dataset:
    """生成互斥且覆盖全部数据的约 64/16/20 划分。"""
    if name == "california":
        raw = fetch_california_housing(data_home=cache)
    elif name == "diabetes":
        raw = load_diabetes(scaled=False)
    else:
        raise ValueError(f"Unknown dataset: {name}")
    x = np.asarray(raw.data, dtype="<f8")
    y = np.asarray(raw.target, dtype="<f8")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"{name}: non-finite features or target")
    order = np.random.default_rng(split_seed).permutation(len(y)).astype("<i8")
    train, val, test = np.split(order, [int(0.64 * len(y)), int(0.80 * len(y))])
    digest = hashlib.sha256(x.tobytes())
    digest.update(y.tobytes())
    digest.update(json.dumps(raw.feature_names).encode())
    card = {
        "name": name,
        "rows": len(y),
        "features": list(raw.feature_names),
        "split_seed": split_seed,
        "sizes": dict(train=len(train), val=len(val), test=len(test)),
        "data_sha256": digest.hexdigest(),
        "split_sha256": hashlib.sha256(order.tobytes()).hexdigest(),
    }
    return Dataset(x, y, train, val, test, card)

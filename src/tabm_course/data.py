"""加载回归数据、生成固定划分并记录数据指纹。"""

import hashlib
import json
import logging
import shutil
import tarfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import fetch_california_housing, fetch_openml, load_diabetes

FloatArray = NDArray[np.float64]
Indices = NDArray[np.int64]

LOG = logging.getLogger(__name__)

CALIFORNIA_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
STATLIB_URL = "https://lib.stat.cmu.edu/datasets/houses.zip"
STATLIB_SHA256 = "8b18f0a01cf9c99a65174d18fa582aa31971dfe55a26ad794f3299937c3708d7"
STATLIB_LICENSE = "https://lib.stat.cmu.edu/datasets/"


@dataclass(frozen=True)
class Dataset:
    """数值特征 x 的形状为 (N, D)，连续目标 y 的形状为 (N,)。"""

    x: FloatArray
    y: FloatArray
    train: Indices
    val: Indices
    test: Indices
    card: dict[str, Any]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, path: Path, checksum: str) -> None:
    """下载并校验固定版本的公开数据文件。"""
    if path.exists() and _sha256(path) == checksum:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with (
        urllib.request.urlopen(url, timeout=120) as response,
        temporary.open("wb") as handle,
    ):
        shutil.copyfileobj(response, handle)
    if _sha256(temporary) != checksum:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch for {url}")
    temporary.replace(path)
    LOG.info("Downloaded %s to %s", url, path)


def _load_statlib_california(cache: Path) -> tuple[FloatArray, FloatArray, str]:
    """从 StatLib 原始文件重建 sklearn 的 8 特征口径。

    sklearn 的图床镜像在部分网络环境会返回 HTTP 403，因此保留原始 StatLib
    归档作为等价后备。``cadata.txt`` 每行依次为房价中位数、收入中位数、
    房龄、总房间数、总卧室数、人口、家庭数、纬度、经度。
    """
    archive = cache / "houses.zip"
    _download(STATLIB_URL, archive, STATLIB_SHA256)
    with zipfile.ZipFile(archive) as bundle:
        text = bundle.read("cadata.txt").decode("latin-1")

    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 9:
            continue
        try:
            rows.append([float(value) for value in parts])
        except ValueError:
            continue
    raw = np.asarray(rows, dtype="<f8")
    if raw.shape != (20640, 9):
        raise ValueError(f"Unexpected StatLib shape: {raw.shape}")

    x = np.column_stack(
        [
            raw[:, 1],
            raw[:, 2],
            raw[:, 3] / raw[:, 6],
            raw[:, 4] / raw[:, 6],
            raw[:, 5],
            raw[:, 5] / raw[:, 6],
            raw[:, 7],
            raw[:, 8],
        ]
    )
    y = raw[:, 0] / 100000.0
    return x, y, "StatLib houses.zip (cadata.txt), sklearn feature layout"


def _load_california(cache: Path) -> tuple[FloatArray, FloatArray, str]:
    """优先使用 sklearn 接口，失败时回退到 StatLib 原始归档。"""
    try:
        raw = fetch_california_housing(data_home=cache, n_retries=1, delay=0.1)
        return (
            np.asarray(raw.data, dtype="<f8"),
            np.asarray(raw.target, dtype="<f8"),
            "sklearn.datasets.fetch_california_housing",
        )
    except (OSError, urllib.error.URLError, tarfile.TarError) as exc:
        LOG.warning("sklearn download failed (%s); using StatLib archive", exc)
        return _load_statlib_california(cache)


def load_data(name: str, cache: Path, split_seed: int) -> Dataset:
    """加载数据并生成互斥、覆盖全部样本的约 64/16/20 划分。

    Args:
        name: 数据集名称，支持 ``california`` 、``house16h`` 和 ``diabetes``。
        cache: 数据缓存目录，只影响下载位置，不影响划分。
        split_seed: 固定划分使用的随机种子。

    Returns:
        Dataset: 原始特征、目标、三段索引和数据卡。

    Raises:
        ValueError: 数据集名称未知，或数据中存在非有限值。
    """
    if name == "california":
        x, y, source = _load_california(cache)
        features = CALIFORNIA_FEATURES
        license_url = STATLIB_LICENSE
        target_unit = "100,000 USD"
    elif name == "house16h":
        raw = fetch_openml(
            data_id=574, data_home=str(cache), as_frame=False, parser="liac-arff"
        )
        x = np.asarray(raw.data, dtype="<f8")
        y = np.asarray(raw.target, dtype="<f8")
        features = list(raw.feature_names)
        if x.shape != (22784, 16) or raw.target_names != ["price"]:
            raise ValueError("Unexpected OpenML 574 feature shape or target")
        source = "OpenML house_16H (data_id=574), target=price"
        license_url = (
            raw.details.get("licence") or raw.details.get("license") or "Unspecified"
        )
        target_unit = "price (original scale)"
    elif name == "diabetes":
        raw = load_diabetes(scaled=False)
        x = np.asarray(raw.data, dtype="<f8")
        y = np.asarray(raw.target, dtype="<f8")
        features = list(raw.feature_names)
        source = "sklearn.datasets.load_diabetes(scaled=False)"
        license_url = (
            "https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset"
        )
        target_unit = "disease progression score"
    else:
        raise ValueError(f"Unknown dataset: {name}")

    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
        raise ValueError(f"{name}: unexpected data shape x={x.shape}, y={y.shape}")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"{name}: non-finite features or target")

    order = np.random.default_rng(split_seed).permutation(len(y)).astype("<i8")
    train, val, test = np.split(order, [int(0.64 * len(y)), int(0.80 * len(y))])

    digest = hashlib.sha256(x.tobytes())
    digest.update(y.tobytes())
    digest.update(json.dumps(features).encode("utf-8"))
    card = {
        "name": name,
        "source": source,
        "license": license_url,
        "rows": len(y),
        "features": features,
        "target_unit": target_unit,
        "split_rule": "64/16/20 random permutation without replacement",
        "split_seed": split_seed,
        "sizes": {
            "train": len(train),
            "val": len(val),
            "test": len(test),
        },
        "data_sha256": digest.hexdigest(),
        "split_sha256": hashlib.sha256(order.tobytes()).hexdigest(),
    }
    return Dataset(x, y, train, val, test, card)

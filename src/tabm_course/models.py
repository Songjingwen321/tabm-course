"""MLP 基线、官方 TabM 接口与回归训练循环。"""

import copy
import logging
import os
import random
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error
from tabm import TabM
from torch import Tensor, nn
from torch.nn import functional as F

from tabm_course.data import Dataset, FloatArray
from tabm_course.preprocessing import fit_feature_transform, transform_features

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class FitResult:
    """模型预测、训练轨迹与资源开销。"""

    val: FloatArray
    test: FloatArray
    seconds: float
    params: int | None
    best_epoch: int | None
    history: list[dict[str, float | int]]


def seed_everything(seed: int) -> None:
    """固定 Python、NumPy 和 PyTorch 的随机源。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_model(name: str, features: int, k: int, cfg: dict[str, Any]) -> nn.Module:
    """创建同宽、同深度的 MLP 或官方 TabM 实现。

    Args:
        name: ``mlp`` 或 ``tabm``。
        features: 输入特征数。
        k: TabM 的隐式子模型数量；MLP 忽略此参数。
        cfg: 包含 width、blocks、dropout 的配置。

    Returns:
        未训练的 PyTorch 模型。
    """
    width, blocks, dropout = cfg["width"], cfg["blocks"], cfg["dropout"]
    if name == "tabm":
        return TabM.make(
            n_num_features=features,
            d_out=1,
            arch_type="tabm",
            k=k,
            d_block=width,
            n_blocks=blocks,
            dropout=dropout,
        )
    if name == "mlp":
        layers: list[nn.Module] = []
        for in_features in [features] + [width] * (blocks - 1):
            layers.extend(
                [nn.Linear(in_features, width), nn.ReLU(), nn.Dropout(dropout)]
            )
        layers.append(nn.Linear(width, 1))
        return nn.Sequential(*layers)
    raise ValueError(f"Unknown neural model: {name}")


def member_loss(outputs: Tensor, target: Tensor) -> Tensor:
    """按子模型计算 MSE。outputs 形状为 (B, K)，target 形状为 (B,)。"""
    return F.mse_loss(outputs, target[:, None].expand_as(outputs))


def _member_predictions(model: nn.Module, x: Tensor) -> Tensor:
    return model(x).reshape(len(x), -1)


@torch.inference_mode()
def _predict(model: nn.Module, x: Tensor, batch_size: int) -> FloatArray:
    """先对子模型预测取均值，再拼接为完整预测向量。"""
    model.eval()
    predicted = [
        _member_predictions(model, batch).mean(dim=1).cpu().numpy()
        for batch in x.split(batch_size)
    ]
    return np.concatenate(predicted).astype(np.float64)


def _fit_neural(
    model: nn.Module,
    x_train: Tensor,
    y_train: Tensor,
    x_val: Tensor,
    y_val: FloatArray,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[int, list[dict[str, float | int]]]:
    """训练神经网络，按整体集成预测的验证 RMSE 选择最佳轮次。"""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    generator = torch.Generator().manual_seed(seed)
    batch_size = cfg["batch_size"]
    best, best_epoch = float("inf"), 0
    history: list[dict[str, float | int]] = []
    checkpoint = None

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        order = torch.randperm(len(y_train), generator=generator).to(x_train.device)
        total = 0.0
        for batch in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = member_loss(
                _member_predictions(model, x_train[batch]), y_train[batch]
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            total += float(loss.detach()) * len(batch)

        rmse = float(root_mean_squared_error(y_val, _predict(model, x_val, batch_size)))
        history.append(
            {"epoch": epoch, "train_mse": total / len(y_train), "val_rmse": rmse}
        )
        LOG.info(
            "epoch=%d train_mse=%.6f val_rmse_scaled=%.6f",
            epoch,
            total / len(y_train),
            rmse,
        )

        if rmse < best:
            best, best_epoch = rmse, epoch
            checkpoint = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= cfg["patience"]:
            break

    if checkpoint is None:
        raise RuntimeError("No valid checkpoint")
    model.load_state_dict(checkpoint)
    return best_epoch, history


def fit_model(
    name: str, k: int, data: Dataset, cfg: dict[str, Any], seed: int, device: str
) -> FitResult:
    """拟合模型并在验证集选择轮次，最后生成原目标尺度上的预测。

    Args:
        name: ``mlp``、``tabm`` 或 ``gbdt``。
        k: TabM 子模型数量。
        data: 已划分的数据集。
        cfg: 实验配置。
        seed: 随机种子。
        device: ``cpu``、``mps`` 或 ``cuda``。

    Returns:
        FitResult: 验证集与测试集预测、耗时、参数量和训练轨迹。
    """
    start = time.perf_counter()
    if name == "gbdt":
        tree = HistGradientBoostingRegressor(
            max_iter=cfg["gbdt_iterations"],
            early_stopping=False,
            random_state=seed,
        )
        tree.fit(data.x[data.train], data.y[data.train])
        seconds = time.perf_counter() - start
        return FitResult(
            tree.predict(data.x[data.val]),
            tree.predict(data.x[data.test]),
            seconds,
            None,
            None,
            [],
        )
    if name not in {"mlp", "tabm"}:
        raise ValueError(f"Unknown model: {name}")

    seed_everything(seed)
    transformer = fit_feature_transform(
        data.x[data.train], cfg["x_transform"], cfg["split_seed"]
    )
    x_np = transform_features(transformer, data.x)
    x = torch.tensor(x_np, dtype=torch.float32, device=device)

    raw_train = data.y[data.train]
    mean, scale = float(raw_train.mean()), float(raw_train.std()) or 1.0
    y_train = torch.tensor(
        (raw_train - mean) / scale, dtype=torch.float32, device=device
    )
    model = build_model(name, x.shape[1], k, cfg).to(device)
    best_epoch, history = _fit_neural(
        model,
        x[data.train],
        y_train,
        x[data.val],
        (data.y[data.val] - mean) / scale,
        cfg,
        seed,
    )
    seconds = time.perf_counter() - start
    return FitResult(
        _predict(model, x[data.val], cfg["batch_size"]) * scale + mean,
        _predict(model, x[data.test], cfg["batch_size"]) * scale + mean,
        seconds,
        sum(param.numel() for param in model.parameters() if param.requires_grad),
        best_epoch,
        history,
    )

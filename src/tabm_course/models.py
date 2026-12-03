"""MLP 基线、官方 TabM 接口与回归训练。"""

import copy
import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from tabm import TabM
from torch import Tensor, nn
from torch.nn import functional as F

from tabm_course.data import Dataset, FloatArray

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class FitResult:
    """模型预测、训练轨迹及资源记录。"""

    val: FloatArray
    test: FloatArray
    seconds: float
    params: int | None
    best_epoch: int | None
    history: list[dict[str, float | int]]


def build_model(name: str, features: int, k: int, cfg: dict[str, Any]) -> nn.Module:
    """创建同宽、同深度的 MLP 或 TabM。"""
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
    layers: list[nn.Module] = []
    for in_features in [features] + [width] * (blocks - 1):
        layers.extend([nn.Linear(in_features, width), nn.ReLU(), nn.Dropout(dropout)])
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


def member_loss(outputs: Tensor, target: Tensor) -> Tensor:
    """按成员计算 MSE。outputs 为 (B, K)，target 为 (B,)。"""
    return F.mse_loss(outputs, target[:, None].expand_as(outputs))


def _member_predictions(model: nn.Module, x: Tensor) -> Tensor:
    return model(x).reshape(len(x), -1)


@torch.inference_mode()
def _predict(model: nn.Module, x: Tensor, batch_size: int) -> FloatArray:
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
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    generator = torch.Generator().manual_seed(seed)
    batch_size = cfg["batch_size"]
    best, best_epoch = float("inf"), 0
    history = []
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
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        rmse = float(root_mean_squared_error(y_val, _predict(model, x_val, batch_size)))
        history.append(
            {"epoch": epoch, "train_mse": total / len(y_train), "val_rmse": rmse}
        )
        LOG.info("epoch=%d val_rmse_scaled=%.5f", epoch, rmse)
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
    """拟合模型，在验证集选择神经网络轮次，然后生成测试预测。"""
    start = time.perf_counter()
    if name == "gbdt":
        tree = HistGradientBoostingRegressor(
            max_iter=cfg["gbdt_iterations"], early_stopping=False, random_state=seed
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

    torch.manual_seed(seed)
    x_scaler = StandardScaler().fit(data.x[data.train])
    x = torch.tensor(x_scaler.transform(data.x), dtype=torch.float32, device=device)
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

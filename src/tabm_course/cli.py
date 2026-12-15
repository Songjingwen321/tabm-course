"""分阶段运行课程实验。"""

import argparse
import csv
import importlib.metadata
import json
import logging
import platform
import shutil
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from tabm_course.data import Dataset, load_data
from tabm_course.metrics import regression_scores
from tabm_course.models import fit_model
from tabm_course.summary import summarize

LOG = logging.getLogger(__name__)


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def environment() -> dict[str, Any]:
    """记录解释器、设备、依赖版本和 Git 状态。"""
    versions = {
        name: _version(name)
        for name in (
            "tabm-course",
            "tabm",
            "torch",
            "scikit-learn",
            "numpy",
            "matplotlib",
        )
    }
    git = shutil.which("git")
    revision = ["", ""]
    if git:
        revision = [
            subprocess.run(
                [git, *args], capture_output=True, text=True, check=False
            ).stdout.strip()
            for args in (["rev-parse", "HEAD"], ["status", "--porcelain"])
        ]
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "versions": versions,
        "git_commit": revision[0] or None,
        "git_dirty": bool(revision[1]) if revision[0] else None,
    }


def _json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _matrix(stage: str, cfg: dict[str, Any]) -> list[tuple[str, int, int]]:
    """返回阶段对应的 (模型, k, 种子) 运行矩阵。"""
    if stage == "offline":
        return [("tabm", 4, 1)]
    if stage == "smoke":
        return [
            (model, 4 if model == "tabm" else 1, 1) for model in ("mlp", "gbdt", "tabm")
        ]
    if stage == "baseline":
        return [(model, 1, seed) for model in ("mlp", "gbdt") for seed in cfg["seeds"]]
    ks = (
        [cfg["main_k"]]
        if stage == "main"
        else [k for k in cfg["k_values"] if k != cfg["main_k"]]
    )
    return [("tabm", k, seed) for k in ks for seed in cfg["seeds"]]


def _save_run(
    stage: str,
    folder: Path,
    model: str,
    k: int,
    seed: int,
    data: Dataset,
    cfg: dict[str, Any],
    device: str,
) -> None:
    """保存单次运行的预测、指标、训练轨迹和资源记录。"""
    folder.mkdir()
    LOG.info("%s model=%s k=%d seed=%d", stage, model, k, seed)
    with threadpool_limits(limits=cfg["threads"]):
        result = fit_model(model, k, data, cfg, seed, device)
    _json(folder / "history.json", result.history)
    np.savez_compressed(
        folder / "predictions.npz",
        val_index=data.val,
        val_true=data.y[data.val],
        val_pred=result.val,
        test_index=data.test,
        test_true=data.y[data.test],
        test_pred=result.test,
    )
    record = {
        "stage": stage,
        "model": model,
        "k": k,
        "seed": seed,
        "device": device,
        "params": result.params,
        "seconds": result.seconds,
        "best_epoch": result.best_epoch,
    }
    for split, idx, pred in (
        ("val", data.val, result.val),
        ("test", data.test, result.test),
    ):
        record.update(
            {
                f"{split}_{key}": val
                for key, val in regression_scores(data.y[idx], pred).items()
            }
        )
    with (folder / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(record))
        writer.writeheader()
        writer.writerow(record)
    print(f"{model} k={k} seed={seed} val_RMSE={record['val_rmse']:.5f} ({folder})")


def _run(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    stage = args.stage
    if stage in {"offline", "smoke"}:
        cfg.update(epochs=2, patience=2, width=32, gbdt_iterations=10)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable. Use --device cpu.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu.")
    torch.set_num_threads(cfg["threads"])

    data = load_data(
        "diabetes" if stage == "offline" else args.dataset,
        args.cache,
        cfg["split_seed"],
    )
    print(json.dumps(data.card, ensure_ascii=False, indent=2), flush=True)
    if stage == "data":
        args.output.mkdir(parents=True, exist_ok=True)
        _json(args.output / "data-card.json", data.card)
        return

    folder = args.output / stage
    if folder.exists():
        raise FileExistsError(
            f"{folder} already exists. Archive it or select a new --output."
        )
    folder.mkdir(parents=True)
    _json(
        folder / "manifest.json",
        {
            "created_at": datetime.now(UTC).isoformat(),
            "data": data.card,
            "config": cfg,
            "environment": environment(),
            "device": args.device,
        },
    )
    handler = logging.FileHandler(folder / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    try:
        for model, k, seed in _matrix(stage, cfg):
            _save_run(
                stage,
                folder / f"{model}-k{k}-seed{seed}",
                model,
                k,
                seed,
                data,
                cfg,
                args.device,
            )
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def main() -> None:
    """解析命令并运行选定阶段。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "check",
            "offline",
            "data",
            "smoke",
            "baseline",
            "main",
            "ablation",
            "summary",
        ],
    )
    parser.add_argument(
        "--dataset", choices=["california", "house16h"], default="california"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/california.toml"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.stage == "check":
        print(json.dumps(environment(), ensure_ascii=False, indent=2))
        return
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    if args.stage == "summary":
        summarize(args.output, cfg)
        return
    _run(args, cfg)


if __name__ == "__main__":
    main()

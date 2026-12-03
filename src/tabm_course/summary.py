"""核对正式实验完整性并汇总。"""

import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

METRICS = ("val_rmse", "test_rmse", "test_mae", "test_r2", "seconds")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read_rows(root: Path, cfg: dict[str, Any]) -> list[dict[str, str]]:
    rows = []
    reference = None
    for stage in ("baseline", "main", "ablation"):
        manifest = json.loads(
            (root / stage / "manifest.json").read_text(encoding="utf-8")
        )
        signature = (manifest["data"], manifest["config"], manifest["device"])
        if manifest["config"] != cfg or (
            reference is not None and signature != reference
        ):
            raise ValueError(f"Incompatible data, device or config in {stage}")
        reference = signature
        for path in sorted((root / stage).glob("*/metrics.csv")):
            with path.open(newline="", encoding="utf-8") as handle:
                rows.extend(csv.DictReader(handle))
    return rows


def _plot(output: Path, groups: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tabm = sorted(
        (row for row in groups if row["model"] == "tabm"), key=lambda row: row["k"]
    )
    ks = [row["k"] for row in tabm]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    axes[0].errorbar(
        ks,
        [row["test_rmse_mean"] for row in tabm],
        yerr=[row["test_rmse_sd"] for row in tabm],
        marker="o",
        capsize=4,
    )
    axes[1].plot(ks, [row["params"] for row in tabm], marker="s")
    for ax, label in zip(
        axes, ["Test RMSE (mean ± SD)", "Trainable parameters"], strict=True
    ):
        ax.set(xlabel="Ensemble size k", ylabel=label, xticks=ks)
        ax.grid(alpha=0.25)
    fig.savefig(output / "k_sensitivity.png", dpi=180)
    plt.close(fig)


def summarize(root: Path, cfg: dict[str, Any]) -> None:
    """核对种子、数据与运行配置后生成完整统计和图表。"""
    rows = _read_rows(root, cfg)
    pairs = [("mlp", 1), ("gbdt", 1)] + [("tabm", k) for k in cfg["k_values"]]
    expected = {(model, k, seed) for model, k in pairs for seed in cfg["seeds"]}
    actual = {(row["model"], int(row["k"]), int(row["seed"])) for row in rows}
    if actual != expected or len(actual) != len(rows):
        raise ValueError(
            f"Incomplete or duplicate runs. Missing={sorted(expected - actual)}"
        )
    groups = []
    for model, k in pairs:
        subset = [row for row in rows if row["model"] == model and int(row["k"]) == k]
        group: dict[str, Any] = {
            "model": model,
            "k": k,
            "runs": len(subset),
            "params": int(subset[0]["params"]) if subset[0]["params"] else None,
        }
        for metric in METRICS:
            values = [float(row[metric]) for row in subset]
            group[f"{metric}_mean"] = mean(values)
            group[f"{metric}_sd"] = stdev(values)
        groups.append(group)
    output = root / "summary"
    output.mkdir(exist_ok=True)
    _write_csv(output / "per_run.csv", rows)
    _write_csv(output / "mean_sd.csv", groups)
    _plot(output, groups)
    print(f"Summary: {len(rows)} runs in {output}")

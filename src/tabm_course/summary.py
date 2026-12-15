"""核对正式实验完整性，汇总均值、标准差、配对差值与图表。"""

import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

METRICS = ("val_rmse", "test_rmse", "test_mae", "test_r2", "seconds")
STAGES = ("baseline", "main", "ablation")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read_rows(root: Path, cfg: dict[str, Any]) -> list[dict[str, str]]:
    """读取三个阶段的结果，并拒绝数据、设备或配置不一致的运行。"""
    rows: list[dict[str, str]] = []
    reference = None
    for stage in STAGES:
        manifest_path = root / stage / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing stage manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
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


def _paired_deltas(
    rows: list[dict[str, str]], cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    """按种子计算 TabM 相对基线的误差差值和相对提升。

    RMSE 差值负值表示 TabM 更好；论文对回归使用 R² 相对提升，因此同时输出
    ``relative_r2_*``，避免把 RMSE 百分比与论文的 R² 百分比直接比较。
    """
    lookup = {(row["model"], int(row["k"]), int(row["seed"])): row for row in rows}
    records = []
    for k in cfg["k_values"]:
        for seed in cfg["seeds"]:
            tabm_row = lookup[("tabm", k, seed)]
            mlp_row = lookup[("mlp", 1, seed)]
            gbdt_row = lookup[("gbdt", 1, seed)]
            tabm = float(tabm_row["test_rmse"])
            mlp = float(mlp_row["test_rmse"])
            gbdt = float(gbdt_row["test_rmse"])
            tabm_r2 = float(tabm_row["test_r2"])
            mlp_r2 = float(mlp_row["test_r2"])
            gbdt_r2 = float(gbdt_row["test_r2"])
            records.append(
                {
                    "seed": seed,
                    "tabm_k": k,
                    "tabm_test_rmse": tabm,
                    "mlp_test_rmse": mlp,
                    "gbdt_test_rmse": gbdt,
                    "delta_vs_mlp": tabm - mlp,
                    "delta_vs_gbdt": tabm - gbdt,
                    "relative_rmse_vs_mlp_pct": (tabm / mlp - 1.0) * 100.0,
                    "relative_rmse_vs_gbdt_pct": (tabm / gbdt - 1.0) * 100.0,
                    "tabm_test_r2": tabm_r2,
                    "mlp_test_r2": mlp_r2,
                    "gbdt_test_r2": gbdt_r2,
                    "relative_r2_vs_mlp_pct": (tabm_r2 / mlp_r2 - 1.0) * 100.0,
                    "relative_r2_vs_gbdt_pct": (tabm_r2 / gbdt_r2 - 1.0) * 100.0,
                }
            )
    return records


def _paired_summary(
    rows: list[dict[str, Any]], cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    """汇总每个 k 的配对差值和相对提升，便于报告直接引用。"""
    columns = (
        "delta_vs_mlp",
        "delta_vs_gbdt",
        "relative_rmse_vs_mlp_pct",
        "relative_rmse_vs_gbdt_pct",
        "relative_r2_vs_mlp_pct",
        "relative_r2_vs_gbdt_pct",
    )
    records = []
    for k in cfg["k_values"]:
        subset = [row for row in rows if int(row["tabm_k"]) == k]
        record: dict[str, Any] = {"tabm_k": k, "runs": len(subset)}
        for column in columns:
            values = [float(row[column]) for row in subset]
            record[f"{column}_mean"] = mean(values)
            record[f"{column}_sd"] = stdev(values)
        records.append(record)
    return records


def _plot(output: Path, groups: list[dict[str, Any]], card: dict[str, Any]) -> None:
    """绘制集成规模对误差、参数量和训练时间的影响。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tabm = sorted(
        (row for row in groups if row["model"] == "tabm"), key=lambda row: row["k"]
    )
    references = {row["model"]: row for row in groups if row["model"] != "tabm"}
    ks = [row["k"] for row in tabm]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), layout="constrained")
    axes[0].errorbar(
        ks,
        [row["test_rmse_mean"] for row in tabm],
        yerr=[row["test_rmse_sd"] for row in tabm],
        marker="o",
        linewidth=1.8,
        capsize=4,
        label="TabM (mean ± SD)",
    )
    for model, style in (("mlp", "--"), ("gbdt", ":")):
        if model in references:
            axes[0].axhline(
                references[model]["test_rmse_mean"],
                linestyle=style,
                linewidth=1.2,
                label=model.upper(),
            )
    axes[0].set_title("Test error")
    axes[0].set_ylabel(f"RMSE ({card['target_unit']}, lower is better)")
    axes[0].legend(fontsize=8, frameon=False)

    axes[1].plot(ks, [row["params"] for row in tabm], marker="s", linewidth=1.8)
    axes[1].set_title("Trainable parameters")
    axes[1].set_ylabel("Parameter count")

    axes[2].errorbar(
        ks,
        [row["seconds_mean"] for row in tabm],
        yerr=[row["seconds_sd"] for row in tabm],
        marker="^",
        linewidth=1.8,
        capsize=4,
    )
    axes[2].set_title("Training time")
    axes[2].set_ylabel("Seconds (CPU)")

    for ax in axes:
        ax.set_xlabel("Ensemble size k")
        ax.set_xticks(ks)
        ax.grid(alpha=0.25)
    fig.suptitle(f"TabM ensemble-size sensitivity on {card['name']}")
    fig.savefig(output / "k_sensitivity.png", dpi=200)
    fig.savefig(output / "k_sensitivity.pdf")
    plt.close(fig)


def summarize(root: Path, cfg: dict[str, Any]) -> None:
    """核对种子、数据与运行配置后，生成完整统计、配对差值与图表。"""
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
    output.mkdir(parents=True, exist_ok=True)
    paired = _paired_deltas(rows, cfg)
    _write_csv(output / "per_run.csv", rows)
    _write_csv(output / "mean_sd.csv", groups)
    _write_csv(output / "paired_deltas.csv", paired)
    _write_csv(output / "paired_mean_sd.csv", _paired_summary(paired, cfg))
    card = json.loads((root / "main" / "manifest.json").read_text(encoding="utf-8"))[
        "data"
    ]
    _plot(output, groups, card)
    print(f"Summary: {len(rows)} runs in {output}")

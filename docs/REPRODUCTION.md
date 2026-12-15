# 复现卡：TabM 在 California Housing 上的集成规模验证

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 原论文 | Gorishniy Y., Kotelnikov A., Babenko A. *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*. ICLR 2025. |
| 论文文件 | `docs/references/TabM_Advancing_tabular_d.pdf` |
| 官方代码 | <https://github.com/yandex-research/tabm>，Apache-2.0 |
| 本项目代码 | `tabm-course 0.1.0`，通过 PyPI `tabm==0.0.3` 调用官方实现 |
| 数据 | California Housing，StatLib / scikit-learn，20,640 x 8 |
| 划分 | 固定随机 64/16/20，种子 42：13,209 / 3,303 / 4,128 |
| 主指标 | 测试 RMSE（10 万美元），越低越好；辅以 MAE、R² |
| 重复 | 3 个固定种子（1、2、3） |
| 评估协议 | 固定 train/val/test 划分 + 多种子重训；论文未使用 10 折交叉验证 |
| 深入分析 | k = 4、8、16 的误差、可训练参数量、训练耗时 |
| 运行环境 | Windows 11，CPU Intel Ultra 9 275HX，Python 3.14.3，torch 2.13.0+cpu，8 线程 |

## 复现目标

在固定划分和固定训练预算下，比较 TabM（主实验 k=16）、普通 MLP 与
HistGradientBoosting 的测试 RMSE，并分析 k 从 4 增大到 16 时误差、参数量和训练耗时
如何变化。对应论文图 2、图 7 与 5.3 节的单数据集缩小版验证。

## 关键命令

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"

ruff check .
ruff format --check .
pytest -q

tabm-course offline
tabm-course data --output runs/reproduction
tabm-course smoke
tabm-course baseline --output runs/reproduction
tabm-course main --output runs/reproduction
tabm-course ablation --output runs/reproduction
tabm-course summary --output runs/reproduction
```

上述复跑结果在 `runs/reproduction/`；已归档结果在 `results/california/`。每次运行包含 `metrics.csv`、`history.json`、
`predictions.npz`；每个阶段包含 `manifest.json` 和 `run.log`；汇总位于
`results/california/summary/`。

## 主要结果

| 模型 | k | 测试 RMSE（均值 ± 标准差） | 测试 MAE | 测试 R² | 可训练参数 | 训练耗时/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 1 | 0.5035 ± 0.0011 | 0.3410 | 0.8117 | 17,793 | 9.97 ± 7.13 |
| HistGBR | — | **0.4539 ± 0.0000** | **0.2988** | **0.8469** | — | 1.24 ± 1.55 |
| TabM | 4 | 0.4970 ± 0.0012 | 0.3372 | 0.8165 | 20,516 | 23.37 ± 13.49 |
| TabM | 8 | 0.4954 ± 0.0011 | 0.3372 | 0.8177 | 23,624 | 27.69 ± 2.24 |
| TabM | 16 | 0.4992 ± 0.0007 | 0.3359 | 0.8149 | 29,840 | 62.71 ± 12.87 |

测试集 n=4,128。表中为 3 个种子的均值和样本标准差。最佳 RMSE 加粗。

按种子配对差值（TabM − 基线，负值表示 TabM 更好）：

| k | 相对 MLP 的 RMSE 差值 | 相对 HistGBR 的 RMSE 差值 |
| ---: | ---: | ---: |
| 4 | −0.00645 ± 0.00112 | +0.04313 ± 0.00123 |
| 8 | −0.00812 ± 0.00133 | +0.04147 ± 0.00108 |
| 16 | −0.00433 ± 0.00142 | +0.04525 ± 0.00069 |

论文对回归任务的相对提升使用 R² 口径，因此另列相对变化（负值表示 TabM 更差）：

| k | RMSE 相对 MLP | R² 相对 MLP | RMSE 相对 HistGBR | R² 相对 HistGBR |
| ---: | ---: | ---: | ---: | ---: |
| 4 | −1.28% ± 0.22 | +0.59% ± 0.10 | +9.50% ± 0.27 | −3.60% ± 0.11 |
| 8 | −1.61% ± 0.26 | +0.74% ± 0.12 | +9.14% ± 0.24 | −3.45% ± 0.09 |
| 16 | −0.86% ± 0.28 | +0.40% ± 0.13 | +9.97% ± 0.15 | −3.78% ± 0.06 |

## 主张判定

| 编号 | 主张 | 判定 | 依据 |
| --- | --- | --- | --- |
| C1 | TabM 的测试误差低于普通 MLP | **支持** | k=16 比 MLP 低 0.0043 RMSE（−0.86%）；按论文 R² 口径为 +0.40%；3 个种子配对差值均为负 |
| C2 | TabM 能与 GBDT 竞争 | **不支持** | TabM 最好的 k=8 仍比 HistGBR 高 0.0415 RMSE（+9.1%），R² 低 3.45%；3 个种子一致 |
| C3 | 增大 k 可降低误差但收益递减 | **部分支持** | 4→8 降低 0.0017；8→16 反而升高 0.0038，最优在 k=8，呈非单调 |
| C4 | 集成规模带来参数量与训练时间开销 | **支持** | 参数量 20,516→23,624→29,840 单调增加；耗时随 k 增加，k=16 明显更高 |

## 解释与差异

- **TabM 略优于 MLP**：方向与论文“参数高效集成能稳定改善 MLP”一致。按论文的 R²
  相对提升口径，本项目 k=16 为 +0.40%；论文 46 数据集均值是 TabM 2.15%、TabM♠
  2.07%。本项目是 California 单数据集、k=16、共享批次，不能直接把 0.40% 与 2.07%
  当作同一实验的数值差异。
- **GBDT 更强**：California Housing 是树模型通常很强的数据集；论文的 GBDT 基线是
  经过调参的 XGBoost/LightGBM/CatBoost，而本项目使用固定的 HistGradientBoosting，
  且 TabM 使用固定的 128 宽、2 个 block、60 轮小配置，没有逐数据集调参。论文主张是
  46 个数据集上的整体排名，并不保证每个数据集都优于 GBDT。
- **k 非单调**：论文 5.3 节明确指出 k 过大会有害，且“模型越大越能容纳更多子模型”。
  本项目宽度 128、2 个 block 属于小模型，k=16 可能超出其有效容量；同时 k=16 的三个
  种子最佳轮次为 60、58、53，已触及 60 轮上限，训练预算也可能限制其表现。
- **超参与批次**：论文对每个模型/每个 k 分别调学习率，A.3 节指出 TabM 的最优学习率
  通常高于 MLP；本项目 MLP 与 TabM 共用 lr=0.002。论文主 TabM 使用独立子模型批次，
  官方接口共享输入批次，严格对应 TabM♠；论文称共享批次只有小幅损失。这两点都可能
  低估 TabM，尤其是 k=16 时。
- **训练耗时**：每个阶段第一次运行包含一次性的 PyTorch/BLAS 初始化，因此 k=4 的耗时
  标准差较大（38.9、16.1、15.0 秒）。k=16 的耗时显著更高，趋势仍清晰。
- **划分与预处理**：本项目使用固定随机划分和 sklearn 分位数正态化，而论文使用作者
  划分文件与自定义分位数归一化，因此绝对 RMSE 不应与论文逐位对照。

## 证据文件

- 数据卡：`results/california/data-card.json`
- 基线：`results/california/baseline/`
- 主方法：`results/california/main/`
- 参数敏感性：`results/california/ablation/`
- 汇总：`results/california/summary/mean_sd.csv`、`paired_deltas.csv`、
  `paired_mean_sd.csv`、`per_run.csv`
- 图：`results/california/summary/k_sensitivity.png`
- 环境：`results/california/environment.txt`、各阶段 `manifest.json`

## 局限

- 仅一个数据集，不能复现论文 46 数据集的聚合排名和百分比。
- 未做 Optuna 调参；MLP 与 TabM 共享固定小配置，绝对性能低于论文调参结果。
- 3 个种子只能描述波动，不能据此声称统计显著。
- 训练轮次上限 60，k=16 可能未完全收敛。
- 官方 `TabM` 接口默认让子模型共享同一批输入（论文 TabM♠ 的简化策略），与论文主结果
  的独立批次不完全相同。

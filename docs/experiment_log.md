# 实验记录

所有运行均使用 `configs/california.toml`、CPU、8 线程。下列命令按整理后的归档位置列出。冒烟记录在 `results/diagnostics/`，正式记录在 `results/california/`。

## E0 离线冒烟

- 目的：验证安装、官方 TabM 调用、训练循环和落盘链路。
- 命令：`tabm-course offline --output results/diagnostics`
- 数据：Diabetes（442 x 10），仅用于诊断。
- 配置覆盖：2 轮、宽度 32、GBDT 10 次迭代。
- 输出：`results/diagnostics/offline/tabm-k4-seed1/`
- 结果：2 轮后验证 RMSE 74.40154（糖尿病目标原单位）。
- 结论：链路可用；该结果不进入正式汇总。

## E1 数据核验

- 命令：`tabm-course data --output results/california`
- 数据：California Housing，20,640 行、8 个特征。
- 划分：13,209 / 3,303 / 4,128。
- 数据指纹：`20fc41650627d6b2db3911b6e495d9c93e3a9e90b622dfaff03650313794ac41`
- 划分指纹：`96f3193a409dcdb41e79bd593b0f5c6ab277c83ee904e768d3a65289fd1c2191`
- 输出：`results/california/data-card.json`
- 异常：scikit-learn 的 figshare 图床返回 HTTP 403，自动切换到 StatLib
  `houses.zip`；重建后的首行特征与目标、目标范围和 20,640 x 8 规模均与
  scikit-learn 口径一致。

## E2 正式链路冒烟

- 命令：`tabm-course smoke --output results/diagnostics`
- 配置覆盖：2 轮、宽度 32、GBDT 10 次迭代，各 1 个种子。
- 输出：`results/diagnostics/smoke/{mlp,gbdt,tabm}-*/`
- 验证 RMSE：MLP 0.63982，HistGBR 0.71350，TabM(k=4) 0.65156。
- 结论：三条链路均生成预测和指标，无 NaN；短训练结果仅用于诊断。

## E3 基线

- 命令：`tabm-course baseline --output results/california`
- 运行：MLP、HistGBR 各 3 个种子，共 6 条。
- 输出：`results/california/baseline/`
- 测试 RMSE：
  - MLP：0.50437、0.50384、0.50227，均值 0.50349，标准差 0.00109。
  - HistGBR：三次均为 0.45391；固定超参数且无早停，结果相同是预期行为。
- 训练耗时：MLP 18.19、6.33、5.40 秒（首次含框架初始化）；HistGBR 3.03、0.33、
  0.37 秒。
- 结论：基线结果有限且可复现；HistGBR 在 California Housing 上明显强于 MLP。

## E4 主方法

- 命令：`tabm-course main --output results/california`
- 运行：TabM k=16，3 个种子。
- 输出：`results/california/main/tabm-k16-seed{1,2,3}/`
- 测试 RMSE：0.49957、0.49837、0.49953，均值 0.49916，标准差 0.00069。
- 测试 R²：0.81490，MLP 为 0.81167；按论文口径 R² 相对提升 +0.40%，RMSE 相对降低
  −0.86%。
- 验证 RMSE：0.49166、0.48961、0.49248。
- 最佳轮次：60、58、53；种子 1 触及 60 轮上限。
- 训练耗时：77.35、57.58、53.19 秒。
- 结论：TabM 比 MLP 低 0.00433 RMSE，但比 HistGBR 高 0.04525；k=16 可能受 60 轮
  上限、小模型容量和共用学习率的限制。

## E5 参数敏感性

- 命令：`tabm-course ablation --output results/california`
- 运行：TabM k=4、8，各 3 个种子，共 6 条。
- 输出：`results/california/ablation/`
- 测试 RMSE：
  - k=4：0.49843、0.49610、0.49659，均值 0.49704，标准差 0.00123。
  - k=8：0.49472、0.49662、0.49478，均值 0.49537，标准差 0.00108。
- 参数量：20,516（k=4）、23,624（k=8）、29,840（k=16）。
- 训练耗时均值：23.37、27.69、62.71 秒。
- 结论：误差在 k=8 最低，k=16 回升；参数量单调增加，耗时随 k 增加。k 的影响不是
  单调递减，和论文“k 过大可能有害”的讨论一致。

## E6 汇总

- 命令：`tabm-course summary --output results/california`
- 校验：15 条运行，模型/k/种子组合完整且无重复；三个阶段的配置、数据和设备一致。
- 输出：
  - `results/california/summary/mean_sd.csv`
  - `results/california/summary/per_run.csv`
  - `results/california/summary/paired_deltas.csv`
  - `results/california/summary/paired_mean_sd.csv`
  - `results/california/summary/k_sensitivity.png` / `.pdf`
- 判定：C1 支持；C2 不支持；C3 部分支持；C4 支持。详见 `docs/REPRODUCTION.md`。

## 异常与处理记录

| 现象 | 处理 | 影响 |
| --- | --- | --- |
| figshare 下载 403 | 保留 sklearn 优先路径，失败后使用 StatLib 原始归档并校验 SHA-256 | 数据内容与 sklearn 口径一致；不改变划分 |
| 每阶段首轮耗时偏高 | 保留原始耗时，在报告中说明一次性初始化开销 | 不影响误差比较；耗时比较以均值和趋势为主 |
| k=16 的最佳轮次达到 60 | 不修改协议，记录为训练预算限制 | 可能低估 k=16 的最终性能 |
| HistGBR 三个种子结果相同 | 固定超参数、无早停，按预期解释 | 标准差为 0，不伪造波动 |

## 下一步（未包含在本次初版）

- 增加第二个数据集（如 House 16H 或 Diabetes 正式配置）以检验方向一致性；
- 按 k 分别调学习率，延长最大轮次，检查 k=16 是否仍劣于 k=8；
- 使用论文的独立子模型批次和真正的 XGBoost/LightGBM/CatBoost 基线；
- 增加 5–15 个种子并报告配对差值的置信区间。

## E7 第二个正式数据集 House-16H

- 执行人：宋婧雯。日期：2026-12-15（北京时间）。
- 目的：沿用 California 的训练协议，检验主方法相对 MLP、HistGBR 的误差排序及集成规模的影响。
- 数据：OpenML ID 574，目标 price，许可元数据为 Public。22,784 条记录、16 个特征。划分种子 42，训练／验证／测试分别为 14,581／3,646／4,557 条。RMSE 采用 price 原始尺度。
- 数据 SHA-256：`26c2c79037ed8d27f34ba1c1532afc5f03dc6e5240441fead63103adfeb30b26`。划分 SHA-256：`13955fbd8e61183e965b63794e68a584a1be2fb6023f0aef6f7e823d2cf636a5`。
- 环境：macOS 26.4 arm64，CPU，8 线程，Python 3.12.16，PyTorch 2.15.0，scikit-learn 1.10.0，tabm 0.0.3。
- 配置：`configs/california.toml`。正式训练种子 1、2、3，主方法预设 k=16。三模型冒烟后完成基线 6 组、主方法 3 组、消融 6 组；汇总共 15 组。
- 本机输出：`runs/house16h-20261215-204915/`。数据卡位于 `data-card.json`，逐次结果、配对差值及图表位于该目录的 `summary/`。

**表 E7-1　House-16H 固定划分上的三种子结果。** 测试 RMSE 列报告均值 ± 样本标准差，误差越低越好。

| 模型 | k | 验证 RMSE 均值 | 测试 RMSE | 平均训练耗时（秒） |
|---|---:|---:|---:|---:|
| MLP | — | 32,182.14 | 32,264.01 ± 683.33 | 1.10 |
| HistGBR | — | 30,686.79 | 31,255.30 ± 0.00 | 0.46 |
| TabM | 4 | 31,886.51 | 32,264.54 ± 403.22 | 5.00 |
| TabM | 8 | 31,881.50 | 32,227.24 ± 244.14 | 6.84 |
| TabM | 16 | 31,647.93 | 32,212.38 ± 428.93 | 17.32 |

**主方法比较。** TabM（k=16）的平均测试 RMSE 比 MLP 低 51.63。按种子 1、2、3，配对差值（TabM 减 MLP）分别为 −56.98、+215.26、−313.16，三个种子中有两个改善。HistGBR 在全部模型中测试 RMSE 最低，TabM（k=16）平均高出 957.08。

**集成规模。** 在三个 TabM 配置中，按平均验证 RMSE 选择会得到 k=16。测试 RMSE 均值也随 k=4、8、16 依次下降，但从 8 到 16 仅下降 14.86，平均耗时从 6.84 秒增至 17.32 秒。仅有三个训练种子，微小均值差异不足以证明稳定优势。

**跨数据集对照。** 两个数据集上，按平均测试 RMSE 排序，HistGBR 均排第一，预设 TabM（k=16）均略优于 MLP。California 的三个种子均有改善，House-16H 的种子 2 出现反向结果。California 的 TabM 平均验证误差在 k=4 最低、平均测试误差在 k=8 最低；House-16H 的两项均值均在 k=16 最低。两套数据使用各自的目标单位，比较限于排序、改善方向和规模趋势。

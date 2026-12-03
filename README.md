# TabM 参数高效集成课程实验

###### 完成目标

  在论文使用过的 California Housing 数据集上（附录4），固定训练、验证和测试划分，以及固定的模型配置下，比较 TabM、普通 MLP 和 GBDT的回归表现。以 RMSE 为主指标，用三个固定随机种子报告均值和标准差，再比较 TabM 在 `k=4、8、16` 时的误差、参数量和训练时间。回答两个问题：TabM 相比两个基线表现如何？增加集成成员时，误差、训练耗时与可训练参数量如何变化？带来了多少收益与开销？

  代码调用官方 TabM 实现。课程实验采用sklearn数据入口、自行固定的数据划分和较小的模型配置，报告中要说明这些设置与原论文的差异。论文使用更广泛的数据和超参数搜索。GBDT 使用 sklearn HistGradientBoostingRegressor，作为课程对照。论文图 2 用于对照模型表现，图 7 用于对照集成规模的影响。上游实现：[TabM 官方仓库](https://github.com/yandex-research/tabm)。

## 第一步 · 安装与检查

用 VS Code 打开解压后的 `tabm-course`，在该文件夹打开终端。macOS 推荐 Python 3.12，命令可用 `python3`，先检查版本。

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
tabm-course check
```

后续每次操作：

1.选择解释器

  永远固定选这一个：`Cmd+Shift+P` -> `Python: Select Interpreter` -> 选择带有 `.venv (3.12.x)` 和 `Workspace` 标签的那一项。

2.激活环境

```python
source .venv/bin/activate
(成功标志：终端最前面出现了 (.venv) 字样)
```

3.确认解释器没跑偏

```python
which python
(成功标志：输出路径里带有 tabm-course/.venv/bin/python)
```

4.运行项目

```python
tabm-course check
# 或者 python 你的代码.py
```

5.退出

```python
deactivate
```

## 后续阶段

  按顺序执行并检查每一行的验收证据。使用同一个正式输出目录、配置文件和设备。默认使用 CPU。在运行正式实验前确认教师审批，定稿配置后提交 Git 版本并保留 `python -m pip freeze --exclude-editable > runs/dependencies.txt`。

| 阶段       | 操作                                                                    | 验收证据                                                                                                       |
| -------- | --------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| 2 环境冒烟   | `ruff check .`、`ruff format --check .`、`pytest`、`tabm-course offline` | 4 个测试通过，TabM 在内置 Diabetes 数据跑 2 轮短训练，生成 `runs/offline`。这批数据仅用于诊断                                           |
| 3 正式数据核验 | `tabm-course data`                                                    | `runs/data-card.json` 有 20,640 行、8 个特征，训练/验证/测试分别 13,209 / 3,303 / 4,128 行。核对数据与划分 SHA-256.数据规模、划分和输出文件齐全。 |
| 4 正式链路冒烟 | `tabm-course smoke`                                                   | California 上 MLP、GBDT、TabM 各有 1 条结果和预测文件。检查无 NaN、验证损失有限、索引未混用                                              |
| 5 两个基线   | `tabm-course baseline`                                                | 各 3 个种子，共 6 条记录。用验证集 RMSE 和训练日志检查异常                                                                        |
| 6 主方法    | `tabm-course main`                                                    | TabM k=16、3 个种子。核对数据、划分、预处理、验证集选轮和成员汇总                                                                     |
| 7 参数敏感性  | `tabm-course ablation`                                                | k=4、8 各 3 个种子，复用主实验的 k=16。核对同一设置下的参数量与训练时长                                                                 |
| 8 汇总     | `tabm-course summary`                                                 | 共 15 次正式运行，输出 `runs/summary/mean_sd.csv`、`per_run.csv`、`k_sensitivity.png`                                 |
| 9 报告和提交  | 按课程报告模板填写论文分析、实验协议、真实结果、原文差异、局限性、贡献和 AI 使用声明。做一次干净环境复跑                | 提交报告、源代码、配置、日志、原始结果、图表和简明复跑说明，GitHub CI 通过                                                                 |

  不同运行阶段写入独立目录，避免覆盖。若某阶段失败，保留失败目录，重试前先将该目录移出原路径。离线与正式冒烟目录不会进入最终汇总。三个种子的划分一致，均值和样本标准差反映同一划分下的训练波动。GBDT 固定超参数且通常给出相同结果，照实报告。

## 第二步 单元测试和离线冒烟

保持当前终端和 `.venv`，逐条运行。每条通过后再执行下一条。

```
ruff check .
ruff format --check .
python -m pytest -q
tabm-course offline
```

![image-20261203155234193](/Users/sjw/Library/Application Support/typora-user-images/image-20261203155234193.png)

![image-20261203155024387](/Users/sjw/Library/Application Support/typora-user-images/image-20261203155024387.png)



## 核对口径

- `data.py` 固定约 64/16/20 的训练、验证、测试划分。数据预处理只用训练集拟合。MLP 与 TabM 同宽、同深度，使用相同优化器、学习率、最大轮次和验证集早停。GBDT 直接使用原始数值和固定迭代数。
- `models.py` 训练 TabM 时对每个成员独立计算回归误差再平均。评估时先对成员预测取均值。神经网络恢复验证集 RMSE 最低轮次的权重，测试指标在原目标尺度上报告。California 的单位为 10 万美元。
- `metrics.py` 实现 RMSE、MAE 和 R²。RMSE 是论文对照主指标。训练耗时含预处理、拟合与神经网络逐轮验证，排除下载和最终预测。不同模型的耗时比较需要报告此口径。树模型的可训练参数量留空。
- `configs/default.toml` 规定 3 个随机种子和 3 个 k 设置。先锁定配置和读数规则，再汇总测试结果。可用按种子配对差值说明一致性；三个种子不足以据此声称统计显著。若 TabM 没有领先，照实报告。
- `runs/<阶段>/manifest.json` 记录环境、数据指纹、实验配置和 Git 提交（如果在 Git 仓库内）。单次运行保存预测、指标、训练轨迹。各自完成并审查负责模块，提交时如实记录 AI 生成的代码范围、人工核验和真实实验过程。

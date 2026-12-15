# TabM 论文复现：参数高效集成在 California Housing 上的验证

本项目复现 ICLR 2025 论文 **TabM: Advancing Tabular Deep Learning with
Parameter-Efficient Ensembling** 的核心主张：一个 TabM 用共享主干和轻量适配器并行训练k 个隐式 MLP，其集成预测应优于普通 MLP，并能与 GBDT 竞争。课程实验在 California Housing 的固定划分上比较 TabM、MLP与 HistGradientBoosting，并分析集成规模 k 对误差、参数量和训练耗时的影响。论文 PDF 见 `docs/references/TabM_Advancing_tabular_d.pdf`；官方实现为<https://github.com/yandex-research/tabm>（Apache-2.0），本项目通过 PyPI tabm==0.0.3 调用，不复制上游源码。

## 1. 复现目标

- **C1**：TabM（k=16）的测试 RMSE 是否低于普通 MLP；
- **C2**：TabM 是否不差于 HistGradientBoosting；
- **C3**：k=4、8、16 时，误差是否随集成规模下降、是否收益递减；
- **C4**：k 增大时，可训练参数量和训练耗时如何变化。

完整的事实卡、主张-证据映射和判定标准见
[docs/experiment_protocol.md](docs/experiment_protocol.md)；复现卡见
[docs/REPRODUCTION.md](docs/REPRODUCTION.md)。

## 2. 方法概述

```text
California Housing (20,640 x 8)
        │
        ├── 固定随机划分 64/16/20 (13,209 / 3,303 / 4,128)
        │
        ├── 训练集拟合分位数正态化 ──> MLP (8-128-128-1)
        │                         └─> TabM (k 个隐式 MLP，官方 tabm 包)
        │
        └── 原始特征 ──────────────> HistGradientBoosting (250 次迭代)

验证集 RMSE 早停 ──> 测试集预测 ──> RMSE / MAE / R² / 参数量 / 训练耗时
```

- MLP 与 TabM 使用相同宽度、深度、dropout、优化器、学习率、批量、最大轮次和早停耐心。
- TabM 的训练损失是 k 个子模型 MSE 的平均；评估时先对 k 个子模型取均值。
- 预处理只在训练集拟合，测试集只在最终评估使用一次。
- 目标在神经网络训练时标准化，指标反变换回 10 万美元单位；GBDT 直接使用原始目标。

模块职责和数据流见 [docs/architecture.md](docs/architecture.md)。

## 3. 项目结构

```text
tabm-course(1)/
├── src/tabm_course/          # CLI、数据处理、模型、指标和汇总
├── configs/california.toml   # 正式训练配置
├── tests/                    # 单元测试
├── data/                     # 数据说明及本地下载缓存
├── docs/                     # 架构、协议、实验日志、复现卡和贡献声明
│   └── references/           # 原论文 PDF
├── results/
│   ├── california/           # 数据卡、环境、baseline、main、ablation
│   │   └── summary/          # 汇总表和报告用图
│   └── diagnostics/          # 已归档的 offline 和 smoke 冒烟记录
├── runs/                     # 本地运行时生成
├── .github/                  # CI 和 PR 模板
└── README.md                 # 项目入口；安装配置和许可证也位于根目录
```

## 4. 环境要求

| 项目                 | 本次运行值                                     |
| ------------------ | ----------------------------------------- |
| 操作系统               | Windows 11 (10.0.26300)                   |
| Python             | 3.14.3（项目支持 3.11–3.14；CI 使用 3.12）         |
| PyTorch            | 2.13.0+cpu                                |
| scikit-learn       | 1.7.2                                     |
| tabm               | 0.0.3                                     |
| numpy / matplotlib | 2.3.5 / 3.10.7                            |
| CPU                | Intel Core Ultra 9 275HX，24 逻辑核，训练固定 8 线程 |
| 设备                 | CPU；CUDA/MPS 不可用                          |

完整快照见 `results/california/environment.txt`。

## 5. 安装

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

Linux/macOS：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

也可以只安装运行时依赖：

```powershell
python -m pip install -r requirements.txt
```

## 6. 数据准备

`tabm-course data --output runs/reproduction` 会自动下载并生成数据卡。正式数据为
20,640 行、8 个数值特征：

- 训练集 13,209，验证集 3,303，测试集 4,128（固定种子 42 的 64/16/20 划分）。
- 评估协议与论文 D.2/D.3 一致：固定 train/val/test 划分 + 多个随机种子，**不是 10 折
  交叉验证**；改用 10 折会改变论文协议，需作为单独扩展并写入差异表。
- 数据指纹：`data_sha256=20fc41...ac41`，划分指纹：`split_sha256=96f319...2191`。
- scikit-learn 的 figshare 图床在部分网络返回 403 时，代码自动切换到 StatLib 原始
  `houses.zip`，按 scikit-learn 规则重建同一份数据；详见 `data/README.md`。
- 缓存位于 `data/cache/`，不提交到仓库；首次运行需要联网。

## 7. 快速开始

```powershell
tabm-course check          # 环境与依赖版本
ruff check .               # 静态检查
ruff format --check .      # 格式检查
pytest -q                  # 8 个测试

tabm-course offline        # Diabetes 2 轮冒烟，输出到 runs/
tabm-course data --output runs/reproduction
tabm-course smoke          # California 短训练，输出到 runs/
tabm-course baseline --output runs/reproduction
tabm-course main --output runs/reproduction
tabm-course ablation --output runs/reproduction
tabm-course summary --output runs/reproduction
```

所有阶段默认写入 `runs/`（`data` 阶段写 `runs/data-card.json`，其余写入
`runs/<stage>/`）；上例将新复跑写入 `runs/reproduction/`；已归档结果在 `results/california/`。重复运行前需归档或删除同名
阶段目录；失败目录应保留用于诊断。

单次运行实测约 0.3–78 秒；完整 15 次正式运行在本机约 8–10 分钟（CPU，8 线程），其中
k=16 的单次训练约 53–77 秒。

## 8. 主要结果

测试集 n=4,128，3 个种子的均值 ± 样本标准差，RMSE/MAE 单位为 10 万美元：

| 模型      | k   | 测试 RMSE             | 测试 MAE     | 测试 R²      | 参数量    | 训练耗时/秒        |
| ------- | ---:| -------------------:| ----------:| ----------:| ------:| -------------:|
| MLP     | 1   | 0.5035 ± 0.0011     | 0.3410     | 0.8117     | 17,793 | 9.97 ± 7.13   |
| HistGBR | —   | **0.4539 ± 0.0000** | **0.2988** | **0.8469** | —      | 1.24 ± 1.55   |
| TabM    | 4   | 0.4970 ± 0.0012     | 0.3372     | 0.8165     | 20,516 | 23.37 ± 13.49 |
| TabM    | 8   | 0.4954 ± 0.0011     | 0.3372     | 0.8177     | 23,624 | 27.69 ± 2.24  |
| TabM    | 16  | 0.4992 ± 0.0007     | 0.3359     | 0.8149     | 29,840 | 62.71 ± 12.87 |

按种子配对差值（TabM − 基线，负值表示 TabM 更好）：

| k   | 相对 MLP             | 相对 HistGBR         |
| ---:| ------------------:| ------------------:|
| 4   | −0.00645 ± 0.00112 | +0.04313 ± 0.00123 |
| 8   | −0.00812 ± 0.00133 | +0.04147 ± 0.00108 |
| 16  | −0.00433 ± 0.00142 | +0.04525 ± 0.00069 |

论文图 2 的相对提升用 R² 口径（46 数据集均值），本项目的 RMSE 百分比不能与之直接比较；
按同口径，k=16 的 R² 相对 MLP 为 +0.40%。完整配对统计见
`results/california/summary/paired_mean_sd.csv`。

![TabM 集成规模敏感性](results/california/summary/k_sensitivity.png)

## 9. 结果解读

- **C1 支持**：TabM k=16 比 MLP 低 0.0043 RMSE（约 0.86%），3 个种子的配对差值均为负。
  按论文的相对提升口径（回归用 R²）为 **+0.40%**；论文 46 数据集上 TabM♠ 的均值提升是
  2.07%（TabM 为 2.15%），本项目是 California 单数据集、k=16，不能直接比较幅度。
- **C2 不支持**：HistGBR 的 RMSE 为 0.4539，TabM 最好的 k=8 为 0.4954，TabM 的 RMSE
  高约 9.1%、R² 低约 3.5%。这说明“TabM 能竞争 GBDT”不是单数据集、小配置下的必然结论。
- **C3 部分支持**：k 从 4 到 8 降低 0.0017，从 8 到 16 反而升高 0.0038，最优在 k=8。
  这与论文“k 过大会有害、模型越大越能容纳更多子模型”的讨论一致；本项目的 128 宽、
  2 block 小模型可能无法有效容纳 16 个子模型，且 60 轮上限限制了 k=16 的收敛。论文
  图 7 对每个 k 单独调学习率，本项目固定 lr=0.002，也可能不利于较大的 k。
- **C4 支持**：参数量随 k 单调增加（20,516→23,624→29,840）；训练耗时随 k 增加，
  k=16 明显更高。每个阶段第一次运行包含一次性的 PyTorch/BLAS 初始化，因此 k=4 的
  耗时标准差较大。

## 10. 与原文的主要差异

| 项目     | 原论文                                      | 本项目                                |
| ------ | ---------------------------------------- | ---------------------------------- |
| 数据集    | 46 个公开数据集                                | 1 个（California Housing）            |
| 划分     | 作者固定划分文件                                 | 自定义固定随机 64/16/20，种子 42             |
| 预处理    | 自定义改进分位数归一化                              | sklearn `QuantileTransformer` 正态输出 |
| 模型规模   | Optuna 调参，宽度 64–1024、层数 1–5              | 固定宽度 128、2 block                   |
| 学习率    | 每个模型/每个 k 单独调参；A.3 指出 TabM 最优学习率通常高于 MLP | MLP 与 TabM 共用 lr=0.002             |
| k      | 默认 32；图 7 扫描 1–128，并对每个 k 调参             | 4、8、16，主实验 16，固定学习率                |
| 种子     | 多数 15 个                                  | 3 个                                |
| 早停     | patience=16                              | patience=10，最多 60 轮                |
| 批次     | 主 TabM 用独立子模型批次；TabM♠ 共享批次               | 官方接口共享批次，严格对应 TabM♠                |
| 相对提升口径 | 回归把 RMSE 转为 R² 后计算相对提升                   | 同时报告 RMSE 绝对差/相对差和 R² 相对提升         |
| GBDT   | XGBoost/LightGBM/CatBoost                | HistGradientBoostingRegressor      |
| 硬件     | A100 GPU / 部分 CPU                        | CPU，8 线程                           |

完整差异与影响见 [docs/experiment_protocol.md](docs/experiment_protocol.md#5-与原文的主要差异)。

## 11. 测试与质量

```powershell
ruff format .
ruff check .
pytest -q
ruff format --check .
```

- 8 个测试覆盖：划分可复现/互斥/完整、指标原单位、形状错误、成员损失、TabM/MLP
  输出形状、分位数变换只在训练集拟合、随机种子可复现。
- CI 在 Python 3.12 上安装 CPU PyTorch，执行 `ruff check`、`ruff format --check`、
  `pytest` 和 `tabm-course offline`。

## 12. 已知限制与排查

- figshare 图床可能返回 403；代码已回退到 StatLib，首次运行需联网。
- 重复运行同一阶段会因目录已存在而报错，这是为了避免覆盖证据；先归档再重跑。
- 训练耗时含预处理和逐轮验证，不含数据下载与最终预测；不同阶段第一次运行含框架
  初始化开销。
- 仅 3 个种子，不据此声称统计显著；结果按全部种子报告，不筛选最好一次。
- 官方 `TabM` 默认共享子模型输入批次（论文 TabM♠ 的简化策略），与论文主结果的独立
  批次不完全相同。

## 13. 贡献、AI 声明与许可证

- 分工与生成式 AI 使用范围见 [docs/DECLARATION.md](docs/DECLARATION.md)。
- 分支、提交信息、PR 检查和代码约定见 [CONTRIBUTING.md](CONTRIBUTING.md)。
- 本项目代码采用 MIT 许可证，见 [LICENSE](LICENSE)；上游 TabM 为 Apache-2.0，
  数据来源见 [COPYRIGHT.md](COPYRIGHT.md) 和 `data/README.md`。
- 原论文引用：Gorishniy Y., Kotelnikov A., Babenko A. *TabM: Advancing Tabular Deep
  Learning with Parameter-Efficient Ensembling*. ICLR 2025.

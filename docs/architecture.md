# 代码结构与数据流

## 模块职责

| 路径 | 职责 |
| --- | --- |
| `src/tabm_course/data.py` | 下载/加载 California Housing 与 Diabetes，生成固定划分，记录数据卡和 SHA-256 |
| `src/tabm_course/preprocessing.py` | 只在训练集上拟合分位数正态化或标准化 |
| `src/tabm_course/models.py` | MLP、官方 TabM、HistGradientBoosting 的训练与预测 |
| `src/tabm_course/metrics.py` | 原目标尺度上的 RMSE、MAE、R² |
| `src/tabm_course/summary.py` | 校验 15 次运行，汇总均值/标准差、配对差值并绘图 |
| `src/tabm_course/cli.py` | 分阶段实验入口、日志、manifest 与结果落盘 |
| `configs/california.toml` | 唯一的正式实验配置 |
| `tests/` | 划分、预处理、指标、损失和模型形状的回归测试 |

## 数据流

```mermaid
flowchart LR
    A[California Housing<br/>20,640 x 8] --> B[固定随机划分<br/>13,209 / 3,303 / 4,128]
    B --> C[训练集拟合<br/>分位数正态化]
    C --> D1[MLP<br/>8-128-128-1]
    C --> D2[TabM<br/>k 个隐式子模型]
    B --> D3[HistGradientBoosting<br/>原始特征]
    D1 --> E[验证集早停<br/>整体预测 RMSE]
    D2 --> E
    D3 --> F[测试集预测]
    E --> F
    F --> G[RMSE / MAE / R²<br/>参数量 / 训练耗时]
    G --> H[3 种子汇总<br/>k 敏感性图]
```

## 关键语义

- **划分**：用 `split_seed=42` 对 20,640 个样本做无放回随机置换，前 64% 为训练集，
  接着 16% 为验证集，最后 20% 为测试集。三个种子共享同一划分。
- **防泄漏**：分位数变换只在训练集上拟合，再应用到验证集和测试集；测试集不参与早停、
  调参或预处理拟合。
- **TabM 预测**：官方 `TabM` 一次前向返回 `(batch, k, 1)`；训练损失是 k 个子模型 MSE
  的平均，评估时先对 k 个子模型取均值，再计算指标。
- **早停**：每个 epoch 用整体集成预测的验证 RMSE 判断，保留验证 RMSE 最低的权重。
  因此 k 的变化会改变早停信号，这正是论文强调的“ensemble-aware stopping”。
- **目标尺度**：神经网络训练时对目标做训练集标准化，预测后反变换回 10 万美元单位；
  GBDT 直接在原始目标上训练。所有指标均在原始单位上计算。
- **计时边界**：神经网络耗时包含预处理拟合、逐 epoch 训练和验证，不包含数据下载与
  最终测试预测；GBDT 耗时包含拟合，不包含预测。比较时保持同一口径。

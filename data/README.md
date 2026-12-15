# 数据说明

## California Housing（正式实验）

- 任务：回归，预测加州街区房价中位数。
- 规模：20,640 行、8 个数值特征。
- 目标单位：10 万美元（`target_unit: 100,000 USD`）。
- 特征顺序：`MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup,
  Latitude, Longitude`，与 scikit-learn `fetch_california_housing` 一致。
- 来源：
  - 原始数据：StatLib，<https://lib.stat.cmu.edu/datasets/>，归档
    `houses.zip`（`cadata.txt`）。
  - scikit-learn 接口：`sklearn.datasets.fetch_california_housing`。
- 划分：用种子 42 做无放回随机置换，64% / 16% / 20%，即
  13,209 / 3,303 / 4,128 行，与论文表 4 的规模一致。
- 评估协议：论文 D.2/D.3 使用固定 train/validation/test 划分并在多个随机种子上重训，
  **不是 10 折交叉验证**；本项目保持一致。
- 预处理：只在训练集上拟合 `QuantileTransformer(output_distribution="normal")`，
  验证集和测试集只做变换；GBDT 使用原始特征。
- 数据指纹（本次正式运行）：
  - `data_sha256 = 20fc41650627d6b2db3911b6e495d9c93e3a9e90b622dfaff03650313794ac41`
  - `split_sha256 = 96f3193a409dcdb41e79bd593b0f5c6ab277c83ee904e768d3a65289fd1c2191`

### 下载说明

`fetch_california_housing` 的 figshare 图床在部分网络环境返回 HTTP 403。代码会先尝试
scikit-learn 接口，失败后自动切换到 StatLib 的 `houses.zip`，并按 scikit-learn 的
特征构造规则重建同一份 20,640 x 8 数据。StatLib 归档的 SHA-256 固定为
`8b18f0a01cf9c99a65174d18fa582aa31971dfe55a26ad794f3299937c3708d7`。

缓存目录 `data/cache/` 不随仓库提交；首次运行需要联网，之后可离线复用缓存。

## Diabetes（仅离线冒烟）

- 442 行、10 个特征，用于验证安装、训练和落盘链路。
- 通过 `sklearn.datasets.load_diabetes(scaled=False)` 加载。
- 不进入正式汇总，不作为论文结论证据。

# 分工与生成式 AI 使用声明

## 生成式 AI 使用

本项目在代码整理、静态检查修复、绘图脚本和文档措辞阶段使用了 TRAE 中的代码助手。
使用范围包括：

- `src/tabm_course/` 的代码整理与类型标注；
- `tests/` 的测试用例补充；
- `docs/`、`README.md`、`docs/REPRODUCTION.md` 的结构和文字修改；
- 实验命令的组织与结果核对。

所有实验数字均来自本地实际运行，原始输出保存在 `results/california/`；没有让生成式 AI
编造结果、日志或参考文献。成员通过以下方式核验输出：

- `ruff check .`、`ruff format --check .`、`pytest -q`；
- `tabm-course offline` 与 `tabm-course smoke` 冒烟；
- 数据卡的行数、特征数、划分大小和 SHA-256；
- 三个阶段的 manifest、每次运行的 `metrics.csv`、`history.json` 和预测文件。

## 贡献说明

| 工作包 | 成员 | 可核查证据 |
| --- | --- | --- |
| 论文阅读与协议拆解 | 待填写 | `docs/experiment_protocol.md` |
| 环境、数据与代码 | 待填写 | `pyproject.toml`、`src/tabm_course/data.py`、`results/california/data-card.json` |
| 基线与主方法实验 | 待填写 | `results/california/baseline/`、`results/california/main/`、`results/california/ablation/` |
| 汇总与图表 | 待填写 | `results/california/summary/`、`results/california/summary/k_sensitivity.png` |
| 报告与复跑 | 待填写 | `README.md`、`docs/REPRODUCTION.md` |

成员姓名、学号和具体分工在提交前由项目成员补充；此表只记录事实，不平均分配。

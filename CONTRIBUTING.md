# 贡献与协作约定

## 分支

- `main`：可复现的稳定版本，只接受通过检查的合并。
- `feat/<topic>`：新增功能或实验。
- `fix/<topic>`：修复缺陷。
- `exp/<topic>`：会改变结果或配置的实验，必须同时提交配置与原始结果。
- `docs/<topic>`：文档、图表说明和复现卡。

## 提交信息

使用 Conventional Commits，提交信息用中文或英文均可，但同一分支保持一致：

```text
feat: 增加 k 敏感性实验
fix: 修复 GBDT 参数量空值汇总
exp: 将 TabM 主实验 k 改为 16
docs: 补充 StatLib 数据回退说明
test: 增加分位数变换无泄漏测试
```

一次提交只做一件事。不要提交 `data/cache/`、`runs/`、`.venv/`、`__pycache__/`、
模型权重或带绝对路径的临时文件。

## 合并前检查

```powershell
ruff format --check .
ruff check .
pytest -q
tabm-course offline --output runs
```

合并请求按 `.github/PULL_REQUEST_TEMPLATE.md` 填写：变更内容、验证命令和结果、对实验
结果的影响。改变正式结果的 PR 必须附上 `results/california/` 中对应的 `manifest.json`、
`metrics.csv` 和汇总 CSV。

## 代码约定

- 面向用户的函数写类型标注和 Google 风格 docstring；注释解释“为什么”，不写空泛注释。
- 数据加载、预处理、模型、指标、汇总分模块；不要在 CLI 里堆训练细节。
- 固定随机种子；预处理只在训练集拟合；测试集不参与早停或调参。
- 失败要显式报错，不静默跳过；重复运行同一阶段要保留旧目录，不覆盖证据。
- 不提交密钥、个人绝对路径或大数据文件；数据来源和许可写入 `data/README.md`。

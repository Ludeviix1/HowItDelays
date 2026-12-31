# HowItDelays

航空运行智能分析平台

**Multi-source Aviation Data Analytics and Intelligence Platform**

本项目整合美国航班运行、机场设施和历史天气资料，开展航班到达延误分析、分类预测、模型解释和机场网络分析。当前已完成 Step 0–7，覆盖数据清洗、时空融合、质量审计、模型训练和解释、机场网络分析与 Streamlit 演示系统。详细目标和进度见 [`docs/开发文档.md`](docs/开发文档.md)。

## 环境要求

- Python 3.11 或 3.12
- Git

## 安装

在仓库根目录执行：

```powershell
uv sync --extra dev
```

## 检查数据源

数据集目录默认位于仓库同级的 `../Dataset`。检查命令只确认 `BTS`、`OpenMeteo` 和 `OurAirports` 目录存在，不会改写或复制源数据：

```powershell
.\.venv\Scripts\howitdelays.exe check-data
```

也可以显式指定数据目录：

```powershell
.\.venv\Scripts\howitdelays.exe check-data --dataset-dir "D:\毕设\Dataset"
```

如果使用源码模块入口：

```powershell
.\.venv\Scripts\python.exe -m howitdelays.cli check-data
```

## 运行 Step 1 数据清洗

默认从仓库同级的 `../Dataset` 读取原始资料，生成月度 BTS Parquet、机场维表、天气 Parquet 和质量报告。原始文件保持只读：

```powershell
.\.venv\Scripts\howitdelays.exe ingest
```

详细结果写入 `outputs/metrics/step1_ingest_report.json`。

## 运行 Step 2 特征构建

在完成 Step 1 后执行以下命令。程序按批次处理航班，只使用严格早于预测时点的出发机场历史天气，并输出 UTC 时间、固定数据切分、标签及泄漏审计报告：

```powershell
.\.venv\Scripts\howitdelays.exe build-features
```

全量航班表写入 `data/processed/flights_model.parquet`，报告和特征字典分别写入 `outputs/metrics/step2_fusion_report.json` 与 `outputs/metrics/feature_dictionary.json`。历史天气为观测资料，不代表当时可获得的天气预报。

## 运行 Step 3 探索分析与质量审计

在 Step 2 建模表生成后运行。该命令使用 DuckDB 汇总 Parquet，不会把全量航班表载入 pandas：

```powershell
.\.venv\Scripts\python.exe -m howitdelays.cli audit-eda
```

审计报告、可读汇总、缺失统计和概览图分别写入 `outputs/metrics/step3_eda_audit.json`、`step3_eda_summary.csv`、`step3_missingness.csv` 和 `outputs/figures/step3_eda_overview.png`。天气分组只作描述性比较。连续数值分布用于核验和查看，不应用未说明依据的阈值自动贴异常标签。

## 运行 Step 4 模型训练与评估

比较逻辑回归、随机森林和 LightGBM 特征消融组。默认对训练集按固定随机种子抽取最多 100 万条记录，所有模型使用同一训练样本；验证集和测试集使用全量记录。模型和 F1 阈值仅依据验证集选择，测试集只用于最终模型评估：

```powershell
.\.venv\Scripts\python.exe -m howitdelays.cli train-models
```

可通过 `--train-sample-rows 0` 使用完整训练集。运行后会在 `outputs/metrics` 生成模型比较、消融、逐月指标、特征清单和 JSON 报告，在 `outputs/figures` 生成 ROC/PR 图，并在 `artifacts/models` 保存可重载模型。这些运行产物由 Git 忽略。

## 运行测试

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## 项目口径

项目统一配置位于 `src/howitdelays/config.py`，包括数据路径、Train/Validation/Test 日期范围、计划起飞前 3 小时的预测时点、`ArrDel15` 标签、`DJT` 到 `PBI` 的机场代码归一化、随机种子和事后字段黑名单。数据目录可以通过 `HOWITDELAYS_DATASET_DIR` 环境变量覆盖。

## 数据与 Git

原始资料保存在仓库外的 `../Dataset`，不提交到 Git。`data/processed`、`outputs`、`artifacts` 中的生成文件同样默认忽略。仓库只跟踪代码、配置、轻量文档、测试和必要的目录占位文件。

## 运行 Step 5 模型解释

Step 5 加载 Step 4 选出的模型，从测试集以固定种子抽取最多 20,000 条记录，生成全局 SHAP 排名、蜂群图、条形图和 3 个代表性局部解释。模型及图表产物由 Git 忽略，可按需重建。

```powershell
.\.venv\Scripts\python.exe -m howitdelays.cli explain-model
```

产物位于 `outputs/metrics/shap_global.csv`、`outputs/metrics/shap_cases.json` 和 `outputs/figures/shap_*.png`。JSON 记录模型摘要、特征顺序、抽样规则、分类阈值和局部贡献。SHAP 贡献以正类原始 log-odds 表示，预测概率单独记录。

## 启动 Step 7 分析演示系统

在已完成 Step 1–6 并生成对应结果产物的环境中，从仓库根目录启动本地界面：

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Streamlit 会在终端显示本地访问地址。界面包括航空运行总览、延误分析、模型评估、模型解释和机场网络五个页面。页面仅读取 `outputs/metrics`、`outputs/network` 和 `outputs/figures` 中的现成结果，不会在启动或切换页面时重新训练模型。若缺少某一步产物，页面会说明缺失路径和对应重建命令。


## Full rebuild from source data

After installing dependencies and placing `Dataset` beside the repository, run these commands from the repository root in order. Each step creates local inputs for later steps. Model training and SHAP plotting can take time depending on the machine.

```powershell
.\.venv\Scripts\python.exe -m howitdelays.cli check-data
.\.venv\Scripts\python.exe -m howitdelays.cli ingest
.\.venv\Scripts\python.exe -m howitdelays.cli build-features
.\.venv\Scripts\python.exe -m howitdelays.cli audit-eda
.\.venv\Scripts\python.exe -m howitdelays.cli train-models
.\.venv\Scripts\python.exe -m howitdelays.cli explain-model
.\.venv\Scripts\python.exe -m howitdelays.cli analyze-network
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

The current ERI and ESC weather files contain rows with inconsistent field counts. The recovery parser retains parseable rows and reports skipped malformed rows. Review `malformed_rows_skipped`, `recovery_parser_files`, and per-file status in `outputs/metrics/step1_ingest_report.json`. Source files remain read-only.

## Experiment scope and limitations

The project uses historical flight data and weather observations from January 2025 through October 2026. Historical observations are not equivalent to forecasts available when flights were scheduled. Test metrics describe offline performance on the configured time split and do not establish real-time capability or future generalization. Weather-group analysis is descriptive, and airport-removal results are structural sensitivity simulations based on historical routes. Avoid causal claims in the thesis and presentation.

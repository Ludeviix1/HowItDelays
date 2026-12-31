# HowItDelays

航空运行智能分析平台

**Multi-source Aviation Data Analytics and Intelligence Platform**

本项目整合美国航班运行、机场设施和历史天气资料，开展航班到达延误分析、分类预测、模型解释和机场网络分析。当前已完成 Step 0 工程骨架和 Step 1 三源数据读取与清洗。详细目标和进度见 [`docs/开发文档.md`](docs/开发文档.md)。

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

## 运行测试

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## 项目口径

项目统一配置位于 `src/howitdelays/config.py`，包括数据路径、Train/Validation/Test 日期范围、计划起飞前 3 小时的预测时点、`ArrDel15` 标签、`DJT` 到 `PBI` 的机场代码归一化、随机种子和事后字段黑名单。数据目录可以通过 `HOWITDELAYS_DATASET_DIR` 环境变量覆盖。

## 数据与 Git

原始资料保存在仓库外的 `../Dataset`，不提交到 Git。`data/processed`、`outputs`、`artifacts` 中的生成文件同样默认忽略。仓库只跟踪代码、配置、轻量文档、测试和必要的目录占位文件。

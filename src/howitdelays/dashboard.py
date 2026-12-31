from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from howitdelays.config import CONFIG

METRICS = CONFIG.project_root / "outputs" / "metrics"
NETWORK = CONFIG.project_root / "outputs" / "network"
FIGURES = CONFIG.project_root / "outputs" / "figures"


class ArtifactError(RuntimeError):
    """Raised when a required generated artifact is missing or malformed."""


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ArtifactError(f"缺少文件：{path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"无法读取 JSON 文件 {path}：{exc}") from exc
    if not isinstance(value, dict):
        raise ArtifactError(f"JSON 文件格式不符合预期：{path}")
    return value


def read_csv(path: Path, required_columns: set[str] | None = None) -> pd.DataFrame:
    if not path.is_file():
        raise ArtifactError(f"缺少文件：{path}")
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ArtifactError(f"无法读取 CSV 文件 {path}：{exc}") from exc
    missing = (required_columns or set()) - set(frame.columns)
    if missing:
        raise ArtifactError(f"文件 {path} 缺少必要字段：{', '.join(sorted(missing))}")
    return frame


def _show_error(exc: ArtifactError, rebuild: str | tuple[str, ...]) -> None:
    st.error(f"暂时无法显示该部分数据。{exc}")
    commands = (rebuild,) if isinstance(rebuild, str) else rebuild
    st.info("请在项目根目录运行对应命令重新生成相关产物。")
    for command in commands:
        st.code(command, language="powershell")


def _format_count(value: int | float) -> str:
    return f"{value:,.0f}"


def _overview() -> None:
    st.title("航空运行总览")
    st.caption("基于已完成的历史航班清洗、探索分析和模型结果。页面只读取现成产物。")
    try:
        report = read_json(METRICS / "step3_eda_audit.json")
        model = read_json(METRICS / "step4_model_report.json")
    except ArtifactError as exc:
        _show_error(exc, r"python -m howitdelays.cli audit-eda?python -m howitdelays.cli train-models")
        return

    date_range = report.get("date_range", {})
    columns = st.columns(4)
    columns[0].metric("航班样本", _format_count(report.get("rows", 0)))
    columns[1].metric("总体到达延误率", f"{report.get('overall_delay_rate_pct', 0):.2f}%")
    columns[2].metric("数据起始日期", date_range.get("start", "未知"))
    columns[3].metric("数据结束日期", date_range.get("end", "未知"))
    st.caption("延误标签为到达延误至少 15 分钟。下方模型指标来自独立测试集。")

    evaluation = model.get("test_evaluation", {})
    st.subheader("测试集模型摘要")
    st.write(f"当前选择：`{model.get('selected_configuration', '未知')}`")
    cols = st.columns(4)
    for col, label, key in zip(
        cols,
        ("F1", "Precision", "Recall", "PR-AUC"),
        ("f1", "precision", "recall", "pr_auc_average_precision"),
        strict=True,
    ):
        col.metric(label, f"{evaluation.get(key, 0):.3f}")
    st.info(
        "数据说明：当前分析数据覆盖报告所列日期范围。历史天气观测用于特征分析，"
        "不代表航班起飞前当时可获得的天气预报。"
    )


def _delay_analysis() -> None:
    st.title("延误分析")
    st.caption("按单一统计维度筛选已汇总的样本数和延误率。统计结果来自 Step 3。")
    try:
        summary = read_csv(
            METRICS / "step3_eda_summary.csv",
            {"group_type", "category", "sample_count", "delayed_count", "delay_rate_pct"},
        )
    except ArtifactError as exc:
        _show_error(exc, r"python -m howitdelays.cli audit-eda")
        return

    labels = {
        "month": "月份",
        "origin_airport": "出发机场",
        "destination_airport": "到达机场",
        "airline": "航空公司",
        "departure_hour_local": "计划出发时段（当地时间）",
    }
    available = [key for key in labels if key in set(summary["group_type"].astype(str))]
    if not available:
        st.warning("汇总文件中没有可用的月份、机场、航司或时段数据。")
        return

    dimension_label = st.selectbox("分析维度", [labels[key] for key in available])
    dimension = next(key for key in available if labels[key] == dimension_label)
    frame = summary.loc[summary["group_type"].astype(str) == dimension].copy()
    frame["category"] = frame["category"].astype(str)
    if dimension == "month":
        month_names = {str(i): f"{i} 月" for i in range(1, 13)}
        frame["显示类别"] = frame["category"].map(month_names).fillna(frame["category"])
        frame["_sort"] = pd.to_numeric(frame["category"], errors="coerce")
    elif dimension == "departure_hour_local":
        frame["显示类别"] = frame["category"].map(lambda value: f"{value}:00")
        frame["_sort"] = pd.to_numeric(frame["category"], errors="coerce")
    else:
        frame["显示类别"] = frame["category"]
        frame["_sort"] = frame["sample_count"]

    selected = st.multiselect(
        "选择类别（留空显示全部）",
        options=frame["category"].tolist(),
        format_func=lambda value: str(frame.loc[frame["category"] == value, "显示类别"].iloc[0]),
    )
    if selected:
        frame = frame.loc[frame["category"].isin(selected)]
    frame = frame.sort_values("_sort", ascending=dimension in {"month", "departure_hour_local"})
    if frame.empty:
        st.warning("当前筛选没有匹配的记录。")
        return
    st.bar_chart(frame.set_index("显示类别")["delay_rate_pct"], y_label="到达延误率（%）")
    display = frame[["显示类别", "sample_count", "delayed_count", "delay_rate_pct"]].rename(
        columns={
            "显示类别": dimension_label,
            "sample_count": "样本量",
            "delayed_count": "延误航班数",
            "delay_rate_pct": "延误率（%）",
        }
    )
    st.dataframe(display, hide_index=True, width="stretch")
    st.caption("机场和航司统计为各类别汇总值。当前页面不将不同维度的汇总误组合为交叉统计。")


def _model_evaluation() -> None:
    st.title("模型评估")
    try:
        report = read_json(METRICS / "step4_model_report.json")
        ablation = read_csv(METRICS / "step4_ablation.csv")
    except ArtifactError as exc:
        _show_error(exc, r"python -m howitdelays.cli train-models")
        return

    evaluation = report.get("test_evaluation", {})
    st.write(f"最终模型：`{report.get('selected_configuration', '未知')}`")
    cols = st.columns(5)
    metrics = [
        ("测试样本", _format_count(evaluation.get("rows", 0))),
        ("F1", f"{evaluation.get('f1', 0):.3f}"),
        ("Precision", f"{evaluation.get('precision', 0):.3f}"),
        ("Recall", f"{evaluation.get('recall', 0):.3f}"),
        ("ROC-AUC / PR-AUC", f"{evaluation.get('roc_auc', 0):.3f} / {evaluation.get('pr_auc_average_precision', 0):.3f}"),
    ]
    for column, (label, value) in zip(cols, metrics, strict=True):
        column.metric(label, value)

    matrix = evaluation.get("confusion_matrix", {})
    required = {"tn", "fp", "fn", "tp"}
    if required <= set(matrix):
        st.subheader("测试集混淆矩阵")
        st.dataframe(
            pd.DataFrame(
                [[matrix["tn"], matrix["fp"]], [matrix["fn"], matrix["tp"]]],
                index=["实际未延误", "实际延误"],
                columns=["预测未延误", "预测延误"],
            ),
            width="stretch",
        )
    else:
        st.warning("模型报告缺少完整混淆矩阵。")

    roc_pr = FIGURES / "step4_test_roc_pr.png"
    if roc_pr.is_file():
        st.subheader("ROC 与 PR 曲线")
        st.image(str(roc_pr), width="stretch")
    else:
        st.warning(f"找不到曲线图：{roc_pr}")

    st.subheader("特征组消融比较")
    requested = ["configuration", "feature_group", "feature_count", "f1", "precision", "recall", "roc_auc", "pr_auc_average_precision"]
    if set(requested) <= set(ablation.columns):
        st.dataframe(ablation[requested], hide_index=True, width="stretch")
        st.bar_chart(ablation.set_index("configuration")["pr_auc_average_precision"], y_label="PR-AUC")
    else:
        st.warning("消融结果缺少展示所需字段。")
    st.caption("阈值由验证集确定，测试集用于最终评价。指标反映分类表现，不表示因果关系。")


def _model_explanation() -> None:
    st.title("模型解释")
    st.caption("SHAP 值用于解释模型输出关联，不能解释为因果影响。")
    try:
        global_values = read_csv(METRICS / "shap_global.csv", {"feature", "mean_abs_shap"})
        cases = read_json(METRICS / "shap_cases.json").get("cases", [])
    except ArtifactError as exc:
        _show_error(exc, r"python -m howitdelays.cli explain-model")
        return
    if global_values.empty:
        st.warning("全局特征重要性文件为空。")
    else:
        top = global_values.nlargest(20, "mean_abs_shap").sort_values("mean_abs_shap")
        st.subheader("全局特征重要性（前 20）")
        st.bar_chart(top.set_index("feature")["mean_abs_shap"], x_label="平均绝对 SHAP 值")
    st.subheader("典型测试样本")
    if not cases:
        st.warning("SHAP 样本解释文件中没有案例。")
        return
    for case in cases:
        figure = FIGURES / str(case.get("figure", ""))
        title = str(case.get("case_type", case.get("figure", "样本解释")))
        with st.expander(title.replace("shap_local_", "").replace(".png", "").replace("_", " "), expanded=False):
            if figure.is_file():
                st.image(str(figure), width="stretch")
            else:
                st.warning(f"找不到该样本图：{figure}")
            st.write(
                {
                    "实际标签": case.get("actual_label"),
                    "预测概率": case.get("predicted_probability"),
                    "分类阈值": case.get("threshold"),
                    "SHAP 输出尺度": case.get("shap_output_scale"),
                }
            )
            contributions = case.get("top_contributions", [])
            if contributions:
                contribution_frame = pd.DataFrame(contributions)
                if "feature_value" in contribution_frame:
                    contribution_frame["feature_value"] = contribution_frame["feature_value"].map(str)
                st.dataframe(contribution_frame, hide_index=True, width="stretch")


def _airport_network() -> None:
    st.title("机场网络")
    try:
        report = read_json(METRICS / "step6_network_report.json")
        nodes = read_csv(NETWORK / "airport_node_metrics.csv", {"iata", "airport_name", "total_strength_flights"})
        edges = read_csv(NETWORK / "airport_edge_summary.csv", {"origin_iata", "dest_iata", "flight_count_weight"})
        curve = read_csv(NETWORK / "airport_resilience_curve.csv", {"strategy", "removed_fraction_pct", "largest_weak_component_fraction", "directed_global_efficiency"})
    except ArtifactError as exc:
        _show_error(exc, r"python -m howitdelays.cli analyze-network")
        return
    cols = st.columns(4)
    cols[0].metric("机场节点", _format_count(report.get("node_count", len(nodes))))
    cols[1].metric("有向航线", _format_count(report.get("directed_edge_count", len(edges))))
    cols[2].metric("网络基线效率", f"{report.get('baseline_directed_global_efficiency', 0):.4f}")
    cols[3].metric("最大弱连通分量", f"{report.get('baseline_largest_weak_component_ratio', 0):.1%}")

    st.subheader("机场节点排名")
    sort_by = st.selectbox("排名指标", ["total_strength_flights", "weighted_betweenness", "in_degree", "out_degree"], format_func=lambda x: {"total_strength_flights":"总航班强度", "weighted_betweenness":"加权介数中心性", "in_degree":"入度", "out_degree":"出度"}[x])
    top_nodes = nodes.nlargest(20, sort_by).sort_values(sort_by)
    st.bar_chart(top_nodes.set_index("iata")[sort_by], x_label="机场代码")
    st.dataframe(nodes.nlargest(30, sort_by), hide_index=True, width="stretch")

    st.subheader("主要有向航线")
    st.dataframe(edges.nlargest(50, "flight_count_weight"), hide_index=True, width="stretch")
    st.caption("完整航线关系可通过下表文件查看。方向按出发机场指向到达机场。")

    st.subheader("网络韧性曲线")
    strategies = curve["strategy"].dropna().astype(str).unique().tolist()
    strategy = st.selectbox("移除策略", strategies)
    current = curve.loc[curve["strategy"].astype(str) == strategy].sort_values("removed_fraction_pct")
    st.line_chart(current.set_index("removed_fraction_pct")[ ["largest_weak_component_fraction", "directed_global_efficiency"] ])
    if current.empty:
        st.warning("该移除策略没有韧性数据。")
    st.caption("节点按策略逐步移除，横轴为移除机场比例。随机策略曲线来自重复实验。")


def main() -> None:
    st.set_page_config(page_title="HowItDelays 航空运行智能分析平台", page_icon="✈️", layout="wide")
    st.sidebar.title("HowItDelays")
    st.sidebar.caption("航空运行智能分析平台")
    page = st.sidebar.radio(
        "功能页面",
        ["航空运行总览", "延误分析", "模型评估", "模型解释", "机场网络"],
    )
    st.sidebar.divider()
    st.sidebar.caption("所有页面仅读取 outputs 中已经生成的结果，不会在启动时训练模型。")
    {
        "航空运行总览": _overview,
        "延误分析": _delay_analysis,
        "模型评估": _model_evaluation,
        "模型解释": _model_explanation,
        "机场网络": _airport_network,
    }[page]()


if __name__ == "__main__":
    main()


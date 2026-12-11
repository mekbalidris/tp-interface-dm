"""Experiments history, inspection and cross-experiment comparison."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import visualization as viz
from . import common

CLASS_METRICS = ["Accuracy", "Precision", "Recall", "F1-score"]
CLU_METRICS = ["Silhouette", "Inertia / point", "Separation", "ARI", "Homogeneity", "Completeness", "V-Measure"]


def _label(exp: dict) -> str:
    return (
        f"{exp.get('id')} · {exp.get('task','').title()} · "
        f"{exp.get('dataset',{}).get('display','dataset')} · {exp.get('timestamp','')}"
    )


def _comparison_frame(experiments: list[dict]) -> pd.DataFrame:
    rows = []
    for exp in experiments:
        comp = exp.get("comparison")
        if not isinstance(comp, pd.DataFrame):
            continue
        for idx, row in comp.iterrows():
            record = {"Experiment": exp.get("id"), "Task": exp.get("task"), "Model": str(idx)}
            for col in CLASS_METRICS + CLU_METRICS + ["Clusters", "Noise", "Time (s)"]:
                if col in comp.columns:
                    record[col] = row[col]
            rows.append(record)
    return pd.DataFrame(rows)


def render() -> None:
    common.page_header(
        "Experiments & comparison",
        "Every run is reproducible.",
        "Inspect recorded experiments, compare runs on the same dataset and check whether the comparison "
        "is fair (same features, preprocessing and split).",
        ["History", "Configuration audit", "Fair comparison"],
    )
    experiments = st.session_state.get("experiments", [])
    if not experiments:
        common.empty_state(
            "No experiment recorded",
            "Run a classification or clustering experiment first. The history records parameters, metrics, "
            "preprocessing steps and the interpretation.",
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Run a classification", use_container_width=True):
                common.goto("Classification")
        with c2:
            if st.button("Run a clustering", use_container_width=True):
                common.goto("Clustering")
        return

    common.section("History", "Filter by task or dataset")
    history_key = len(experiments)
    c1, c2 = st.columns(2)
    with c1:
        task_filter = st.selectbox("Task", ["All", "classification", "clustering"], key=f"exp_task_filter_{history_key}")
    with c2:
        datasets = sorted({e.get("dataset", {}).get("display", "dataset") for e in experiments})
        dataset_filter = st.selectbox("Dataset", ["All"] + datasets, key=f"exp_dataset_filter_{history_key}")

    filtered = []
    for exp in experiments:
        if task_filter != "All" and exp.get("task") != task_filter:
            continue
        if dataset_filter != "All" and exp.get("dataset", {}).get("display") != dataset_filter:
            continue
        filtered.append(exp)

    table = pd.DataFrame(
        [
            {
                "ID": exp.get("id"),
                "Task": exp.get("task", "").title(),
                "Dataset": exp.get("dataset", {}).get("display", ""),
                "Models": ", ".join(r.get("short", r.get("name", "")) for r in exp.get("results", {}).values() if "error" not in r),
                "Summary": exp.get("summary", ""),
                "Timestamp": exp.get("timestamp", ""),
            }
            for exp in reversed(filtered)
        ]
    )
    st.dataframe(table, use_container_width=True, hide_index=True)
    if not filtered:
        st.caption("No experiment matches the filters.")
        return

    common.section("Inspect an experiment")
    selected_id = st.selectbox(
        "Experiment",
        [e.get("id") for e in filtered],
        format_func=lambda i: _label(next(e for e in filtered if e.get("id") == i)),
        key=f"exp_inspect_{history_key}_{task_filter}_{dataset_filter}",
    )
    exp = next(e for e in filtered if e.get("id") == selected_id)
    comp = exp.get("comparison")
    if isinstance(comp, pd.DataFrame):
        st.dataframe(comp, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Dataset and split**")
        ds = exp.get("dataset", {})
        st.markdown(
            f"- Dataset: **{ds.get('display', '-')}**\n"
            f"- Source: {ds.get('source', '-')}\n"
            f"- Rows × columns: {ds.get('rows', '-')} × {ds.get('cols', '-')}\n"
            f"- Target: `{exp.get('target', '-')}`\n"
            f"- Features: {len(exp.get('features', []))}\n"
            f"- Ground truth: {exp.get('ground_truth') or 'not used'}"
        )
        if exp.get("split"):
            st.markdown(f"- Split: test {exp['split'].get('test_size')}, seed {exp['split'].get('seed')}, stratified {exp['split'].get('stratify')}")
    with c2:
        st.markdown("**Preprocessing log**")
        for line in (exp.get("preprocessing") or {}).get("log", []):
            st.markdown(f"- {line}")
    st.markdown("**Recorded interpretation**")
    common.render_interpretation(exp.get("interpretation", "No interpretation stored."))
    common.render_artifact_exports(exp, "exp")

    common.section("Compare experiments", "Select two or more runs; fairness warnings are computed from their configurations")
    same_pool = [e for e in experiments if e.get("task") == exp.get("task") and e.get("dataset", {}).get("key") == exp.get("dataset", {}).get("key")]
    if len(same_pool) < 2:
        common.callout(
            "At least two experiments on the same dataset and task are needed for a cross-experiment comparison. "
            "You can also select several algorithms inside one experiment, which guarantees a shared split and preprocessing.",
            "cyan",
        )
    else:
        chosen_ids = st.multiselect(
            "Experiments to compare",
            [e.get("id") for e in same_pool],
            default=[e.get("id") for e in same_pool[-2:]],
            format_func=lambda i: _label(next(e for e in same_pool if e.get("id") == i)),
            key=f"exp_compare_ids_{history_key}_{selected_id}",
        )
        chosen = [next(e for e in same_pool if e.get("id") == i) for i in chosen_ids]
        if len(chosen) < 2:
            st.caption("Select at least two experiments.")
        else:
            configs = {repr(e.get("config")) for e in chosen}
            splits = {repr(e.get("split")) for e in chosen}
            features = {tuple(e.get("features", [])) for e in chosen}
            seed = {repr(e.get("seed")) for e in chosen}
            if len(configs) > 1 or len(splits) > 1 or len(features) > 1 or len(seed) > 1:
                common.callout(
                    "The selected experiments do not share exactly the same preprocessing, features, split or seed. "
                    "The table below is informative, but the comparison is <b>not strictly controlled</b>. "
                    "For a fair comparison, select several algorithms inside one experiment.",
                    "amber",
                )
            else:
                common.callout("The selected experiments share the same features, preprocessing, split and seed.", "emerald")
            frame = _comparison_frame(chosen)
            st.dataframe(frame, use_container_width=True, hide_index=True)
            task = chosen[0].get("task")
            metrics = CLASS_METRICS if task == "classification" else ["Silhouette", "Inertia / point", "Separation"]
            available = [m for m in metrics if m in frame.columns]
            if available:
                metric = st.selectbox(
                    "Metric for the chart",
                    available,
                    key=f"exp_metric_chart_{history_key}_{chosen[0].get('task')}",
                )
                labels = frame["Experiment"].astype(str) + " · " + frame["Model"].astype(str)
                plot_df = pd.DataFrame({metric: frame[metric].values}, index=labels)
                fig = viz.metrics_comparison_bar(plot_df, [metric], f"{metric} by experiment / model")
                st.plotly_chart(fig, use_container_width=True)
                st.download_button(
                    "Download comparison table (CSV)",
                    data=frame.to_csv(index=False).encode("utf-8"),
                    file_name="experiments_comparison.csv",
                    mime="text/csv",
                    key="exp_dl_compare",
                )
                valid = frame.dropna(subset=[metric])
                if not valid.empty:
                    if metric in ("Inertia / point", "Noise"):
                        best = valid.loc[valid[metric].idxmin()]
                        st.caption(f"Lowest {metric}: {best['Model']} (experiment {best['Experiment']}) with {best[metric]:.4f}.")
                    else:
                        best = valid.loc[valid[metric].idxmax()]
                        st.caption(f"Highest {metric}: {best['Model']} (experiment {best['Experiment']}) with {best[metric]:.4f}.")

    common.section("Manage history")
    c1, c2 = st.columns([1, 2])
    with c1:
        confirm = st.checkbox(
            "Confirm deletion of the inspected experiment", key=f"exp_confirm_delete_{selected_id}"
        )
        if st.button("Delete inspected experiment", use_container_width=True, disabled=not confirm):
            st.session_state.experiments = [e for e in experiments if e.get("id") != selected_id]
            st.rerun()
    with c2:
        st.caption("Deleting an experiment only removes it from this session's history. Export files already downloaded are not affected.")

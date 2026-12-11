"""Results and PDF report generation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core import export
from core import visualization as viz
from . import common

CLASS_METRICS = ["Accuracy", "Precision", "Recall", "F1-score"]


def _rebuild_figures(exp: dict) -> list[tuple[str, object]]:
    figs: list[tuple[str, object]] = []
    if exp.get("task") == "classification":
        labels = exp.get("labels", [])
        for key, res in exp.get("results", {}).items():
            if "error" in res:
                continue
            figs.append(
                (
                    f"Confusion matrix - {res.get('short', key)}",
                    viz.confusion_heatmap(np.asarray(res["metrics"]["confusion"]), labels, f"Confusion matrix · {res['name']}"),
                )
            )
        comp = exp.get("comparison")
        if isinstance(comp, pd.DataFrame) and not comp.empty:
            figs.append(("Metric comparison", viz.metrics_comparison_bar(comp, CLASS_METRICS, "Metric comparison")))
        cv_rows = [
            {"name": res.get("short", key), "cv": res["cv"]}
            for key, res in exp.get("results", {}).items()
            if "error" not in res and isinstance(res.get("cv"), dict) and "error" not in res["cv"]
        ]
        if cv_rows:
            figs.append(("Cross-validation", viz.cv_metrics_figure(cv_rows, CLASS_METRICS)))
        if isinstance(exp.get("knn_curve"), pd.DataFrame):
            figs.append(("K-NN metrics vs k", viz.knn_curve_figure(exp["knn_curve"])))
    elif exp.get("task") == "clustering":
        if exp.get("elbow"):
            figs.append(("Elbow method", viz.elbow_figure(exp["elbow"]["k"], exp["elbow"]["inertia"])))
        if isinstance(exp.get("k_selection"), pd.DataFrame) and not exp["k_selection"].empty:
            chosen_k = None
            for res in exp.get("results", {}).values():
                if res.get("key") == "kmeans" and "error" not in res:
                    chosen_k = res.get("params", {}).get("k")
                    break
            figs.append(("Silhouette vs k", viz.silhouette_vs_k_figure(exp["k_selection"], chosen_k)))
        plot_df = exp.get("plot_df")
        numeric = exp.get("numeric_features") or []
        for key, res in exp.get("results", {}).items():
            if "error" in res:
                continue
            labels = np.asarray(res["labels"])
            if isinstance(plot_df, pd.DataFrame) and len(numeric) >= 2:
                centers = None
                if res.get("centers_original"):
                    centers = pd.DataFrame.from_dict(res["centers_original"], orient="index")
                medoid_df = None
                if res.get("medoid_positions"):
                    try:
                        medoid_df = plot_df.iloc[list(res["medoid_positions"])].copy()
                    except Exception:
                        medoid_df = None
                figs.append(
                    (
                        f"{res['name']} scatter",
                        viz.scatter_clusters(
                            plot_df, numeric[0], numeric[1], labels,
                            f"{res['name']} · {numeric[0]} vs {numeric[1]}",
                            centers=centers, medoid_df=medoid_df,
                            axis_note="Axes: original values; clustering uses the full preprocessed space.",
                        ),
                    )
                )
            figs.append((f"{res['name']} cluster distribution", viz.cluster_size_bar(labels, f"{res['name']} · cluster distribution")))
            if res.get("evaluation", {}).get("silhouette_values") is not None:
                figs.append(
                    (
                        f"{res['name']} silhouette",
                        viz.silhouette_figure(
                            res["evaluation"]["silhouette_values"], labels,
                            res["evaluation"].get("silhouette"), f"Silhouette · {res['name']}",
                        ),
                    )
                )
            if res.get("_Z") is not None:
                figs.append(
                    (
                        f"{res['name']} dendrogram",
                        viz.dendrogram_figure(res["_Z"], int(res.get("params", {}).get("k", 3)), f"Dendrogram · {res['name']}"),
                    )
                )
            if res.get("k_distance"):
                figs.append(
                    (
                        f"{res['name']} k-distance",
                        viz.k_distance_figure(res["k_distance"]["x"], res["k_distance"]["y"], res.get("eps")),
                    )
                )
        comp = exp.get("comparison")
        if isinstance(comp, pd.DataFrame) and not comp.empty:
            figs.append(("Silhouette comparison", viz.metrics_comparison_bar(comp, ["Silhouette"], "Silhouette comparison")))
            figs.append(("Inertia per point", viz.inertia_method_comparison(comp)))
        if isinstance(exp.get("stability"), dict) and exp["stability"].get("inertia"):
            figs.append(("Stability inertia histogram", viz.stability_hist(exp["stability"]["inertia"], exp["stability"].get("k", 3))))
    return figs


def _label(exp: dict) -> str:
    return (
        f"{exp.get('id')} · {exp.get('task','').title()} · "
        f"{exp.get('dataset',{}).get('display','dataset')} · {exp.get('timestamp','')}"
    )


def render() -> None:
    common.page_header(
        "Results & reports",
        "From metrics to a deliverable.",
        "Review a recorded experiment and generate a structured PDF report containing the dataset "
        "description, preprocessing, parameters, metrics, charts, interpretation and recommendations.",
        ["PDF report", "CSV / JSON export", "Interactive charts"],
    )
    experiments = st.session_state.get("experiments", [])
    if not experiments:
        common.empty_state(
            "No experiment to report",
            "Run a classification or clustering experiment first. Then return here to generate a report.",
        )
        return

    selected_id = st.selectbox(
        "Experiment to report",
        [e.get("id") for e in experiments],
        format_func=lambda i: _label(next(e for e in experiments if e.get("id") == i)),
        key=f"report_experiment_{len(experiments)}",
    )
    exp = next(e for e in experiments if e.get("id") == selected_id)
    figs = _rebuild_figures(exp)
    dataset = exp.get("dataset", {})

    common.section("Report preview")
    st.markdown(
        f"""
        <div class="glass">
          <div class="hero-kicker">Data Mining Studio · report</div>
          <div style="font-family:'Space Grotesk';font-size:1.55rem;font-weight:700;margin:.15rem 0 .4rem">
            {exp.get('task','').title()} report · {dataset.get('display','dataset')}
          </div>
          <div class="muted small">Experiment {exp.get('id')} · {exp.get('timestamp','')} · target <code>{exp.get('target','-')}</code> · {len(exp.get('features', []))} feature(s)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(["Dataset & preprocessing", "Algorithms", "Metrics", "Interpretation"])
    with tab1:
        st.markdown(
            f"**Dataset:** {dataset.get('display','-')}  \n"
            f"**Source:** {dataset.get('source','-')}  \n"
            f"**Dimensions:** {dataset.get('rows','-')} rows × {dataset.get('cols','-')} columns  \n"
            f"**Target:** `{exp.get('target','-')}`  \n"
            f"**Features:** {', '.join(exp.get('features', [])) or '-'}  \n"
            f"**Ground truth (external evaluation only):** {exp.get('ground_truth') or 'not used'}"
        )
        st.caption(dataset.get("description", ""))
        st.markdown("**Preprocessing steps recorded**")
        for line in (exp.get("preprocessing") or {}).get("log", []):
            st.markdown(f"- {line}")
        st.markdown("**Configuration**")
        st.json(exp.get("config") or {})
    with tab2:
        rows = []
        for key, res in exp.get("results", {}).items():
            rows.append(
                {
                    "Algorithm": res.get("name", key),
                    "Parameters": res.get("params"),
                    "Status": res.get("error") or "trained",
                    "Time (s)": None if res.get("error") else round(float(res.get("time", 0)), 3),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("The full parameter dictionary is included in the generated PDF report.")
    with tab3:
        comp = exp.get("comparison")
        if isinstance(comp, pd.DataFrame):
            st.dataframe(comp, use_container_width=True)
        st.caption(
            "All values are the recorded values from the experiment. If an external metric is unavailable "
            "(for example ARI without ground truth), it is left empty rather than invented."
        )
    with tab4:
        common.render_interpretation(exp.get("interpretation", "No interpretation was stored for this experiment."))

    common.section("Generate and download")
    common.render_artifact_exports(exp, "report", figures=figs)
    st.caption(
        "The PDF is built with ReportLab and embeds static Matplotlib versions of the charts. "
        "The HTML charts download contains the interactive Plotly figures."
    )

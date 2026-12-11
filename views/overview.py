"""Overview / dashboard page."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import classification, clustering, data as data_utils
from . import common


def render() -> None:
    df, meta = common.active_dataset()
    common.page_header(
        "Data Mining Studio · Academic analytics platform",
        "Turn datasets into <span class='grad'>evidence</span>, not just charts.",
        "A complete experimentation workspace for the data-mining methods studied in TP1–TP7: "
        "cleaning, exploration, classification, clustering, evaluation and interpretation.",
        ["Classification", "Clustering", "5 + 5 algorithms", "Exportable reports"],
    )

    experiments = st.session_state.get("experiments", [])
    uploaded = len([k for k in st.session_state.get("datasets_cache", {}) if str(k).startswith("upload:")])
    common.kpi_cards(
        [
            {
                "label": "Professor datasets",
                "value": str(len(data_utils.BUILTIN_DATASETS)),
                "hint": f"{uploaded} uploaded dataset(s) in this session",
            },
            {
                "label": "Active dataset",
                "value": (f"{meta['rows']} × {meta['cols']}" if meta else "None"),
                "hint": (meta.get("display", "") if meta else "Open a dataset from the library"),
            },
            {
                "label": "Experiments",
                "value": str(len(experiments)),
                "hint": "Recorded with parameters, metrics and interpretation",
            },
            {
                "label": "Methods available",
                "value": f"{len(classification.CLASSIFIERS)} + {len(clustering.CLUSTERERS)}",
                "hint": "Supervised classifiers + clustering methods",
            },
        ]
    )

    common.section("Quick actions", "Start from any step of the analytical workflow")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("Open the dataset library", use_container_width=True):
            common.goto("Datasets")
    with c2:
        if st.button("Explore the active dataset", use_container_width=True, disabled=df is None):
            common.goto("Data exploration")
    with c3:
        if st.button("Run a classification", use_container_width=True, disabled=df is None):
            common.goto("Classification")
    with c4:
        if st.button("Run a clustering", use_container_width=True, disabled=df is None):
            common.goto("Clustering")

    if df is None:
        common.callout(
            "No dataset is active yet. Open the <b>Datasets</b> page and select one of the "
            "professor-provided datasets or upload your own CSV / Excel file.",
            "amber",
        )
    else:
        common.section("Active dataset", meta.get("display", ""))
        p = data_utils.profile_dataframe(df)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Rows", f"{p['n_rows']:,}")
        with c2:
            st.metric("Columns", f"{p['n_cols']:,}")
        with c3:
            st.metric("Missing values", f"{p['missing_total']:,}")
        with c4:
            st.metric("Duplicate rows", f"{p['duplicates']:,}")
        st.caption(meta.get("description", ""))
        st.dataframe(df.head(6), use_container_width=True)

    common.section("Recent experiments", "The latest runs recorded in this session")
    if not experiments:
        common.empty_state(
            "No experiment recorded yet",
            "Run a classification or clustering experiment to populate this section with metrics and interpretations.",
        )
    else:
        rows = []
        for exp in reversed(experiments[-8:]):
            rows.append(
                {
                    "ID": exp.get("id"),
                    "Task": exp.get("task", "").title(),
                    "Dataset": exp.get("dataset", {}).get("display", ""),
                    "Algorithms": len([r for r in exp.get("results", {}).values() if "error" not in r]),
                    "Summary": exp.get("summary", ""),
                    "Time": exp.get("timestamp", ""),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("Open experiments & comparison", use_container_width=True):
                common.goto("Experiments & comparison")
        with c2:
            if st.button("Open reports", use_container_width=True):
                common.goto("Reports")

    common.section("Academic coverage", "Every method below maps to the provided TP materials")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("<div class='tiny' style='letter-spacing:.14em;text-transform:uppercase;margin-bottom:.5rem'>Supervised · TP5–TP7</div>", unsafe_allow_html=True)
        for key, info in classification.CLASSIFIERS.items():
            common.algo_card(info["name"], info["family"], info["description"], [info["key_params"]])
            st.write("")
    with c2:
        st.markdown("<div class='tiny' style='letter-spacing:.14em;text-transform:uppercase;margin-bottom:.5rem'>Unsupervised · TP2–TP4</div>", unsafe_allow_html=True)
        for key, info in clustering.CLUSTERERS.items():
            common.algo_card(info["name"], info["family"], info["description"], [info["key_params"]])
            st.write("")

    common.section("Workflow", "A reproducible path from raw data to an interpreted result")
    steps = [
        ("01", "Dataset", "Open a professor dataset or upload CSV / Excel."),
        ("02", "Explore", "Inspect types, missing values, distributions and relationships."),
        ("03", "Preprocess", "Impute, encode, scale, detect outliers and select features."),
        ("04", "Experiment", "Fit one or several algorithms with explicit parameters."),
        ("05", "Interpret", "Read the metrics, charts and educational analysis."),
        ("06", "Export", "Download predictions, assignments, comparisons and a PDF report."),
    ]
    cols = st.columns(3)
    for i, (num, title, body) in enumerate(steps):
        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="glass" style="margin-bottom:.8rem">
                  <div class="tiny mono">{num}</div>
                  <div style="font-family:'Space Grotesk';font-weight:600;margin:.25rem 0 .3rem">{title}</div>
                  <div class="muted small">{body}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

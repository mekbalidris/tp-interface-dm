"""Interactive preprocessing workspace."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from core import classification, clustering, data as data_utils
from core import preprocessing as prep
from core import visualization as viz
from . import common


def _algorithm_options() -> dict[str, str]:
    options = {"— none —": None}
    for key, info in classification.CLASSIFIERS.items():
        options[f"Classification · {info['name']}"] = key
    for key, info in clustering.CLUSTERERS.items():
        options[f"Clustering · {info['name']}"] = key
    return options


def render() -> None:
    df, meta = common.active_dataset()
    common.page_header(
        "Preprocessing workspace",
        "Clean once, compare before and after.",
        "Detect missing values, duplicates and outliers, encode categorical features and scale numerical "
        "attributes. The original dataset is preserved; a preview is produced without modifying it.",
        ["Leakage-safe design", "Min-Max / Z-score", "Outlier detection", "Before / after"],
    )
    if df is None:
        common.empty_state("No active dataset", "Open a dataset from the Datasets page first.")
        if st.button("Go to datasets"):
            common.goto("Datasets")
        return

    profile = data_utils.profile_dataframe(df)
    default_target = meta.get("target") if meta.get("target") in df.columns else None
    c1, c2, c3 = st.columns([1, 2, 1])
    with c1:
        target = st.selectbox(
            "Target (optional)",
            ["— none —"] + list(df.columns),
            index=(list(df.columns).index(default_target) + 1) if default_target in df.columns else 0,
            key=f"prep_target_{st.session_state.active_key}",
            help="Used only to build a preview that keeps the target column; experiments encode the target themselves.",
        )
        target = None if target == "— none —" else target
    with c2:
        suggested, notes = data_utils.suggest_features(df, target)
        feature_key = f"prep_features_{st.session_state.active_key}_{target}"
        features = st.multiselect(
            "Features to preprocess",
            [c for c in df.columns if c != target],
            default=[c for c in suggested if c != target],
            key=feature_key,
        )
    with c3:
        algo_label = st.selectbox("Recommendations for", list(_algorithm_options().keys()), key="prep_algo")
        algo_key = _algorithm_options()[algo_label]

    if not features:
        common.callout("Select at least one feature to inspect the preprocessing effect.", "amber")
        return
    if notes:
        with st.expander("Automatic feature-selection notes"):
            for note in notes:
                st.markdown(f"- {note}")

    common.section("Configuration", "Shared with the classification and clustering pages")
    numeric_options, _ = data_utils.feature_types(df, [c for c in df.columns if c != target])
    config = common.render_preprocessing_controls("prep", numeric_options=numeric_options)

    common.section("Preprocessing recommendations", "Based on the actual selected features and the chosen method")
    recs = prep.recommendations(df, features, algo_key)
    for rec in recs:
        common.callout(f"<b>{html.escape(rec['title'])}.</b> {html.escape(rec['body'])}", rec["level"])

    with st.expander("Outlier report (IQR rule)"):
        report = prep.outlier_report(df, features)
        if report.empty:
            st.caption("No numerical feature is selected.")
        else:
            st.dataframe(report, use_container_width=True, hide_index=True)
            st.caption(
                "A value is flagged when it lies outside [Q1 − 1.5·IQR, Q3 + 1.5·IQR]. "
                "Flagging is a diagnostic, not an automatic instruction to remove data."
            )

    common.section("Preview the transformation", "Fitted on the selected data for preview only")
    signature = (st.session_state.active_key, target, tuple(features), repr(config))
    b1, b2 = st.columns([1, 3])
    with b1:
        preview_clicked = st.button("Build preview", use_container_width=True)
    with b2:
        st.caption(
            "For supervised experiments, the actual run refits imputation, encoding, scaling and "
            "outlier bounds on the training split only. This preview fits on all selected rows."
        )
    if preview_clicked:
        with st.spinner("Applying the preprocessing configuration..."):
            result = prep.preview_pipeline(df, features, config, target=target)
        st.session_state.preview_result = {"signature": signature, "result": result}

    stored = st.session_state.get("preview_result")
    if not stored or stored.get("signature") != signature:
        common.callout(
            "Change any option, then press <b>Build preview</b> to see the effect. The configuration "
            "is already shared with the experiment pages.",
            "cyan",
        )
        return

    result = stored["result"]
    if not result.get("ok"):
        st.error(result.get("error", "The preview could not be built."))
        return

    processed = result["processed"]
    transformed_cols = [c for c in processed.columns if c != target]
    common.kpi_cards(
        [
            {"label": "Rows kept", "value": f"{result['preview_rows']:,}", "hint": f"from {len(df):,} original rows"},
            {"label": "Features used", "value": str(len(result["features_used"])), "hint": f"{len(transformed_cols)} transformed column(s)"},
            {"label": "Missing before", "value": f"{result['missing_before']:,}", "hint": "selected features"},
            {"label": "Missing after", "value": f"{result['missing_after']:,}", "hint": "transformed features"},
        ]
    )
    if result.get("log"):
        with st.expander("Transformation log", expanded=True):
            common.preprocessing_log(result["log"])

    tab1, tab2, tab3 = st.tabs(["Before / after table", "Distribution comparison", "Missing values"])
    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            common.section("Original data")
            st.dataframe(df[result["features_used"]].head(40), use_container_width=True)
        with c2:
            common.section("Processed data")
            st.dataframe(processed.head(40), use_container_width=True)
        st.download_button(
            "Download processed preview (CSV)",
            data=processed.to_csv(index=True).encode("utf-8"),
            file_name="preprocessing_preview.csv",
            mime="text/csv",
            key="download_preview_csv",
        )
    with tab2:
        if not transformed_cols:
            st.caption("No transformed column is available.")
        else:
            c0, c1, c2 = st.columns(3)
            with c0:
                original_name = st.selectbox("Original feature", result["features_used"], key="prep_orig_col")
            with c1:
                col = st.selectbox("Processed column", transformed_cols, key="prep_plot_col")
            with c2:
                st.write("")
            cc1, cc2 = st.columns(2)
            with cc1:
                st.plotly_chart(
                    viz.distribution_figure(df[original_name], f"Original · {original_name}"),
                    use_container_width=True,
                )
            with cc2:
                st.plotly_chart(
                    viz.distribution_figure(processed[col], f"Processed · {col}"),
                    use_container_width=True,
                )
            numeric_processed = [c for c in transformed_cols if pd.api.types.is_numeric_dtype(processed[c])]
            if numeric_processed:
                st.plotly_chart(
                    viz.boxplot_figure(processed, numeric_processed, "Boxplots of processed numerical features"),
                    use_container_width=True,
                )
    with tab3:
        missing_table = pd.DataFrame(
            {
                "Feature": result["features_used"],
                "Missing before": [int(df[c].isna().sum()) for c in result["features_used"]],
            }
        )
        st.dataframe(missing_table, use_container_width=True, hide_index=True)
        st.caption(
            "After preprocessing, the transformed feature matrix should contain no missing value "
            "unless the missing-value strategy is 'none'."
        )

    st.divider()
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Use these settings for classification", use_container_width=True):
            common.goto("Classification")
    with c2:
        if st.button("Use these settings for clustering", use_container_width=True):
            common.goto("Clustering")
    with c3:
        if st.button("Explore the dataset", use_container_width=True):
            common.goto("Data exploration")

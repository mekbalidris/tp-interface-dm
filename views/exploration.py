"""Dataset exploration page."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import data as data_utils
from core import visualization as viz
from . import common


def render() -> None:
    df, meta = common.active_dataset()
    common.page_header(
        "Data exploration",
        "Understand the data before modelling it.",
        "Inspect the schema, descriptive statistics, missing values, feature distributions and "
        "relationships. These are the same exploratory steps performed in TP1 and TP2.",
        ["Profile", "Descriptive statistics", "Distributions", "Relationships"],
    )
    if df is None:
        common.empty_state("No active dataset", "Open a dataset from the Datasets page first.")
        if st.button("Go to datasets"):
            common.goto("Datasets")
        return

    profile = data_utils.profile_dataframe(df)
    common.kpi_cards(
        [
            {"label": "Rows", "value": f"{profile['n_rows']:,}", "hint": "Observations"},
            {"label": "Columns", "value": f"{profile['n_cols']:,}", "hint": "Attributes"},
            {
                "label": "Missing values",
                "value": f"{profile['missing_total']:,}",
                "hint": f"{profile['missing_columns']} column(s) affected",
            },
            {
                "label": "Duplicates",
                "value": f"{profile['duplicates']:,}",
                "hint": f"{profile['memory_kb']:.0f} KB in memory",
            },
        ]
    )

    possible_targets = profile["possible_targets"]
    default_target = meta.get("target") if meta.get("target") in df.columns else (possible_targets[0] if possible_targets else None)
    target = st.selectbox(
        "Target column (used for class-aware exploration)",
        options=["— none —"] + list(df.columns),
        index=(list(df.columns).index(default_target) + 1) if default_target in df.columns else 0,
        key=f"explore_target_{st.session_state.active_key}",
    )
    target = None if target == "— none —" else target

    tab_overview, tab_stats, tab_dist, tab_rel, tab_target = st.tabs(
        ["Overview", "Statistics", "Distributions", "Relationships", "Target analysis"]
    )

    with tab_overview:
        c1, c2 = st.columns([1.25, 1])
        with c1:
            common.section("First rows")
            st.dataframe(df.head(20), use_container_width=True)
        with c2:
            common.section("Schema")
            st.dataframe(profile["dtype_table"], use_container_width=True, hide_index=True, height=430)
        common.section("Missing values")
        if profile["missing_total"] == 0:
            common.callout("No missing value was detected in this dataset.", "emerald")
        else:
            st.plotly_chart(viz.missing_bar(profile["dtype_table"]), use_container_width=True)
            st.dataframe(
                profile["dtype_table"][profile["dtype_table"]["Missing"] > 0],
                use_container_width=True,
                hide_index=True,
            )
        common.section("Feature types")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("<div class='tiny'>NUMERICAL</div>", unsafe_allow_html=True)
            st.markdown("".join(f"<span class='pill pill-cyan'>{c}</span> " for c in profile["numeric_cols"]), unsafe_allow_html=True)
        with c2:
            st.markdown("<div class='tiny'>CATEGORICAL</div>", unsafe_allow_html=True)
            st.markdown("".join(f"<span class='pill pill-emerald'>{c}</span> " for c in profile["categorical_cols"]), unsafe_allow_html=True)
        st.caption("Possible target columns: " + (", ".join(possible_targets) if possible_targets else "none detected"))

    with tab_stats:
        common.section("Numerical descriptive statistics", "Same five-number summary and central-tendency measures as TP1/TP2")
        if profile["describe"] is not None:
            st.dataframe(profile["describe"], use_container_width=True, hide_index=True)
        else:
            common.callout("No numerical column is available.", "amber")
        common.section("Categorical summaries")
        if profile["cat_summary"]:
            for col, counts in profile["cat_summary"].items():
                with st.expander(f"{col} · {len(counts)} shown value(s)"):
                    st.dataframe(
                        pd.DataFrame({"Value": list(counts.keys()), "Count": list(counts.values())}),
                        use_container_width=True,
                        hide_index=True,
                    )
        else:
            common.callout("No categorical column is available.", "amber")

    with tab_dist:
        feature = st.selectbox("Feature", list(df.columns), key=f"explore_dist_feature_{st.session_state.active_key}")
        c1, c2 = st.columns([1.15, 1])
        with c1:
            st.plotly_chart(viz.distribution_figure(df[feature], f"Distribution of {feature}"), use_container_width=True)
        with c2:
            s = df[feature].dropna()
            if pd.api.types.is_numeric_dtype(s):
                desc = s.describe()
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Statistic": ["Count", "Mean", "Std", "Min", "Q1", "Median", "Q3", "Max"],
                            "Value": [
                                int(desc["count"]), round(desc["mean"], 4), round(desc["std"], 4),
                                round(desc["min"], 4), round(desc["25%"], 4), round(desc["50%"], 4),
                                round(desc["75%"], 4), round(desc["max"], 4),
                            ],
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                counts = s.value_counts().head(20)
                st.dataframe(
                    pd.DataFrame({"Value": counts.index.astype(str), "Count": counts.values}),
                    use_container_width=True,
                    hide_index=True,
                )
        if profile["numeric_cols"]:
            common.section("Boxplots", "IQR-based view of all numerical features")
            st.plotly_chart(viz.boxplot_figure(df, profile["numeric_cols"]), use_container_width=True)

    with tab_rel:
        numeric = profile["numeric_cols"]
        if len(numeric) >= 2:
            common.section("Correlation matrix", "Pearson correlation between numerical features")
            st.plotly_chart(viz.correlation_heatmap(df[numeric]), use_container_width=True)
            common.section("Scatter plot")
            c1, c2, c3 = st.columns(3)
            with c1:
                x = st.selectbox("X axis", numeric, index=0, key=f"explore_x_{st.session_state.active_key}")
            with c2:
                y = st.selectbox("Y axis", numeric, index=min(1, len(numeric) - 1), key=f"explore_y_{st.session_state.active_key}")
            with c3:
                color_options = ["— none —"] + list(df.columns)
                color = st.selectbox(
                    "Colour by", color_options,
                    index=(color_options.index(target) if target in color_options else 0),
                    key=f"explore_color_{st.session_state.active_key}",
                )
            color = None if color == "— none —" else color
            st.plotly_chart(viz.scatter_target(df, x, y, color, f"{x} vs {y}"), use_container_width=True)
            common.section("Scatter matrix")
            pair_cols = st.multiselect(
                "Features in the scatter matrix (max 5)",
                numeric,
                default=numeric[: min(4, len(numeric))],
                key=f"explore_pair_features_{st.session_state.active_key}",
                max_selections=5,
            )
            if len(pair_cols) >= 2:
                st.plotly_chart(
                    viz.pairplot_figure(df, pair_cols, target, "Scatter matrix"),
                    use_container_width=True,
                )
        else:
            common.callout("At least two numerical features are needed for relationships.", "amber")

    with tab_target:
        if target is None:
            common.callout("Select a target column above to see its distribution and class-aware plots.", "amber")
        else:
            counts = data_utils.target_distribution(df, target)
            c1, c2 = st.columns([1.1, 1])
            with c1:
                st.plotly_chart(viz.class_distribution_figure(counts, f"Distribution of {target}"), use_container_width=True)
            with c2:
                st.dataframe(counts, use_container_width=True, hide_index=True)
                if len(counts) > 1:
                    ratio = counts["Count"].max() / max(counts["Count"].min(), 1)
                    if ratio >= 2:
                        common.callout(
                            f"Class imbalance ratio ≈ {ratio:.2f}: the majority class is "
                            f"{counts.loc[counts['Count'].idxmax(), 'Class']} with "
                            f"{counts['Count'].max()} observations. Accuracy alone may be misleading; "
                            "use precision, recall and F1-score.",
                            "amber",
                        )
                    else:
                        common.callout("The classes are reasonably balanced.", "emerald")
            common.section("Numerical features by class")
            if profile["numeric_cols"]:
                feature = st.selectbox("Feature", profile["numeric_cols"], key=f"explore_target_feature_{st.session_state.active_key}")
                st.plotly_chart(
                    viz.box_by_target(df, feature, target, f"{feature} by {target}"),
                    use_container_width=True,
                )

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Continue to preprocessing", use_container_width=True):
            common.goto("Preprocessing")
    with c2:
        if st.button("Go to classification", use_container_width=True):
            common.goto("Classification")

"""Supervised classification experiment page."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from core import classification
from core import data as data_utils
from core import visualization as viz
from . import common

METRICS = ["Accuracy", "Precision", "Recall", "F1-score"]


def _plot(fig, title: str, key: str) -> None:
    st.plotly_chart(fig, use_container_width=True, key=key)
    st.download_button(
        "Download chart (HTML)",
        data=fig.to_html(full_html=True, include_plotlyjs="cdn").encode("utf-8"),
        file_name=f"{key}.html",
        mime="text/html",
        key=f"dl_{key}",
    )


def _labels_for(df: pd.DataFrame, target: str) -> list:
    raw = pd.unique(df[target].dropna()).tolist()
    try:
        return sorted(raw)
    except TypeError:
        return sorted(raw, key=str)


def _build_figures(exp: dict) -> list[tuple[str, object]]:
    figs: list[tuple[str, object]] = []
    labels = exp.get("labels", [])
    for key, res in exp.get("results", {}).items():
        if "error" in res:
            continue
        figs.append(
            (
                f"Confusion matrix - {res['short']}",
                viz.confusion_heatmap(np.asarray(res["metrics"]["confusion"]), labels, f"Confusion matrix · {res['name']}"),
            )
        )
    comp = exp.get("comparison")
    if isinstance(comp, pd.DataFrame) and not comp.empty:
        figs.append(("Classification metric comparison", viz.metrics_comparison_bar(comp, METRICS, "Metric comparison")))
    cv_rows = [
        {"name": res["short"], "cv": res["cv"]}
        for res in exp.get("results", {}).values()
        if "error" not in res and isinstance(res.get("cv"), dict) and "error" not in res["cv"]
    ]
    if cv_rows:
        figs.append(("Cross-validation", viz.cv_metrics_figure(cv_rows, METRICS)))
    if isinstance(exp.get("knn_curve"), pd.DataFrame):
        figs.append(("K-NN metrics vs k", viz.knn_curve_figure(exp["knn_curve"])))
    return figs


def render() -> None:
    df, meta = common.active_dataset()
    common.page_header(
        "Classification",
        "Run, compare and interpret supervised models.",
        "K-NN, Gaussian Naive Bayes, Multinomial Naive Bayes, a C4.5-style entropy tree and CART. "
        "Every score is computed from real predictions on a held-out test set.",
        ["TP5 · KNN", "TP6 · Naive Bayes", "TP7 · C4.5 / CART"],
    )
    if df is None:
        common.empty_state("No active dataset", "Open a dataset from the Datasets page first.")
        if st.button("Go to datasets"):
            common.goto("Datasets")
        return

    profile = data_utils.profile_dataframe(df)
    target_default = meta.get("target") if meta.get("target") in df.columns else (profile["possible_targets"][0] if profile["possible_targets"] else df.columns[-1])
    common.section("1 · Setup", "Target, features and train/test split")
    c1, c2, c3 = st.columns([1, 2, 1])
    with c1:
        target = st.selectbox(
            "Target column",
            list(df.columns),
            index=list(df.columns).index(target_default) if target_default in df.columns else 0,
            key=f"clf_target_{st.session_state.active_key}",
        )
        target_series = df[target].dropna()
        labels = _labels_for(df, target)
        st.caption(f"{len(labels)} classes · {len(target_series)} non-missing values")
    with c2:
        suggested, notes = data_utils.suggest_features(df, target)
        features = st.multiselect(
            "Features",
            [c for c in df.columns if c != target],
            default=[c for c in suggested if c != target],
            key=f"clf_features_{st.session_state.active_key}_{target}",
        )
        if notes:
            st.caption("Auto-excluded: " + " ".join(n.replace("`", "") for n in notes[:3]))
    with c3:
        test_size = st.slider("Test size", 0.10, 0.50, 0.25, 0.05, key="clf_test_size")
        seed = st.number_input("Random seed", 0, 99999, 42, key="clf_seed")
        stratify = st.checkbox("Stratified split", value=True, key="clf_stratify")

    if not features:
        common.callout("Select at least one feature.", "amber")
        return
    if target in features:
        common.callout("The target cannot also be a feature. Remove it from the feature list.", "rose")
        return
    if len(labels) < 2:
        common.callout("The target has fewer than two classes; classification is not possible.", "rose")
        return

    with st.expander("Preprocessing configuration", expanded=False):
        numeric_options, _ = data_utils.feature_types(df, [c for c in df.columns if c != target])
        config = common.render_preprocessing_controls("clf", numeric_options=numeric_options)

    cv_enabled = st.checkbox(
        "Enable stratified cross-validation (TP6)", value=False, key="clf_cv_enabled",
        help="Repeats the training/evaluation on folds of the training data to check stability.",
    )
    cv_folds = 10
    if cv_enabled:
        cv_folds = st.slider("Cross-validation folds", 3, 10, 10, key="clf_cv_folds")

    common.section("2 · Algorithms", "Recommendations are based on the dataset characteristics, not popularity")
    recs = classification.recommend_classifiers(df, features, target)
    with st.expander("Why these recommendations?", expanded=False):
        cols = st.columns(3)
        for i, rec in enumerate(recs):
            info = classification.CLASSIFIERS[rec["key"]]
            with cols[i % 3]:
                badge = "Recommended" if rec["recommended"] else "Check requirements"
                common.algo_card(info["name"], info["family"], rec["reason"], [badge])
                for warning in rec["warnings"]:
                    st.caption("⚠ " + warning)
                st.write("")

    option_keys = list(classification.CLASSIFIERS.keys())
    state_key = f"clf_algorithms_{st.session_state.active_key}_{target}"
    if state_key not in st.session_state:
        defaults = [r["key"] for r in recs if r["recommended"]][:3]
        st.session_state[state_key] = defaults or option_keys[:1]
    selected = st.multiselect(
        "Algorithms to run",
        options=option_keys,
        format_func=lambda k: classification.CLASSIFIERS[k]["name"],
        key=state_key,
    )

    params: dict[str, dict] = {}
    if selected:
        pcols = st.columns(min(3, len(selected)))
        for i, key in enumerate(selected):
            with pcols[i % len(pcols)]:
                info = classification.CLASSIFIERS[key]
                with st.expander(f"{info['short']} parameters", expanded=True):
                    clean_ok = True
                    if key == "knn":
                        params[key] = {
                            "n_neighbors": st.slider("k (neighbours)", 1, 15, 5, key=f"clf_knn_k_{st.session_state.active_key}")
                        }
                    elif key == "gaussian_nb":
                        st.caption("No mandatory parameter. GaussianNB estimates a mean and a variance per class and attribute.")
                        params[key] = {}
                    elif key == "multinomial_nb":
                        params[key] = {
                            "alpha": st.number_input("Laplace alpha", 0.0, 10.0, 1.0, 0.1, key="clf_mnb_alpha")
                        }
                        st.caption("Requires non-negative features. Scaling should stay at 'none'.")
                    else:
                        auto = st.checkbox("Automatic pruning (CV)", value=True, key=f"clf_{key}_auto")
                        max_depth = st.slider("Max depth (0 = unlimited)", 0, 20, 0, key=f"clf_{key}_depth")
                        mss = st.slider("Min samples split", 2, 20, 2, key=f"clf_{key}_mss")
                        msl = st.slider("Min samples leaf", 1, 20, 1, key=f"clf_{key}_msl")
                        ccp = 0.0
                        if not auto:
                            ccp = st.number_input("ccp_alpha", 0.0, 0.1, 0.0, 0.001, format="%.4f", key=f"clf_{key}_ccp")
                        params[key] = {
                            "auto_prune": auto,
                            "max_depth": max_depth,
                            "min_samples_split": mss,
                            "min_samples_leaf": msl,
                            "ccp_alpha": ccp,
                        }

    positive_class = None
    if len(labels) == 2:
        default_pos = classification.default_positive_class(labels)
        if default_pos is None:
            default_pos = labels[-1]
        positive_class = st.selectbox(
            "Positive class (for precision / recall / F1)",
            labels,
            index=labels.index(default_pos),
            key=f"clf_positive_{st.session_state.active_key}_{target}",
            format_func=lambda v: str(v),
        )
        st.caption(
            f"Binary metrics are calculated for `{positive_class}`. The confusion matrix still shows both classes."
        )

    st.divider()
    c1, c2, c3 = st.columns([1.2, 1, 2])
    with c1:
        run = st.button("Run classification", use_container_width=True, type="primary")
    with c2:
        if st.button("Clear last result", use_container_width=True):
            st.session_state.last_clf = None
            st.rerun()
    with c3:
        st.caption(
            f"{len(selected)} algorithm(s) · {len(features)} feature(s) · test {int(test_size * 100)}% · seed {seed}"
            + (f" · {cv_folds}-fold CV" if cv_enabled else "")
        )

    if run:
        if not selected:
            st.error("Select at least one algorithm.")
        elif config.get("missing_strategy") == "none" and int(df[features].isna().sum().sum()) > 0:
            st.error("Missing values are present but the strategy is 'keep'. Choose imputation or drop rows.")
        else:
            with st.spinner("Splitting, preprocessing and training the models..."):
                exp = classification.run_classification(
                    df, target, features, config,
                    algorithms=selected,
                    params=params,
                    test_size=test_size,
                    seed=int(seed),
                    stratify=stratify,
                    positive_class=positive_class,
                    cv_enabled=cv_enabled,
                    cv_folds=int(cv_folds),
                )
            if not exp.get("ok"):
                st.error(exp.get("error", "The experiment could not run."))
            else:
                saved = common.save_experiment(exp, meta)
                saved["_figures_for_export"] = _build_figures(saved)
                st.session_state.last_clf = saved
                st.success(f"Experiment recorded as {saved['id']}.")

    exp = st.session_state.get("last_clf")
    if not exp:
        return
    common.section("3 · Results", f"Experiment {exp.get('id')} · {exp.get('timestamp', '')}")

    valid = {k: v for k, v in exp["results"].items() if "error" not in v}
    best = max(valid.values(), key=lambda r: r["metrics"]["F1-score"]) if valid else None
    common.kpi_cards(
        [
            {"label": "Best F1 model", "value": best["short"] if best else "—", "hint": "On this test split"},
            {"label": "Best F1-score", "value": f"{best['metrics']['F1-score']:.3f}" if best else "—", "hint": "Primary balanced metric"},
            {"label": "Accuracy", "value": f"{best['metrics']['Accuracy']:.3f}" if best else "—", "hint": f"Majority baseline {exp.get('baseline', 0):.3f}"},
            {"label": "Test observations", "value": f"{sum(exp.get('test_distribution', {}).values()):,}", "hint": f"Training: {exp['preprocessing']['n_train']:,}"},
        ]
    )
    if exp.get("warnings"):
        for w in exp["warnings"]:
            common.callout(html.escape(w), "amber")

    tab_overview, tab_metrics, tab_compare, tab_cv, tab_knn, tab_details, tab_interp, tab_export = st.tabs(
        ["Overview", "Metrics & confusion", "Comparison", "Cross-validation", "KNN tuning", "Model details", "Interpretation", "Export"]
    )
    comp = exp["comparison"]

    with tab_overview:
        common.section("Comparison table")
        st.dataframe(comp.drop(columns=["Algorithm key"], errors="ignore"), use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            common.section("Split and preprocessing")
            st.markdown(
                f"- Train rows: **{exp['preprocessing']['n_train']:,}**\n"
                f"- Test rows: **{exp['preprocessing']['n_test']:,}**\n"
                f"- Test class distribution: {exp.get('test_distribution')}\n"
                f"- Positive class: `{exp.get('positive_class')}`"
                if exp.get("is_binary")
                else f"- Train rows: **{exp['preprocessing']['n_train']:,}**\n"
                f"- Test rows: **{exp['preprocessing']['n_test']:,}**\n"
                f"- Test class distribution: {exp.get('test_distribution')}\n"
                f"- Multiclass: macro-average metrics"
            )
            for line in exp["preprocessing"]["log"]:
                st.markdown(f"- {line}")
        with c2:
            common.section("Algorithm status")
            for key, res in exp["results"].items():
                if "error" in res:
                    st.markdown(f"- **{res['name']}**: {res['error']}")
                else:
                    st.markdown(
                        f"- **{res['name']}**: accuracy {res['metrics']['Accuracy']:.3f}, "
                        f"F1 {res['metrics']['F1-score']:.3f}, {res['time']:.2f}s"
                    )

    with tab_metrics:
        valid_keys = list(valid.keys())
        if not valid_keys:
            st.error("No valid result.")
        else:
            sel = st.selectbox(
                "Model", valid_keys,
                format_func=lambda k: valid[k]["name"],
                key="clf_metric_model",
            )
            res = valid[sel]
            m = res["metrics"]
            st.markdown(
                "<div class='metric-row'>"
                + "".join(
                    f"<div class='metric-badge'><div class='l'>{k}</div><div class='v'>{m[k]:.3f}</div></div>"
                    for k in METRICS
                )
                + "</div>",
                unsafe_allow_html=True,
            )
            if exp.get("is_binary"):
                st.caption(
                    f"Positive class: `{exp.get('positive_class')}` · "
                    f"TP={m.get('TP')} TN={m.get('TN')} FP={m.get('FP')} FN={m.get('FN')}"
                )
            _plot(
                viz.confusion_heatmap(np.asarray(m["confusion"]), exp["labels"], f"Confusion matrix · {res['name']}"),
                f"Confusion matrix · {res['name']}",
                f"clf_conf_{sel}",
            )
            per_class = pd.DataFrame(m["per_class"]).T
            st.dataframe(per_class.round(4), use_container_width=True)
            pred_df = pd.DataFrame(
                {
                    "Row": res["test_index"],
                    "Real": res["y_test"],
                    "Predicted": res["predictions"],
                    "Correct": [str(a) == str(b) for a, b in zip(res["y_test"], res["predictions"])],
                }
            )
            with st.expander("Test predictions"):
                st.dataframe(pred_df, use_container_width=True, hide_index=True)

    with tab_compare:
        if comp.empty:
            st.caption("No comparison is available.")
        else:
            _plot(viz.metrics_comparison_bar(comp, METRICS, "Classification metrics comparison"), "Metric comparison", "clf_compare")
            st.dataframe(comp.drop(columns=["Algorithm key"], errors="ignore"), use_container_width=True)
            st.caption(
                "A model can lead on accuracy while losing on F1-score. The table reports the actual test-set "
                "values for each metric; no single metric is universally decisive."
            )

    with tab_cv:
        cv_rows = [
            {"name": res["short"], "cv": res["cv"]}
            for res in valid.values()
            if isinstance(res.get("cv"), dict) and "error" not in res["cv"]
        ]
        if not exp.get("cv_enabled"):
            common.callout("Cross-validation was disabled for this experiment. Enable it before running to obtain fold-based estimates.", "cyan")
        elif not cv_rows:
            common.callout("Cross-validation did not produce usable folds for these models.", "amber")
        else:
            _plot(viz.cv_metrics_figure(cv_rows, METRICS), "Cross-validation mean ± std", "clf_cv")
            rows = []
            for res in cv_rows:
                row = {"Model": res["name"]}
                for metric in METRICS:
                    if metric in res["cv"] and res["cv"][metric].get("mean") is not None:
                        row[metric] = f"{res['cv'][metric]['mean']:.4f} ± {res['cv'][metric]['std']:.4f}"
                rows.append(row)
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption("Cross-validation is performed on the training data; the test set remains untouched.")

    with tab_knn:
        if isinstance(exp.get("knn_curve"), pd.DataFrame) and not exp["knn_curve"].empty:
            _plot(viz.knn_curve_figure(exp["knn_curve"]), "K-NN metrics vs k", "clf_knn_curve")
            st.dataframe(exp["knn_curve"].round(4), use_container_width=True)
            best_k = int(exp["knn_curve"]["Precision"].idxmax())
            st.caption(
                f"As in TP5, the precision curve is shown for k = 1…10. On this test set the highest "
                f"precision is reached at k = {best_k}; the table shows the actual precision, recall, "
                "F1-score and accuracy for every k."
            )
        else:
            common.callout(
                "K-NN was not selected in this experiment, so no k = 1…10 tuning curve was computed.",
                "cyan",
            )

    with tab_details:
        valid_keys = list(valid.keys())
        if not valid_keys:
            st.caption("No model details.")
        else:
            sel = st.selectbox(
                "Model", valid_keys,
                format_func=lambda k: valid[k]["name"],
                key="clf_detail_model",
            )
            res = valid[sel]
            st.markdown(f"**Parameters:** `{res['params']}`")
            for note in res.get("notes", []):
                st.caption(note)
            det = res.get("details", {})
            if res.get("tree_png"):
                st.image(res["tree_png"], use_container_width=True)
            if "feature_importance" in det:
                imp = pd.DataFrame(det["feature_importance"], columns=["Feature", "Importance"])
                st.dataframe(imp, use_container_width=True, hide_index=True)
                st.caption("Impurity-based feature importance from the fitted tree (not a causal effect).")
            if "priors" in det:
                st.markdown("**Learned class priors**")
                st.dataframe(pd.DataFrame({"Class": list(det["priors"].keys()), "Prior": list(det["priors"].values())}).round(4), use_container_width=True, hide_index=True)
            if "depth" in det:
                st.caption(f"Tree depth {det['depth']} · {det['leaves']} leaves · criterion {det['criterion']} · ccp_alpha {det['ccp_alpha']:.6g}")

    with tab_interp:
        common.render_interpretation(exp["interpretation"])
        st.caption(
            "This analysis is generated from the recorded metrics and confusion matrices. Statements that "
            "cannot be supported by the results are explicitly marked as unavailable."
        )

    with tab_export:
        common.render_artifact_exports(exp, "clf", figures=exp.get("_figures_for_export"))

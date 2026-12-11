"""Unsupervised clustering experiment page."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from core import clustering
from core import data as data_utils
from core import visualization as viz
from . import common


def _plot(fig, key: str) -> None:
    st.plotly_chart(fig, use_container_width=True, key=key)
    st.download_button(
        "Download chart (HTML)",
        data=fig.to_html(full_html=True, include_plotlyjs="cdn").encode("utf-8"),
        file_name=f"{key}.html",
        mime="text/html",
        key=f"dl_{key}",
    )


def _build_figures(exp: dict) -> list[tuple[str, object]]:
    figs: list[tuple[str, object]] = []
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
            medoid_df = res.get("_medoid_df")
            figs.append(
                (
                    f"{res['name']} scatter",
                    viz.scatter_clusters(
                        plot_df, numeric[0], numeric[1], labels,
                        f"{res['name']} · {numeric[0]} vs {numeric[1]}",
                        centers=centers, medoid_df=medoid_df,
                        axis_note="Axes: original feature values; clustering uses the full preprocessed space.",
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
            figs.append((f"{res['name']} dendrogram", viz.dendrogram_figure(res["_Z"], int(res.get("params", {}).get("k", 3)), f"Dendrogram · {res['name']}")))
        if res.get("k_distance"):
            figs.append((f"{res['name']} k-distance", viz.k_distance_figure(res["k_distance"]["x"], res["k_distance"]["y"], res.get("eps"))))
    comp = exp.get("comparison")
    if isinstance(comp, pd.DataFrame) and not comp.empty:
        figs.append(("Silhouette comparison", viz.metrics_comparison_bar(comp, ["Silhouette"], "Silhouette comparison")))
        figs.append(("Inertia per point", viz.inertia_method_comparison(comp)))
    stability = exp.get("stability")
    if isinstance(stability, dict) and stability.get("inertia"):
        figs.append(("Stability inertia histogram", viz.stability_hist(stability["inertia"], stability.get("k", 3))))
    return figs


def render() -> None:
    df, meta = common.active_dataset()
    common.page_header(
        "Clustering",
        "Explore structure without labels.",
        "K-Means, K-Medoids, AGNES, DIANA and DBSCAN, with genuine algorithms, internal and external "
        "metrics, dendrograms, elbow curves and density diagnostics.",
        ["TP2 / TP3", "5 clustering methods", "Noise-aware"] ,
    )
    if df is None:
        common.empty_state("No active dataset", "Open a dataset from the Datasets page first.")
        if st.button("Go to datasets"):
            common.goto("Datasets")
        return

    profile = data_utils.profile_dataframe(df)
    default_truth = "— none —"
    common.section("1 · Setup", "Features, optional ground truth and preprocessing")
    c1, c2, c3 = st.columns([1, 2, 1])
    with c1:
        truth = st.selectbox(
            "Ground truth (evaluation only)",
            ["— none —"] + list(df.columns),
            index=0,
            key=f"clu_truth_{st.session_state.active_key}",
            help="If selected, ARI / homogeneity / completeness / V-Measure are computed after clustering. The column is never used as a clustering feature.",
        )
        truth = None if truth == "— none —" else truth
    with c2:
        suggested, notes = data_utils.suggest_features(df, truth or meta.get("target"))
        features = st.multiselect(
            "Clustering features",
            [c for c in df.columns if c != truth],
            default=[c for c in suggested if c != truth],
            key=f"clu_features_{st.session_state.active_key}_{truth}",
        )
        if notes:
            st.caption("Auto-excluded: " + " ".join(n.replace("`", "") for n in notes[:3]))
    with c3:
        k = st.slider("k (clusters)", 2, 12, 3, key="clu_k")
        seed = st.number_input("Random seed", 0, 99999, 42, key="clu_seed")
        stability_enabled = st.checkbox("Stability analysis (repeated runs)", value=False, key="clu_stability")
        stability_runs = 30
        if stability_enabled:
            stability_runs = st.slider("Runs", 10, 50, 30, 5, key="clu_stability_runs")

    if not features:
        common.callout("Select at least one clustering feature.", "amber")
        return
    if len(features) < 1:
        return

    with st.expander("Preprocessing configuration", expanded=False):
        numeric_options, _ = data_utils.feature_types(df, [c for c in df.columns if c != truth])
        config = common.render_preprocessing_controls("clu", numeric_options=numeric_options)

    common.section("2 · Algorithms", "Choose one or several methods to compare on the same preprocessed data")
    recs = clustering.recommend_clusterers(df, features)
    with st.expander("Why these recommendations?", expanded=False):
        cols = st.columns(3)
        for i, rec in enumerate(recs):
            info = clustering.CLUSTERERS[rec["key"]]
            with cols[i % 3]:
                badge = "Recommended" if rec["recommended"] else "Check size/shape"
                common.algo_card(info["name"], info["family"], rec["reason"], [badge])
                st.write("")

    option_keys = list(clustering.CLUSTERERS.keys())
    state_key = f"clu_algorithms_{st.session_state.active_key}"
    if state_key not in st.session_state:
        defaults = [r["key"] for r in recs if r["recommended"]][:3]
        st.session_state[state_key] = defaults or option_keys[:1]
    selected = st.multiselect(
        "Algorithms to run",
        options=option_keys,
        format_func=lambda key: clustering.CLUSTERERS[key]["name"],
        key=state_key,
    )

    params: dict[str, dict] = {}
    if selected:
        pcols = st.columns(min(3, len(selected)))
        for i, key in enumerate(selected):
            with pcols[i % len(pcols)]:
                info = clustering.CLUSTERERS[key]
                with st.expander(f"{info['name']} parameters", expanded=True):
                    if key == "kmeans":
                        n_init = st.slider("n_init", 1, 20, 10, key=f"clu_kmeans_ninit_{st.session_state.active_key}")
                        params[key] = {"k": k, "n_init": n_init}
                        st.caption(f"Uses k = {k} and the current scaling configuration.")
                    elif key == "kmedoids":
                        n_init = st.slider("Random starts", 1, 10, 3, key="clu_kmedoids_ninit")
                        max_iter = st.slider("Max iterations", 10, 300, 100, 10, key="clu_kmedoids_iter")
                        params[key] = {"k": k, "n_init": n_init, "max_iter": max_iter}
                        st.caption("PAM-style: medoids are real observations.")
                    elif key == "agnes":
                        linkage = st.selectbox(
                            "Linkage", ["average", "complete", "single", "auto"],
                            index=0, key=f"clu_agnes_linkage_{st.session_state.active_key}",
                            help="Average = mean distance, complete = maximum distance, single = minimum distance. 'Auto' compares the three with inertia (TP3).",
                        )
                        params[key] = {"k": k, "linkage": linkage}
                    elif key == "diana":
                        params[key] = {"k": k}
                        st.caption("Divisive: repeatedly splits the cluster with the largest diameter.")
                    elif key == "dbscan":
                        auto = st.checkbox("Tune eps / MinPts toward k", value=True, key="clu_dbscan_auto")
                        eps = st.number_input("eps", 0.0, 1000.0, 0.5, 0.05, format="%.4f", key="clu_dbscan_eps", disabled=auto)
                        min_samples = st.number_input("min_samples", 1, 200, int(len(features) + 1), key="clu_dbscan_ms", disabled=auto)
                        params[key] = {
                            "k": k,
                            "auto_tune": auto,
                            "eps": float(eps),
                            "min_samples": int(min_samples),
                        }
                        st.caption("Automatic tuning follows the k-distance elbow and targets k clusters (TP3).")

    st.divider()
    c1, c2, c3 = st.columns([1.2, 1, 2])
    with c1:
        run = st.button("Run clustering", use_container_width=True, type="primary")
    with c2:
        if st.button("Clear last result", use_container_width=True):
            st.session_state.last_clu = None
            st.rerun()
    with c3:
        st.caption(
            f"{len(selected)} method(s) · {len(features)} feature(s) · k = {k} · seed {int(seed)}"
            + (f" · ground truth: {truth}" if truth else " · no ground truth")
        )

    if run:
        if not selected:
            st.error("Select at least one clustering method.")
        elif config.get("missing_strategy") == "none" and int(df[features].isna().sum().sum()) > 0:
            st.error("Missing values are present but the strategy is 'keep'. Choose imputation or drop rows.")
        else:
            with st.spinner("Preprocessing, distance construction and clustering..."):
                exp = clustering.run_clustering(
                    df, features, config, selected, params,
                    ground_truth=truth, seed=int(seed), compute_elbow=True,
                    stability_runs=int(stability_runs) if stability_enabled else 0,
                )
            if not exp.get("ok"):
                st.error(exp.get("error", "The clustering could not run."))
            else:
                saved = common.save_experiment(exp, meta)
                saved["_figures_for_export"] = _build_figures(saved)
                st.session_state.last_clu = saved
                st.success(f"Experiment recorded as {saved['id']}.")

    exp = st.session_state.get("last_clu")
    if not exp:
        return
    common.section("3 · Results", f"Experiment {exp.get('id')} · {exp.get('timestamp', '')}")
    valid = {k: v for k, v in exp["results"].items() if "error" not in v}
    sil_values = [(v["evaluation"]["silhouette"], v["name"]) for v in valid.values() if v["evaluation"]["silhouette"] is not None]
    best_sil = max(sil_values) if sil_values else None
    inert_values = [(v["evaluation"]["inertia_per_point"], v["name"]) for v in valid.values() if v["evaluation"]["inertia_per_point"] is not None]
    best_inert = min(inert_values) if inert_values else None
    common.kpi_cards(
        [
            {"label": "Methods run", "value": str(len(valid)), "hint": f"{len(exp['results']) - len(valid)} rejected"},
            {"label": "Best silhouette", "value": "—" if not best_sil else f"{best_sil[0]:.3f}", "hint": "higher is better" if best_sil else "not available"},
            {"label": "Lowest inertia / point", "value": "—" if not best_inert else f"{best_inert[0]:.3f}", "hint": "lower is more compact"},
            {"label": "Rows used", "value": f"{exp['preprocessing']['n_used']:,}", "hint": f"from {exp['preprocessing']['n_original']:,} original rows"},
        ]
    )
    if exp.get("warnings"):
        for warning in exp["warnings"]:
            common.callout(html.escape(warning), "amber")
    if best_sil:
        st.caption(f"Highest silhouette: **{best_sil[1]}** ({best_sil[0]:.4f}) · lowest inertia per point: **{best_inert[1]}** ({best_inert[0]:.4f})" if best_inert else f"Highest silhouette: **{best_sil[1]}** ({best_sil[0]:.4f})")

    comp = exp["comparison"]
    comp_display = comp.drop(columns=["Algorithm key"], errors="ignore")
    tab_overview, tab_metrics, tab_visuals, tab_hier, tab_dbscan, tab_stability, tab_interp, tab_export = st.tabs(
        ["Overview", "Metrics", "Visualisations", "Hierarchical", "DBSCAN diagnostics", "Stability", "Interpretation", "Export"]
    )

    with tab_overview:
        common.section("Comparison table")
        st.dataframe(comp_display, use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            common.section("Preprocessing log")
            for line in exp["preprocessing"]["log"]:
                st.markdown(f"- {line}")
        with c2:
            common.section("Method status")
            for key, res in exp["results"].items():
                if "error" in res:
                    st.markdown(f"- **{res['name']}**: {res['error']}")
                else:
                    ev = res["evaluation"]
                    sil_text = "—" if ev["silhouette"] is None else f"{ev['silhouette']:.3f}"
                    st.markdown(
                        f"- **{res['name']}**: {ev['n_clusters']} cluster(s), "
                        f"noise {ev['noise']}, silhouette {sil_text}"
                    )

    with tab_metrics:
        st.dataframe(comp_display, use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            _plot(viz.metrics_comparison_bar(comp, ["Silhouette"], "Silhouette comparison"), "clu_sil")
        with c2:
            _plot(viz.inertia_method_comparison(comp), "clu_inertia")
        if isinstance(exp.get("k_selection"), pd.DataFrame) and not exp["k_selection"].empty:
            chosen_k = None
            if "kmeans" in valid:
                chosen_k = valid["kmeans"].get("params", {}).get("k")
            _plot(
                viz.silhouette_vs_k_figure(exp["k_selection"], chosen_k),
                "clu_sil_vs_k",
            )
            st.caption(
                "TP2/TP3 choose k by combining the elbow with the best average silhouette. "
                "The dashed line marks the k used in this experiment."
            )
        _plot(viz.metrics_comparison_bar(comp, ["Separation"], "Centroid separation"), "clu_sep")
        if ("ARI" in comp.columns) and bool(comp["ARI"].notna().any()):
            _plot(viz.metrics_comparison_bar(comp, ["ARI", "Homogeneity", "Completeness", "V-Measure"], "External metrics vs ground truth"), "clu_ext")
            st.caption(
                "External indices compare cluster labels with the selected ground-truth column. Cluster numbers "
                "are arbitrary; the ground truth was not used to fit the methods."
            )

    with tab_visuals:
        if not valid:
            st.caption("No valid result.")
        else:
            sel = st.selectbox("Method", list(valid.keys()), format_func=lambda k: valid[k]["name"], key="clu_visual_model")
            res = valid[sel]
            labels = np.asarray(res["labels"])
            plot_df = exp["plot_df"]
            numeric = [c for c in exp.get("numeric_features", []) if c in plot_df.columns]
            if len(numeric) < 2:
                common.callout(
                    "Fewer than two numerical features are available for a 2D scatter plot. "
                    "The clustering still used all selected (encoded) features.",
                    "amber",
                )
            else:
                c1, c2, c3 = st.columns(3)
                with c1:
                    x = st.selectbox("X axis", numeric, index=0, key=f"clu_x_{sel}")
                with c2:
                    y = st.selectbox("Y axis", numeric, index=min(1, len(numeric) - 1), key=f"clu_y_{sel}")
                with c3:
                    mode = st.selectbox("Plot", ["2D", "3D"], key=f"clu_mode_{sel}")
                centers = pd.DataFrame.from_dict(res["centers_original"], orient="index") if res.get("centers_original") else None
                medoid_df = res.get("_medoid_df")
                if mode == "3D" and len(numeric) >= 3:
                    z = st.selectbox("Z axis", numeric, index=min(2, len(numeric) - 1), key=f"clu_z_{sel}")
                    _plot(
                        viz.scatter3d_clusters(
                            plot_df, x, y, z, labels, f"{res['name']} · 3D view",
                            axis_note="Axes: original values; clustering uses all preprocessed features.",
                        ),
                        f"clu_3d_{sel}",
                    )
                else:
                    _plot(
                        viz.scatter_clusters(
                            plot_df, x, y, labels, f"{res['name']} · {x} vs {y}",
                            centers=centers, medoid_df=medoid_df,
                            axis_note="Axes: original values; clustering uses all preprocessed features.",
                        ),
                        f"clu_2d_{sel}",
                    )
                st.caption(
                    "The scatter axes show original feature values selected above. The algorithm itself was "
                    "run on the full preprocessed feature space, so this plot is an interpretable projection, "
                    "not a different clustering input."
                )
            _plot(viz.cluster_size_bar(labels, f"{res['name']} · cluster distribution"), f"clu_sizes_{sel}")
            if res.get("evaluation", {}).get("silhouette_values") is not None:
                _plot(
                    viz.silhouette_figure(
                        res["evaluation"]["silhouette_values"], labels,
                        res["evaluation"].get("silhouette"), f"Silhouette · {res['name']}",
                    ),
                    f"clu_silplot_{sel}",
                )
            if numeric:
                feat = st.selectbox("Feature distribution by cluster", numeric, key=f"clu_hist_feature_{sel}")
                _plot(viz.feature_histogram_by_cluster(plot_df, feat, labels, f"{feat} by cluster · {res['name']}"), f"clu_hist_{sel}")

    with tab_hier:
        hier = [(k, r) for k, r in valid.items() if r["key"] in ("agnes", "diana")]
        if not hier:
            common.callout("Run AGNES or DIANA to see dendrograms and split details.", "cyan")
        else:
            for key, res in hier:
                common.section(res["name"])
                if res.get("_Z") is not None:
                    _plot(
                        viz.dendrogram_figure(res["_Z"], int(res.get("params", {}).get("k", 3)), f"Dendrogram · {res['name']}"),
                        f"clu_dendro_{key}",
                    )
                    st.caption(
                        "The dendrogram shows the merge order; the dashed line is the cut producing the chosen k. "
                        "For readability the x-axis omits individual observation labels."
                    )
                if res.get("linkage_scores"):
                    st.dataframe(pd.DataFrame(res["linkage_scores"]).T, use_container_width=True)
                    st.caption("Automatic linkage selection compares single, complete and average by inertia (TP3).")
                if res.get("history"):
                    st.dataframe(pd.DataFrame(res["history"]), use_container_width=True, hide_index=True)
                    st.caption("DIANA split history: diameter of the cluster that was divided and the resulting groups.")

    with tab_dbscan:
        db = valid.get("dbscan")
        if not db:
            common.callout("Run DBSCAN to see the k-distance graph and tuning table.", "cyan")
        else:
            if db.get("k_distance"):
                _plot(
                    viz.k_distance_figure(db["k_distance"]["x"], db["k_distance"]["y"], db.get("eps"), "Sorted k-distance graph"),
                    "clu_kdistance",
                )
                st.caption(
                    f"Selected eps = {db.get('eps')} and min_samples = {db.get('min_samples')}. "
                    f"The elbow suggests eps ≈ {db.get('suggested_eps')} for that min_samples."
                )
            st.markdown(
                f"**Core points:** {db.get('core_points', 0)} · **Noise:** {db['evaluation']['noise']} · "
                f"**Clusters:** {db['evaluation']['n_clusters']}"
            )
            if db.get("tuning") and isinstance(db["tuning"].get("candidates"), pd.DataFrame):
                cand = db["tuning"]["candidates"]
                if not cand.empty:
                    st.dataframe(cand, use_container_width=True, hide_index=True)
                    st.caption("Candidate (MinPts, eps) pairs that produced exactly the requested number of clusters.")
                if db["tuning"].get("message"):
                    st.caption(db["tuning"]["message"])

    with tab_stability:
        stability = exp.get("stability")
        if not stability:
            common.callout(
                "Stability analysis was not requested. Enable it in the setup and select K-Means and/or "
                "K-Medoids to repeat the algorithm over several random starts (TP2/TP3).",
                "cyan",
            )
        else:
            st.caption(
                f"{stability.get('runs')} run(s) with k = {stability.get('k')}. Silhouette values for the "
                "stability table are estimated on a sample when the dataset is large; the main experiment "
                "still reports the full silhouette."
            )
            st.dataframe(stability["table"], use_container_width=True, hide_index=True)
            _plot(
                viz.stability_hist(stability["inertia"], stability.get("k", 3)),
                "clu_stability_hist",
            )
            st.caption(
                "A narrow inertia distribution indicates a stable partition across random starts; a wide "
                "distribution indicates that the result depends strongly on initialisation."
            )

    with tab_interp:
        common.render_interpretation(exp["interpretation"])
        st.caption(
            "Clustering interpretation is based on the computed inertia, silhouette, separation, noise counts and "
            "cluster sizes. No ground-truth information is used unless a ground-truth column was selected."
        )

    with tab_export:
        common.render_artifact_exports(exp, "clu", figures=exp.get("_figures_for_export"))

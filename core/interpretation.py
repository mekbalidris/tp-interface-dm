"""Rule-based educational interpretation of computed results.

Nothing here invents scores: every sentence is derived from the metrics stored
in the experiment dictionary.  When a statement cannot be supported by the
available results, the text says so explicitly.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _pct(value: float | None) -> str:
    return "not available" if value is None else f"{value * 100:.1f}%"


def _num(value: float | None, digits: int = 3) -> str:
    return "not available" if value is None else f"{value:.{digits}f}"


def _silhouette_sentence(score: float | None) -> str:
    if score is None:
        return (
            "The silhouette coefficient could not be computed, which normally happens when "
            "fewer than two non-empty clusters remain."
        )
    if score > 0.5:
        return (
            f"The mean silhouette is {score:.3f}. On the usual reading of this coefficient "
            "(range -1 to 1), values above 0.5 indicate clusters that are clearly separated."
        )
    if score > 0.25:
        return (
            f"The mean silhouette is {score:.3f}. This is a moderate value: the clusters are "
            "visible but their boundaries overlap to some extent."
        )
    if score >= 0:
        return (
            f"The mean silhouette is {score:.3f}. This is low: observations sit close to the "
            "boundary between clusters, so the partition is weakly separated."
        )
    return (
        f"The mean silhouette is {score:.3f}, which is negative. On average, observations are "
        "closer to another cluster than to their own, a sign that the assignment or k may be "
        "inappropriate."
    )


def interpret_classification(exp: dict[str, Any]) -> str:
    lines: list[str] = []
    results = exp.get("results", {})
    target = exp.get("target", "target")
    baseline = exp.get("baseline")
    labels = exp.get("labels", [])
    positive = exp.get("positive_class")
    is_binary = exp.get("is_binary", False)
    test_dist = exp.get("test_distribution", {})
    split = exp.get("split", {})
    n_test = sum(int(v) for v in test_dist.values()) if test_dist else 0

    lines.append("### A. Results interpretation")
    lines.append(
        f"The target is **{target}** and the selected features are "
        + ", ".join(f"`{f}`" for f in exp.get("features", []))
        + "."
    )
    if test_dist:
        lines.append(
            "The test set contains "
            + ", ".join(f"{k}: {v}" for k, v in test_dist.items())
            + f" observation(s) ({n_test} in total)."
        )
    if baseline is not None:
        lines.append(
            f"The majority-class baseline on the test set is **{_pct(baseline)}**: a model "
            "that always predicts the most frequent class would obtain this accuracy."
        )

    for key, res in results.items():
        if "error" in res:
            lines.append(f"- **{res['name']}** could not be evaluated: {res['error']}")
            continue
        m = res["metrics"]
        lines.append(f"#### {res['name']}")
        lines.append(
            f"Accuracy is **{m['Accuracy']:.3f}**, precision **{m['Precision']:.3f}**, "
            f"recall **{m['Recall']:.3f}** and F1-score **{m['F1-score']:.3f}** on the test set."
        )
        if baseline is not None:
            diff = m["Accuracy"] - baseline
            if diff > 0.05:
                lines.append(
                    f"Its accuracy is {diff * 100:.1f} percentage points above the majority "
                    "baseline, so the model is learning more than the class frequencies."
                )
            elif diff > -0.02:
                lines.append(
                    "Its accuracy is close to the majority baseline: the model adds little "
                    "accuracy beyond always predicting the majority class, even if its "
                    "precision/recall profile can still be useful."
                )
            else:
                lines.append(
                    f"Its accuracy is {abs(diff) * 100:.1f} percentage points below the majority "
                    "baseline. On this split the model is not competitive with the trivial baseline."
                )
        if is_binary and positive is not None:
            tp, tn = m.get("TP"), m.get("TN")
            fp, fn = m.get("FP"), m.get("FN")
            lines.append(
                f"For the positive class `{positive}`, TP = {tp}, TN = {tn}, FP = {fp}, FN = {fn}. "
                "Precision is TP / (TP + FP) and recall is TP / (TP + FN); F1 is their harmonic mean."
            )
            if tp is not None and fp is not None and fn is not None:
                if m["Recall"] + 0.10 < m["Precision"]:
                    lines.append(
                        "Recall is clearly lower than precision: the model misses a noticeable "
                        "number of positive cases (false negatives) and is conservative about "
                        "predicting the positive class."
                    )
                elif m["Precision"] + 0.10 < m["Recall"]:
                    lines.append(
                        "Precision is clearly lower than recall: the model detects most positive "
                        "cases but also produces more false alarms (false positives)."
                    )
                else:
                    lines.append(
                        "Precision and recall are reasonably balanced on this split; neither "
                        "error type dominates the other."
                    )
        cm = np.asarray(m.get("confusion", []))
        if cm.ndim == 2 and cm.size > 0 and len(labels) == cm.shape[0]:
            off = []
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    if i != j and cm[i, j] > 0:
                        off.append((int(cm[i, j]), str(labels[i]), str(labels[j])))
            if off:
                count, real, pred = max(off)
                lines.append(
                    f"The largest off-diagonal cell of the confusion matrix is {count} case(s) "
                    f"where the real class `{real}` was predicted as `{pred}`."
                )
            else:
                lines.append("The confusion matrix has no off-diagonal errors on this test set.")
        if res.get("cv"):
            cv = res["cv"]
            if isinstance(cv, dict) and "error" in cv:
                lines.append(f"Cross-validation could not be computed: {cv['error']}")
            elif isinstance(cv, dict):
                parts = []
                for metric in ("Accuracy", "Precision", "Recall", "F1-score"):
                    if metric in cv and cv[metric]["mean"] is not None:
                        parts.append(
                            f"{metric} {cv[metric]['mean']:.3f} ± {cv[metric]['std']:.3f}"
                        )
                if parts:
                    lines.append(
                        "Stratified cross-validation on the training set gives "
                        + "; ".join(parts)
                        + ". The standard deviation shows how stable the estimate is across folds."
                    )
        if res.get("details", {}).get("depth") is not None:
            det = res["details"]
            lines.append(
                f"The tree has depth {det.get('depth')} and {det.get('leaves')} leaves "
                f"(pruning strength ccp_alpha = {det.get('ccp_alpha', 0):.6g})."
            )

    curve = exp.get("knn_curve")
    if isinstance(curve, pd.DataFrame) and not curve.empty and "Precision" in curve.columns:
        best_k = int(curve["Precision"].idxmax())
        row = curve.loc[best_k]
        lines.append(
            f"The k-NN tuning curve shows that, on this test split, precision is highest at "
            f"k = {best_k} ({row['Precision']:.3f}), with recall {row['Recall']:.3f}, "
            f"F1-score {row['F1-score']:.3f} and accuracy {row['Accuracy']:.3f}. TP5 notes that the "
            "best precision and the best precision–recall balance are not necessarily at the same k."
        )

    lines.append("### B. Metric interpretation")
    if is_binary:
        lines.append(
            f"- **Accuracy**: proportion of all test observations that are correctly classified. "
            f"Here it is computed on {n_test} test observations."
        )
        lines.append(
            "- **Precision**: among the observations predicted as the positive class, the "
            "proportion that really belong to it. It penalises false positives."
        )
        lines.append(
            "- **Recall**: among the real positive observations, the proportion that the model "
            "detects. It penalises false negatives."
        )
        lines.append(
            "- **F1-score**: harmonic mean of precision and recall; useful when the classes are "
            "imbalanced because it balances both error types."
        )
    else:
        lines.append(
            f"- The target has {len(labels)} classes, so precision, recall and F1-score are "
            "**macro averages**: each class contributes equally, regardless of its frequency "
            "(TP7). Per-class values are available in the detailed report."
        )
        lines.append(
            "- **Accuracy** remains the overall proportion of correct predictions, but it can "
            "hide poor performance on a small class."
        )
    lines.append(
        "- The **confusion matrix** shows exactly which classes are confused; diagonal cells are "
        "correct predictions and off-diagonal cells are errors."
    )
    if exp.get("cv_enabled"):
        lines.append(
            "- **Cross-validation** repeats the evaluation on several folds of the training data, "
            "which reduces the dependence on one lucky or unlucky test split (TP6)."
        )
    if exp.get("results"):
        lines.append(
            "The percentages and coefficients above are calculated directly from the recorded "
            "test predictions; they are not estimates inserted by the interface."
        )

    lines.append("### C. Visual interpretation")
    lines.append(
        "The confusion-matrix heatmaps show the distribution of correct and incorrect "
        "predictions. A dark diagonal with few off-diagonal cells indicates a model that "
        "separates the classes well on this test set. The comparison bar chart displays the same "
        "four metrics side by side; a model that is high on accuracy but low on recall is likely "
        "favouring the majority class. The tree image (when a decision tree is selected) shows "
        "the actual splits chosen by the fitted model."
    )

    lines.append("### D. Comparison conclusions")
    valid = {k: v for k, v in results.items() if "error" not in v}
    if len(valid) > 1:
        metric_sets = {
            "F1-score": [(v["metrics"]["F1-score"], v["short"]) for v in valid.values()],
            "Accuracy": [(v["metrics"]["Accuracy"], v["short"]) for v in valid.values()],
            "Precision": [(v["metrics"]["Precision"], v["short"]) for v in valid.values()],
            "Recall": [(v["metrics"]["Recall"], v["short"]) for v in valid.values()],
        }
        for metric, values in metric_sets.items():
            values.sort(reverse=True)
            best_value, best_name = values[0]
            if len(values) > 1 and abs(values[0][0] - values[1][0]) < 1e-12:
                tied = [name for val, name in values if abs(val - best_value) < 1e-12]
                lines.append(f"- Best **{metric}**: {', '.join(tied)} (tied at {best_value:.3f}).")
            else:
                lines.append(f"- Best **{metric}**: {best_name} ({best_value:.3f}).")
        f1_values = sorted(metric_sets["F1-score"], reverse=True)
        if len(f1_values) > 1:
            gap = f1_values[0][0] - f1_values[1][0]
            if gap < 0.01:
                lines.append(
                    "The F1-scores are almost identical, so the ranking is not meaningful on "
                    "this split; a different seed or cross-validation could change it."
                )
            else:
                lines.append(
                    f"The F1 gap between the first two models is {gap:.3f}. Under this split and "
                    "these parameter settings, the leading model is better balanced, but this is "
                    "not a universal superiority claim."
                )
        if any(v["metrics"]["Precision"] != v["metrics"]["Recall"] for v in valid.values()):
            lines.append(
                "Where precision and recall disagree, the choice depends on the application: "
                "a medical screening task usually prioritises recall, while a task with costly "
                "false alarms prioritises precision."
            )
    else:
        lines.append(
            "Only one algorithm produced valid results, so no cross-algorithm ranking is made. "
            "Select several algorithms to obtain a comparison."
        )
    skipped = [v for v in results.values() if "error" in v]
    if skipped:
        lines.append(
            "Excluded from the ranking: "
            + "; ".join(f"{v['name']} ({v['error']})" for v in skipped)
            + "."
        )

    lines.append("### E. Recommendations")
    recs: list[str] = []
    selected = [v for v in valid.values()]
    if any(v["key"] == "knn" for v in selected) and exp.get("config", {}).get("scaling") == "none":
        recs.append(
            "K-NN was run without scaling. Because it uses Euclidean distances, Z-score "
            "standardisation (as in TP5) is recommended so that no attribute dominates by "
            "its unit."
        )
    if any(v["key"] == "multinomial_nb" for v in selected) and exp.get("config", {}).get("scaling") != "none":
        recs.append(
            "MultinomialNB interprets values as counts; scaling changes their meaning. TP6 "
            "shows that Min-Max scaling can strongly degrade it, so use raw non-negative counts."
        )
    if exp.get("cv_enabled") is False:
        recs.append(
            "This result comes from a single train/test split. Enable stratified cross-validation "
            "to check that the ranking is stable (TP6)."
        )
    if n_test and n_test < 100:
        recs.append(
            f"The test set has only {n_test} observations: one different prediction changes "
            f"accuracy by about {100 / n_test:.1f} percentage points. Interpret small metric "
            "differences with caution."
        )
    if baseline is not None and any(v["metrics"]["Accuracy"] <= baseline for v in valid.values()):
        recs.append(
            "At least one model is at or below the majority baseline. For imbalanced data, "
            "accuracy is not sufficient; examine precision, recall and F1-score per class."
        )
    if any(v["key"] in ("c45", "cart") and v.get("details", {}).get("depth", 0) > 6 for v in valid.values()):
        recs.append(
            "A selected tree is deep. Cost-complexity pruning (ccp_alpha) or a lower max depth "
            "can reduce overfitting; the automatic pruning option follows TP7."
        )
    if any(v["key"] == "gaussian_nb" for v in selected) and exp.get("preprocessing", {}).get("categorical"):
        recs.append(
            "GaussianNB assumes a normal distribution per class; this assumption is weak for "
            "one-hot encoded categorical attributes. A tree or k-NN may be more appropriate there."
        )
    if not recs:
        recs.append(
            "No specific preprocessing defect was detected from the recorded configuration. "
            "To go further, compare the per-class report and inspect the misclassified rows."
        )
    lines.extend(f"- {r}" for r in recs)
    lines.append(
        "These recommendations are limited to the methods studied in TP5–TP7 (scaling, "
        "stratified splitting, cross-validation, class-imbalance aware metrics and tree pruning)."
    )

    lines.append("### F. Limitations")
    lines.append(
        "The scores describe this particular dataset, split and random seed. They do not prove "
        "that a model will generalise to new data. If the test set is small or the classes are "
        "imbalanced, prefer the cross-validated estimates and the per-class results over a "
        "single accuracy value."
    )
    return "\n\n".join(lines)


def interpret_clustering(exp: dict[str, Any]) -> str:
    lines: list[str] = []
    results = exp.get("results", {})
    comparison = exp.get("comparison")
    n_used = int(exp.get("preprocessing", {}).get("n_used", 0))
    ground_truth = exp.get("ground_truth")
    lines.append("### A. Results interpretation")
    lines.append(
        f"Clustering used **{n_used}** observation(s) and the features "
        + ", ".join(f"`{f}`" for f in exp.get("features", []))
        + ". The preprocessing steps are listed in the experiment log."
    )

    k_selection = exp.get("k_selection")
    if isinstance(k_selection, pd.DataFrame) and not k_selection.empty and k_selection["Silhouette"].notna().any():
        best_row = k_selection.loc[k_selection["Silhouette"].idxmax()]
        lines.append(
            f"The K-Means silhouette curve over k identifies k = {int(best_row['k'])} as the best "
            f"average silhouette ({float(best_row['Silhouette']):.4f}). Compare this with the k actually "
            "used in the experiment; they need not coincide."
        )
    elbow = exp.get("elbow")
    if elbow and elbow.get("inertia"):
        ks = elbow["k"]
        inertias = elbow["inertia"]
        drops = [inertias[i] - inertias[i + 1] for i in range(len(inertias) - 1)]
        if drops:
            idx = int(np.argmax(drops))
            lines.append(
                f"The elbow curve drops most strongly between k = {ks[idx]} and k = {ks[idx + 1]} "
                f"(inertia {inertias[idx]:.2f} → {inertias[idx + 1]:.2f}). The actual number of "
                "clusters should be confirmed with the silhouette values, not the elbow alone."
            )

    for key, res in results.items():
        if "error" in res:
            lines.append(f"- **{res['name']}** could not run: {res['error']}")
            continue
        ev = res["evaluation"]
        lines.append(f"#### {res['name']}")
        if ev["n_clusters"] == 0:
            lines.append("No cluster was formed; every observation was labelled as noise.")
            continue
        sizes = ", ".join(f"cluster {c}: {s}" for c, s in ev["sizes"].items())
        lines.append(
            f"The method produced **{ev['n_clusters']}** cluster(s): {sizes}. "
            f"Noise points: {ev['noise']}."
        )
        if ev["noise"] > 0:
            lines.append(
                "Noise points are not assigned to any cluster. As in TP3, the internal measures "
                "below (inertia, silhouette, separation) are computed on the clustered points "
                "only, while the external measures keep noise as its own group."
            )
        if ev["inertia_per_point"] is not None:
            lines.append(
                f"Inertia / WCSS = {ev['inertia']:.2f}, i.e. {ev['inertia_per_point']:.3f} per "
                "clustered point. Lower inertia means more compact clusters, but it is not "
                f"directly comparable across different values of k."
            )
        lines.append(_silhouette_sentence(ev["silhouette"]))
        lines.append(
            f"The mean separation between cluster centroids is {ev['separation']:.3f}; this is "
            "the average distance between the centroids of every pair of clusters (TP3)."
        )
        if ev["sizes"]:
            dominant = max(ev["sizes"], key=ev["sizes"].get)
            share = ev["sizes"][dominant] / max(ev["clustered"], 1)
            if share > 0.7:
                lines.append(
                    f"One cluster contains {share:.1%} of the clustered observations. This "
                    "strongly unbalanced partition may indicate that k is too large, that the "
                    "method chained observations together, or that the data has one dense core."
                )
        if res.get("linkage"):
            lines.append(
                f"AGNES selected the **{res['linkage']}** linkage."
                + (
                    " The linkage was chosen automatically by the lowest inertia among single, "
                    "complete and average, as in TP3."
                    if res.get("linkage_scores")
                    else ""
                )
            )
        if res.get("medoid_rows"):
            shown = ", ".join(str(r) for r in res["medoid_rows"][:10])
            lines.append(f"The medoids are real rows of the dataset: {shown}.")
        if res.get("eps") is not None:
            lines.append(
                f"DBSCAN used eps = {res['eps']:.4f} and min_samples = {res['min_samples']} "
                f"({res.get('core_points', 0)} core points)."
            )
            if res.get("suggested_eps") is not None:
                lines.append(
                    f"The k-distance elbow suggests eps ≈ {res['suggested_eps']:.4f} for this "
                    "min_samples value."
                )
        ext = ev.get("external", {})
        if ext:
            lines.append(
                f"External evaluation against `{ground_truth}` gives ARI = {ext.get('ARI', float('nan')):.3f}, "
                f"homogeneity = {ext.get('Homogeneity', float('nan')):.3f}, completeness = "
                f"{ext.get('Completeness', float('nan')):.3f} and V-Measure = "
                f"{ext.get('V-Measure', float('nan')):.3f}."
            )

    curve = exp.get("knn_curve")
    if isinstance(curve, pd.DataFrame) and not curve.empty and "Precision" in curve.columns:
        best_k = int(curve["Precision"].idxmax())
        row = curve.loc[best_k]
        lines.append(
            f"The k-NN tuning curve shows that, on this test split, precision is highest at "
            f"k = {best_k} ({row['Precision']:.3f}), with recall {row['Recall']:.3f}, "
            f"F1-score {row['F1-score']:.3f} and accuracy {row['Accuracy']:.3f}. TP5 notes that the "
            "best precision and the best precision–recall balance are not necessarily at the same k."
        )

    stability = exp.get("stability")
    if isinstance(stability, dict) and stability.get("table") is not None and len(stability["table"]):
        stable = stability["table"]
        lines.append(
            "A stability analysis over "
            + str(stability.get("runs"))
            + " random starts gives the following inertia mean ± standard deviation: "
            + "; ".join(
                f"{row['Method']} {row['Inertia mean']:.2f} ± {row['Inertia std']:.2f}"
                for _, row in stable.iterrows()
            )
            + ". A small standard deviation relative to the mean indicates a more stable partition."
        )

    lines.append("### B. Metric interpretation")
    lines.append(
        "- **Inertia / WCSS** is the sum of squared distances from each clustered point to the "
        "mean of its cluster. Lower values mean more compact clusters; it decreases as k grows, "
        "so it must be compared with care."
    )
    lines.append(
        "- **Inertia per clustered point** divides the inertia by the number of clustered points; "
        "it is fairer when one method (DBSCAN) leaves noise out."
    )
    lines.append(
        "- **Separation** is the average distance between cluster centroids: higher values mean "
        "the cluster centres are farther apart."
    )
    lines.append(
        "- **Silhouette** compares, for each point, its average distance to its own cluster (a) "
        "with its average distance to the nearest other cluster (b). The coefficient is "
        "(b − a) / max(a, b); it lies between -1 and 1 and is averaged over points."
    )
    if ground_truth:
        lines.append(
            "- **ARI** measures agreement between the cluster labels and the real class labels "
            "(1 = perfect agreement, 0 = chance level). **Homogeneity** checks whether each "
            "cluster contains a single class, **completeness** whether each class is in a single "
            "cluster, and **V-Measure** is their harmonic mean (TP3)."
        )
        lines.append(
            "The ground-truth column was used **only for external evaluation**; it was not part "
            "of the clustering input. Cluster numbers are arbitrary and do not mean the same "
            "thing as class labels."
        )
    else:
        lines.append(
            "No ground-truth column was selected, so external indices (ARI, homogeneity, "
            "completeness, V-Measure) are not calculated. Clustering remains an unsupervised "
            "exploration: there is no absolute correct partition."
        )

    lines.append("### C. Visual interpretation")
    lines.append(
        "The 2D/3D scatter plots use the numerical features selected for plotting; when scaling "
        "or encoding is applied, the clustering itself still uses the full preprocessed feature "
        "space. Centroids and medoids are drawn on the original numerical axes. The dendrogram "
        "shows the merge order and the cut that produces k clusters. The elbow curve shows the "
        "trade-off between k and inertia. Silhouette plots show whether individual observations "
        "are well matched to their cluster."
    )

    lines.append("### D. Comparison conclusions")
    valid = {k: v for k, v in results.items() if "error" not in v}
    if len(valid) > 1:
        sil = [(v["evaluation"]["silhouette"], v["name"]) for v in valid.values() if v["evaluation"]["silhouette"] is not None]
        inert = [(v["evaluation"]["inertia_per_point"], v["name"]) for v in valid.values() if v["evaluation"]["inertia_per_point"] is not None]
        if sil:
            sil.sort(reverse=True)
            lines.append(f"- Highest silhouette: **{sil[0][1]}** ({sil[0][0]:.4f}).")
        if inert:
            inert.sort()
            lines.append(f"- Lowest inertia per clustered point: **{inert[0][1]}** ({inert[0][0]:.4f}).")
        noisy = [v for v in valid.values() if v["evaluation"]["noise"] > 0]
        if noisy and len(noisy) < len(valid):
            lines.append(
                "Some methods leave noise points out. Their inertia is computed on fewer "
                "observations, so compare inertia per point and read the noise counts before "
                "declaring a winner."
            )
        if sil and inert and sil[0][1] != inert[0][1]:
            lines.append(
                f"The silhouette prefers {sil[0][1]} while inertia per point prefers "
                f"{inert[0][1]}. This is a real trade-off: compactness and separation do not "
                "always select the same partition."
            )
        else:
            lines.append(
                "The criteria do not point to conflicting winners on these metrics, but no "
                "algorithm is universally superior: the result depends on the shape of the "
                "data, k and preprocessing."
            )
    else:
        lines.append(
            "Only one method produced valid results, so no comparison across algorithms is made."
        )
    skipped = [v for v in results.values() if "error" in v]
    if skipped:
        lines.append("Excluded: " + "; ".join(f"{v['name']} ({v['error']})" for v in skipped) + ".")

    lines.append("### E. Recommendations")
    recs: list[str] = []
    cfg = exp.get("config", {})
    distance_methods = any(v["key"] in ("kmeans", "kmedoids", "agnes", "diana", "dbscan") for v in valid.values())
    if distance_methods and cfg.get("scaling") == "none":
        recs.append(
            "Distance-based clustering was run on unscaled features. Min-Max normalisation or "
            "Z-score standardisation is recommended so that large-unit attributes do not "
            "dominate the distances (TP2/TP3)."
        )
    if exp.get("elbow"):
        recs.append(
            "Use the elbow curve together with the silhouette values before fixing k; TP2/TP3 "
            "explicitly combine both criteria rather than relying on the elbow alone."
        )
    if any(v["key"] == "dbscan" for v in valid.values()):
        recs.append(
            "For DBSCAN, read eps from the elbow of the sorted k-distance graph and start "
            "MinPts around the number of features + 1 (TP3). The automatic tuning above tests "
            "pairs around that elbow."
        )
    if any(v["key"] in ("agnes", "diana") for v in valid.values()) and n_used > 1500:
        recs.append(
            "Hierarchical methods are expensive on large datasets. The dendrogram is truncated "
            "for readability; the clustering still uses all selected rows."
        )
    if any(v["evaluation"]["silhouette"] is not None and v["evaluation"]["silhouette"] < 0.25 for v in valid.values()):
        recs.append(
            "At least one partition has a low silhouette. Try another k, another algorithm or "
            "additional relevant features; the current clusters overlap substantially."
        )
    if any(v["evaluation"]["noise"] > 0 for v in valid.values()):
        recs.append(
            "Noise points are part of the result, not errors: inspect them separately before "
            "deciding whether they are genuine outliers or the sign of an unsuitable eps."
        )
    if not recs:
        recs.append(
            "No obvious preprocessing or parameter issue is visible from the recorded values. "
            "Inspect the scatter plots and the cluster sizes to judge whether the partition is "
            "meaningful for the application."
        )
    lines.extend(f"- {r}" for r in recs)
    lines.append(
        "These recommendations stay within the methods studied in TP2 and TP3 (normalisation, "
        "elbow, silhouette, dendrogram, k-distance graph and linkage comparison)."
    )

    lines.append("### F. Limitations")
    lines.append(
        "Clustering has no unique correct answer without external ground truth. The results "
        "depend on the selected features, the preprocessing, k/eps and the random seed. The "
        "internal indices describe geometric compactness and separation, not whether the "
        "clusters are meaningful for a specific application."
    )
    return "\n\n".join(lines)


def summary_line(exp: dict[str, Any]) -> str:
    """A one-line summary used in tables and the dashboard."""
    if exp.get("task") == "classification":
        best = None
        for res in exp.get("results", {}).values():
            if "error" in res:
                continue
            if best is None or res["metrics"]["F1-score"] > best["metrics"]["F1-score"]:
                best = res
        if best:
            return (
                f"Best F1: {best['short']} ({best['metrics']['F1-score']:.3f}); "
                f"accuracy {best['metrics']['Accuracy']:.3f}."
            )
        return "No valid classifier."
    if exp.get("task") == "clustering":
        best = None
        for res in exp.get("results", {}).values():
            if "error" in res:
                continue
            score = res["evaluation"]["silhouette"]
            if score is not None and (best is None or score > best[1]):
                best = (res["name"], score)
        if best:
            return f"Best silhouette: {best[0]} ({best[1]:.3f})."
        return "No valid clustering result."
    return "Experiment"

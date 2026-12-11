"""Unsupervised clustering: K-Means, K-Medoids, AGNES, DIANA and DBSCAN.

Methods follow TP2 / TP3:
* K-Means with WCSS / inertia, elbow curve and silhouette;
* genuine medoid-based K-Medoids (PAM-style assignment / best-medoid update);
* AGNES with single, complete or average linkage (and automatic linkage choice);
* DIANA implemented as a divisive algorithm (largest-diameter cluster split);
* DBSCAN with eps / min_samples, the sorted k-distance graph and noise points;
* internal metrics: inertia (SSE), inertia per clustered point, separation, silhouette;
* external metrics when a ground-truth column is selected: ARI, homogeneity,
  completeness and V-Measure (noise kept as its own group, as in TP3).
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
    silhouette_samples,
    silhouette_score,
)
from sklearn.metrics.pairwise import pairwise_distances

from . import preprocessing as prep

CLUSTERERS: dict[str, dict[str, Any]] = {
    "kmeans": {
        "name": "K-Means",
        "family": "Partitional",
        "description": "Iteratively assigns points to the nearest centroid and updates "
        "centroids with the mean. Minimises the within-cluster sum of squares (TP2/TP3).",
        "key_params": "k (number of clusters)",
    },
    "kmedoids": {
        "name": "K-Medoids",
        "family": "Partitional",
        "description": "Uses real observations (medoids) as cluster representatives and "
        "minimises the sum of distances to them. More robust to outliers than K-Means (TP2/TP3).",
        "key_params": "k (number of clusters)",
    },
    "agnes": {
        "name": "AGNES",
        "family": "Agglomerative hierarchical",
        "description": "Starts with one cluster per observation and repeatedly merges the "
        "two closest clusters. Linkage can be single, complete or average (TP3).",
        "key_params": "k and linkage",
    },
    "diana": {
        "name": "DIANA",
        "family": "Divisive hierarchical",
        "description": "Starts with one cluster and repeatedly splits the cluster with the "
        "largest diameter, moving points that are closer to the splinter group (TP3).",
        "key_params": "k (number of clusters)",
    },
    "dbscan": {
        "name": "DBSCAN",
        "family": "Density-based",
        "description": "Builds clusters from core points and density-reachable neighbours, "
        "and labels isolated points as noise. Requires eps and min_samples (TP3).",
        "key_params": "eps and min_samples",
    },
}


# ---------------------------------------------------------------------------
# Distance utilities
# ---------------------------------------------------------------------------
def distance_matrix(X: np.ndarray | pd.DataFrame) -> np.ndarray:
    Xa = np.asarray(X, dtype=float)
    D = pairwise_distances(Xa, metric="euclidean")
    np.fill_diagonal(D, 0.0)
    return D


def _sse(X: np.ndarray, labels: np.ndarray) -> float:
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    total = 0.0
    for cluster in np.unique(labels[labels >= 0]):
        points = X[labels == cluster]
        if len(points):
            total += float(((points - points.mean(axis=0)) ** 2).sum())
    return total


def _separation(X: np.ndarray, labels: np.ndarray) -> float:
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    centers = [X[labels == c].mean(axis=0) for c in np.unique(labels[labels >= 0])]
    if len(centers) < 2:
        return 0.0
    distances = [
        float(np.linalg.norm(centers[i] - centers[j]))
        for i in range(len(centers))
        for j in range(i + 1, len(centers))
    ]
    return float(np.mean(distances)) if distances else 0.0


# ---------------------------------------------------------------------------
# Algorithms
# ---------------------------------------------------------------------------
def run_kmeans(X: np.ndarray, k: int, seed: int = 42, n_init: int = 10) -> dict[str, Any]:
    # TP2/TP3 start from randomly chosen observations, not k-means++.
    model = KMeans(n_clusters=int(k), init="random", n_init=int(n_init), random_state=seed)
    labels = model.fit_predict(X)
    return {
        "labels": labels,
        "centers": model.cluster_centers_,
        "inertia": float(model.inertia_),
    }


def run_kmedoids(
    D: np.ndarray, k: int, seed: int = 42, n_init: int = 3, max_iter: int = 100
) -> dict[str, Any]:
    """PAM-style K-Medoids: assign to closest medoid, update each medoid with the
    member that minimises the total distance inside its cluster."""
    n = len(D)
    k = int(k)
    if k < 1 or k > n:
        raise ValueError(f"k must be between 1 and {n}.")
    rng = np.random.default_rng(seed)
    rows = np.arange(n)
    best = None
    for _ in range(max(1, int(n_init))):
        medoids = rng.choice(n, k, replace=False)
        for _ in range(int(max_iter)):
            labels = D[:, medoids].argmin(axis=1)
            new_medoids = medoids.copy()
            for cluster in range(k):
                members = np.where(labels == cluster)[0]
                if len(members) == 0:
                    continue
                costs = D[np.ix_(members, members)].sum(axis=1)
                new_medoids[cluster] = members[int(costs.argmin())]
            if np.array_equal(new_medoids, medoids):
                break
            medoids = new_medoids
        labels = D[:, medoids].argmin(axis=1)
        distances = D[rows, medoids[labels]]
        cost = float((distances ** 2).sum())
        if best is None or cost < best["inertia"]:
            best = {
                "labels": labels,
                "medoids": medoids.tolist(),
                "inertia": cost,
                "distance_cost": float(distances.sum()),
            }
    return best


def run_agnes(D: np.ndarray, k: int, linkage_method: str = "average") -> dict[str, Any]:
    n = len(D)
    if n < 2:
        raise ValueError("AGNES requires at least two observations.")
    if linkage_method not in ("single", "complete", "average"):
        raise ValueError(f"Unsupported linkage: {linkage_method}")
    condensed = squareform(D, checks=False)
    Z = linkage(condensed, method=linkage_method)
    labels = fcluster(Z, t=int(k), criterion="maxclust") - 1
    return {"labels": labels, "Z": Z, "linkage": linkage_method}


def _agnes_with_inertia(D: np.ndarray, X: np.ndarray, k: int, linkage_method: str) -> dict[str, Any]:
    if linkage_method != "auto":
        res = run_agnes(D, k, linkage_method)
        return res
    condensed = squareform(D, checks=False)
    candidates = {}
    for method in ("single", "complete", "average"):
        Z = linkage(condensed, method=method)
        labels = fcluster(Z, t=int(k), criterion="maxclust") - 1
        candidates[method] = {"Z": Z, "labels": labels, "sse": _sse(X, labels)}
    chosen = min(candidates, key=lambda m: candidates[m]["sse"])
    return {
        "labels": candidates[chosen]["labels"],
        "Z": candidates[chosen]["Z"],
        "linkage": chosen,
        "linkage_scores": {m: {"sse": float(c["sse"]), "clusters": int(len(np.unique(c["labels"])))} for m, c in candidates.items()},
    }


def run_diana(D: np.ndarray, k: int) -> dict[str, Any]:
    """Divisive analysis as implemented in TP3."""
    n = len(D)
    k = int(k)
    if k < 1 or k > n:
        raise ValueError(f"k must be between 1 and {n}.")
    clusters: list[np.ndarray] = [np.arange(n)]
    diameters: list[float] = [float(D.max()) if n > 1 else 0.0]
    history: list[dict[str, Any]] = []

    while len(clusters) < k:
        index = int(np.argmax(diameters))
        members = clusters[index]
        m = len(members)
        if m <= 1:
            break
        Dc = D[np.ix_(members, members)]
        first = int((Dc.sum(axis=1) / max(m - 1, 1)).argmax())
        in_splinter = np.zeros(m, dtype=bool)
        in_splinter[first] = True
        sum_rest = Dc.sum(axis=1) - Dc[:, first]
        sum_splinter = Dc[:, first].copy()

        while True:
            n_splinter = int(in_splinter.sum())
            n_rest = m - n_splinter
            if n_rest <= 1:
                break
            gain = sum_rest / max(n_rest - 1, 1) - sum_splinter / max(n_splinter, 1)
            gain[in_splinter] = -np.inf
            best = int(gain.argmax())
            if gain[best] <= 0:
                break
            in_splinter[best] = True
            sum_rest -= Dc[:, best]
            sum_splinter += Dc[:, best]

        original, splinter = members[~in_splinter], members[in_splinter]
        if len(original) == 0 or len(splinter) == 0:
            break
        history.append(
            {
                "Split cluster size": int(m),
                "Original group": int(len(original)),
                "Splinter group": int(len(splinter)),
                "Diameter": round(float(diameters[index]), 4),
            }
        )
        clusters[index] = original
        diameters[index] = float(D[np.ix_(original, original)].max()) if len(original) > 1 else 0.0
        clusters.append(splinter)
        diameters.append(float(D[np.ix_(splinter, splinter)].max()) if len(splinter) > 1 else 0.0)

    labels = np.empty(n, dtype=int)
    for number, members in enumerate(clusters):
        labels[members] = number
    return {"labels": labels, "history": history, "n_clusters": len(clusters)}


def run_dbscan(D: np.ndarray, eps: float, min_samples: int) -> dict[str, Any]:
    model = DBSCAN(eps=float(eps), min_samples=int(min_samples), metric="precomputed")
    labels = model.fit_predict(D)
    return {
        "labels": labels,
        "core_sample_indices": model.core_sample_indices_.tolist(),
        "n_clusters": int(len(set(labels)) - (1 if -1 in labels else 0)),
        "n_noise": int((labels == -1).sum()),
    }


def k_distance_curve(D: np.ndarray, min_samples: int) -> np.ndarray:
    idx = max(int(min_samples) - 1, 0)
    return np.sort(np.sort(D, axis=1)[:, idx])


def elbow_index(curve: np.ndarray) -> int:
    curve = np.asarray(curve, dtype=float)
    if len(curve) < 3:
        return 0
    x = np.linspace(0, 1, len(curve))
    span = curve.max() - curve.min()
    y = (curve - curve.min()) / span if span > 0 else np.zeros_like(curve)
    return int(np.argmax(x - y))


def suggest_eps(D: np.ndarray, min_samples: int) -> float:
    curve = k_distance_curve(D, min_samples)
    if len(curve) > 50:
        visible = curve[: int(0.99 * len(curve))]
    else:
        visible = curve
    idx = elbow_index(visible)
    return float(visible[idx])


def _sample_silhouette(X: np.ndarray, labels: np.ndarray) -> float | None:
    labels = np.asarray(labels)
    keep = labels >= 0
    Xk, lk = np.asarray(X)[keep], labels[keep]
    if len(np.unique(lk)) < 2 or len(lk) <= len(np.unique(lk)):
        return None
    try:
        if len(lk) > 2500:
            return float(silhouette_score(Xk, lk, sample_size=2500, random_state=42))
        return float(silhouette_score(Xk, lk))
    except Exception:
        return None


def tune_dbscan(
    D: np.ndarray,
    X: np.ndarray,
    k_target: int,
    min_samples_options: list[int] | None = None,
) -> dict[str, Any]:
    n_features = X.shape[1]
    options = sorted(set((min_samples_options or []) + [max(2, n_features + 1), 4, 5, 6, 8, 10]))
    candidates: list[dict[str, Any]] = []
    for ms in options:
        if ms < 1 or ms >= len(D):
            continue
        eps0 = suggest_eps(D, ms)
        eps_values = sorted(
            {
                round(max(eps0 * factor, 1e-6), 4)
                for factor in (0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.8, 2.0)
            }
        )
        for eps in eps_values:
            labels = run_dbscan(D, eps, ms)["labels"]
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            noise = int((labels == -1).sum())
            if n_clusters < 1:
                continue
            if n_clusters != int(k_target):
                continue
            score = _sample_silhouette(X, labels)
            candidates.append(
                {
                    "MinPts": int(ms),
                    "Epsilon": float(eps),
                    "Clusters": int(n_clusters),
                    "Noise points": noise,
                    "Noise %": round(noise / max(len(labels), 1) * 100, 2),
                    "Silhouette (sample)": None if score is None else round(score, 4),
                }
            )
    df = pd.DataFrame(candidates)
    if df.empty:
        # fall back to the suggested eps for the standard MinPts = features + 1
        ms = max(2, n_features + 1)
        eps = suggest_eps(D, ms)
        return {
            "ok": False,
            "candidates": df,
            "eps": eps,
            "min_samples": ms,
            "message": (
                "No (MinPts, eps) pair produced exactly the requested number of clusters. "
                "The suggested eps from the k-distance elbow was used instead."
            ),
        }
    valid = df[df["Noise %"] <= 10].copy()
    pool = valid if not valid.empty else df.copy()
    pool["_score"] = pool["Silhouette (sample)"].fillna(-2)
    pool["_noise"] = pool["Noise points"]
    chosen = pool.sort_values(["_score", "_noise"], ascending=[False, True]).iloc[0]
    return {
        "ok": True,
        "candidates": df,
        "eps": float(chosen["Epsilon"]),
        "min_samples": int(chosen["MinPts"]),
        "message": (
            f"Selected MinPts = {int(chosen['MinPts'])} and eps = {float(chosen['Epsilon']):.4f} "
            f"({int(chosen['Clusters'])} clusters, {int(chosen['Noise points'])} noise points)."
        ),
    }


# ---------------------------------------------------------------------------
# Stability analysis (TP2 / TP3)
# ---------------------------------------------------------------------------
def stability_analysis(
    D: np.ndarray,
    X: np.ndarray,
    k: int,
    runs: int = 30,
    seed: int = 42,
    include_kmeans: bool = True,
    include_kmedoids: bool = True,
) -> dict[str, Any]:
    rows = []
    inertia_values: dict[str, list[float]] = {}
    if include_kmeans:
        inertia_values["K-Means"] = []
        sil, times, distances = [], [], []
        for run in range(int(runs)):
            t0 = time.perf_counter()
            fit = run_kmeans(X, int(k), seed=seed + run, n_init=3)
            elapsed = time.perf_counter() - t0
            labels = fit["labels"]
            centers = np.asarray(fit["centers"])[labels]
            total_distance = float(np.sqrt(((np.asarray(X) - centers) ** 2).sum(axis=1)).sum())
            inertia_values["K-Means"].append(float(fit["inertia"]))
            score = _sample_silhouette(X, labels)
            if score is not None:
                sil.append(score)
            times.append(elapsed)
            distances.append(total_distance)
        vals = np.asarray(inertia_values["K-Means"])
        rows.append(
            {
                "Method": "K-Means",
                "Inertia mean": float(vals.mean()),
                "Inertia std": float(vals.std()),
                "Inertia min": float(vals.min()),
                "Inertia max": float(vals.max()),
                "Silhouette mean": float(np.mean(sil)) if sil else None,
                "Silhouette std": float(np.std(sil)) if sil else None,
                "Sum of distances mean": float(np.mean(distances)) if distances else None,
                "Time per run (s)": float(np.mean(times)) if times else None,
            }
        )
    if include_kmedoids and D is not None:
        inertia_values["K-Medoids"] = []
        sil, times, distances = [], [], []
        for run in range(int(runs)):
            t0 = time.perf_counter()
            fit = run_kmedoids(D, int(k), seed=seed + run, n_init=1)
            elapsed = time.perf_counter() - t0
            labels = fit["labels"]
            inertia_values["K-Medoids"].append(float(fit["inertia"]))
            score = _sample_silhouette(X, labels)
            if score is not None:
                sil.append(score)
            times.append(elapsed)
            distances.append(float(fit["distance_cost"]))
        vals = np.asarray(inertia_values["K-Medoids"])
        rows.append(
            {
                "Method": "K-Medoids",
                "Inertia mean": float(vals.mean()),
                "Inertia std": float(vals.std()),
                "Inertia min": float(vals.min()),
                "Inertia max": float(vals.max()),
                "Silhouette mean": float(np.mean(sil)) if sil else None,
                "Silhouette std": float(np.std(sil)) if sil else None,
                "Sum of distances mean": float(np.mean(distances)) if distances else None,
                "Time per run (s)": float(np.mean(times)) if times else None,
            }
        )
    return {
        "runs": int(runs),
        "k": int(k),
        "table": pd.DataFrame(rows),
        "inertia": inertia_values,
        "silhouette_on_sample": True,
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    y_true: pd.Series | None = None,
    compute_silhouette: bool = True,
) -> dict[str, Any]:
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    keep = labels >= 0
    clustered = int(keep.sum())
    clusters = np.unique(labels[keep])
    n_clusters = int(len(clusters))
    sizes = {int(c): int((labels == c).sum()) for c in clusters}
    noise = int((~keep).sum())

    inertia = _sse(X, labels)
    separation = _separation(X, labels)
    sil_score = None
    sil_values = None
    if compute_silhouette and n_clusters >= 2 and clustered > n_clusters:
        try:
            if clustered > 5000:
                sil_score = float(silhouette_score(X[keep], labels[keep], sample_size=5000, random_state=42))
            else:
                sil_score = float(silhouette_score(X[keep], labels[keep]))
            if clustered <= 1800:
                values = np.full(len(labels), np.nan)
                values[keep] = silhouette_samples(X[keep], labels[keep])
                sil_values = values
        except Exception:
            sil_score = None

    external = {}
    n_external = 0
    if y_true is not None:
        y_series = pd.Series(np.asarray(y_true))
        valid = y_series.notna().to_numpy()
        if valid.sum() >= 2 and len(np.unique(y_series[valid])) >= 2:
            lab = labels[valid]
            truth = y_series[valid].astype(str).to_numpy()
            try:
                external["ARI"] = float(adjusted_rand_score(truth, lab))
                h, c, v = homogeneity_completeness_v_measure(truth, lab)
                external.update(
                    {"Homogeneity": float(h), "Completeness": float(c), "V-Measure": float(v)}
                )
                n_external = int(valid.sum())
            except Exception:
                external = {}

    return {
        "n_clusters": n_clusters,
        "sizes": sizes,
        "noise": noise,
        "clustered": clustered,
        "inertia": float(inertia),
        "inertia_per_point": float(inertia / clustered) if clustered else None,
        "separation": float(separation),
        "silhouette": sil_score,
        "silhouette_values": sil_values,
        "external": external,
        "n_external": n_external,
    }


def k_selection_curve(X: np.ndarray, k_values: list[int], seed: int = 42) -> pd.DataFrame:
    """Silhouette vs k used together with the elbow (TP2/TP3)."""
    rows = []
    for kk in k_values:
        if kk < 2 or kk >= len(X):
            continue
        try:
            fit = run_kmeans(X, kk, seed=seed, n_init=5)
            score = _sample_silhouette(X, fit["labels"])
            rows.append({"k": int(kk), "Silhouette": score, "Inertia": float(fit["inertia"])})
        except Exception:
            continue
    return pd.DataFrame(rows)


def recommend_clusterers(df: pd.DataFrame, features: list[str]) -> list[dict[str, Any]]:
    n = len(df)
    outlier_count = 0
    numeric, categorical = [], []
    for col in features:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric.append(col)
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(s) > 4:
                q1, q3 = s.quantile(0.25), s.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    outlier_count += int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        else:
            categorical.append(col)
    small = n <= 1500
    return [
        {
            "key": "kmeans",
            "recommended": bool(numeric),
            "priority": 95 if numeric else 30,
            "reason": "Partitional and fast; looks for compact, roughly spherical clusters. "
            "Choose k with the elbow curve and the silhouette (TP2/TP3). Scaling is recommended.",
        },
        {
            "key": "kmedoids",
            "recommended": bool(numeric),
            "priority": 92 if outlier_count > 0 else 84,
            "reason": "Medoids are real observations, which makes the result easier to interpret "
            "and more resistant to outliers than K-Means (TP2/TP3).",
        },
        {
            "key": "agnes",
            "recommended": bool(numeric and small),
            "priority": 88 if (numeric and small) else 42,
            "reason": "Agglomerative hierarchy; the dendrogram shows the merge order and the "
            "linkage can be single, complete or average (TP3).",
        },
        {
            "key": "diana",
            "recommended": bool(numeric and small),
            "priority": 86 if (numeric and small) else 40,
            "reason": "Divisive hierarchy; useful when a top-down split of heterogeneous groups "
            "is meaningful (TP3).",
        },
        {
            "key": "dbscan",
            "recommended": bool(numeric),
            "priority": 90 if numeric else 30,
            "reason": "Finds arbitrary-shaped clusters and isolates noise. Tune eps with the "
            "k-distance graph and MinPts around the number of features + 1 (TP3).",
        },
    ]


def run_clustering(
    df: pd.DataFrame,
    features: list[str],
    config: dict[str, Any],
    algorithms: list[str],
    params: dict[str, dict[str, Any]],
    ground_truth: str | None = None,
    seed: int = 42,
    compute_elbow: bool = True,
    stability_runs: int = 0,
) -> dict[str, Any]:
    if not algorithms:
        return {"ok": False, "error": "Select at least one clustering algorithm."}
    if len(features) < 1:
        return {"ok": False, "error": "Select at least one feature."}

    prep_result = prep.prepare_clustering(df, features, config, ground_truth=ground_truth)
    if not prep_result.get("ok"):
        return prep_result

    X = np.asarray(prep_result["X"], dtype=float)
    n = len(X)
    if n < 3:
        return {"ok": False, "error": "At least 3 usable observations are required for clustering."}
    y_true = prep_result["y_true"]

    needs_distance = any(a in ("kmedoids", "agnes", "diana", "dbscan") for a in algorithms)
    D = distance_matrix(X) if needs_distance else None
    results: dict[str, Any] = {}
    warnings_list = list(prep_result["warnings"])
    numeric_plot_features = [c for c in prep_result["numeric"] if c in prep_result["plot_df"].columns]
    if len(numeric_plot_features) < 2:
        warnings_list.append(
            "Fewer than two numerical features are available for 2D scatter plots. "
            "The clustering itself still uses all selected (encoded) features."
        )

    elbow = None
    k_selection = None
    if compute_elbow and "kmeans" in algorithms:
        k_values = list(range(1, min(10, max(2, n - 1)) + 1))
        inertias = []
        for kk in k_values:
            if kk >= n:
                break
            km = run_kmeans(X, kk, seed=seed, n_init=5)
            inertias.append(km["inertia"])
        elbow = {"k": k_values[: len(inertias)], "inertia": inertias}
        k_selection = k_selection_curve(X, list(range(2, min(9, n - 1) + 1)), seed=seed)

    for key in algorithms:
        algo_params = dict(params.get(key, {}))
        t0 = time.perf_counter()
        try:
            plot_centers = None
            medoid_df = None
            extra: dict[str, Any] = {}
            if key == "kmeans":
                k = int(algo_params.get("k", 3))
                if k < 1 or k > n:
                    raise ValueError(f"k must be between 1 and {n}.")
                fit = run_kmeans(X, k, seed=seed, n_init=int(algo_params.get("n_init", 10)))
                labels = fit["labels"]
                extra["centers_model"] = np.asarray(fit["centers"]).tolist()
                if numeric_plot_features:
                    rows = []
                    for cluster in sorted(set(labels)):
                        sub = prep_result["plot_df"].loc[labels == cluster, numeric_plot_features]
                        if len(sub):
                            means = sub.mean(numeric_only=True)
                            means.name = int(cluster)
                            rows.append(means)
                    if rows:
                        plot_centers = pd.DataFrame(rows)
            elif key == "kmedoids":
                k = int(algo_params.get("k", 3))
                if k < 1 or k > n:
                    raise ValueError(f"k must be between 1 and {n}.")
                fit = run_kmedoids(
                    D, k, seed=seed,
                    n_init=int(algo_params.get("n_init", 3)),
                    max_iter=int(algo_params.get("max_iter", 100)),
                )
                labels = fit["labels"]
                medoids = fit["medoids"]
                extra["medoids"] = [int(m) for m in medoids]
                extra["medoid_rows"] = [
                    int(prep_result["used_index"][m])
                    if isinstance(prep_result["used_index"][m], (int, np.integer))
                    else str(prep_result["used_index"][m])
                    for m in medoids
                ]
                extra["distance_cost"] = fit["distance_cost"]
                medoid_df = prep_result["plot_df"].iloc[medoids].copy()
                medoid_df.index = [prep_result["used_index"][m] for m in medoids]
            elif key == "agnes":
                k = int(algo_params.get("k", 3))
                linkage_method = str(algo_params.get("linkage", "average"))
                fit = _agnes_with_inertia(D, X, k, linkage_method)
                labels = fit["labels"]
                extra["linkage"] = fit["linkage"]
                extra["linkage_scores"] = fit.get("linkage_scores")
                extra["_Z"] = fit["Z"]
            elif key == "diana":
                k = int(algo_params.get("k", 3))
                fit = run_diana(D, k)
                labels = fit["labels"]
                extra["history"] = fit["history"]
            elif key == "dbscan":
                ms = int(algo_params.get("min_samples", X.shape[1] + 1))
                if algo_params.get("auto_tune", True):
                    tuned = tune_dbscan(D, X, int(algo_params.get("k", 3)), [ms])
                    extra["tuning"] = tuned
                    if tuned.get("ok") or tuned.get("eps"):
                        eps, ms = float(tuned["eps"]), int(tuned["min_samples"])
                    else:
                        eps = float(algo_params.get("eps", 0.5))
                else:
                    eps = float(algo_params.get("eps", 0.5))
                if eps <= 0:
                    raise ValueError("eps must be positive.")
                if ms < 1:
                    raise ValueError("min_samples must be at least 1.")
                fit = run_dbscan(D, eps, ms)
                labels = fit["labels"]
                extra["eps"] = float(eps)
                extra["min_samples"] = int(ms)
                extra["core_points"] = int(len(fit["core_sample_indices"]))
                try:
                    extra["suggested_eps"] = float(suggest_eps(D, ms))
                    curve = k_distance_curve(D, ms)
                    if len(curve) > 3000:
                        idx = np.linspace(0, len(curve) - 1, 3000).astype(int)
                        curve = curve[idx]
                    extra["k_distance"] = {"x": list(range(len(curve))), "y": [float(v) for v in curve]}
                except Exception:
                    pass
            else:
                raise ValueError(f"Unknown clustering algorithm: {key}")

            elapsed = time.perf_counter() - t0
            evaluation = evaluate_clustering(X, labels, y_true)
            results[key] = {
                "key": key,
                "name": CLUSTERERS[key]["name"],
                "params": _clean_params({**algo_params, **{k: v for k, v in extra.items() if not k.startswith("_")}}),
                "labels": np.asarray(labels).tolist(),
                "time": float(elapsed),
                "evaluation": evaluation,
                "centers_original": None if plot_centers is None else plot_centers.to_dict(orient="index"),
                "medoid_rows": extra.get("medoid_rows"),
                "medoid_positions": extra.get("medoids"),
                "linkage": extra.get("linkage"),
                "linkage_scores": extra.get("linkage_scores"),
                "history": extra.get("history"),
                "tuning": extra.get("tuning"),
                "eps": extra.get("eps"),
                "min_samples": extra.get("min_samples"),
                "core_points": extra.get("core_points"),
                "suggested_eps": extra.get("suggested_eps"),
                "k_distance": extra.get("k_distance"),
                "_plot_centers": plot_centers,
                "_medoid_df": medoid_df,
                "_Z": extra.get("_Z"),
            }
        except Exception as exc:
            results[key] = {
                "key": key,
                "name": CLUSTERERS[key]["name"],
                "error": f"{type(exc).__name__}: {exc}",
            }

    valid = {k: v for k, v in results.items() if "error" not in v}
    if not valid:
        return {
            "ok": False,
            "error": "No clustering method could run. " + " | ".join(
                f"{v['name']}: {v['error']}" for v in results.values()
            ),
        }

    rows = []
    for key, res in valid.items():
        ev = res["evaluation"]
        row = {
            "Algorithm key": key,
            "Model": res["name"],
            "Clusters": ev["n_clusters"],
            "Cluster sizes": str(ev["sizes"]),
            "Noise": ev["noise"],
            "Inertia": ev["inertia"],
            "Inertia / point": ev["inertia_per_point"],
            "Silhouette": ev["silhouette"],
            "Separation": ev["separation"],
            "Time (s)": res["time"],
        }
        if y_true is not None:
            row.update({
                "ARI": ev["external"].get("ARI"),
                "Homogeneity": ev["external"].get("Homogeneity"),
                "Completeness": ev["external"].get("Completeness"),
                "V-Measure": ev["external"].get("V-Measure"),
            })
        rows.append(row)
    comparison = pd.DataFrame(rows).set_index("Model", drop=True)

    stability = None
    if stability_runs and ("kmeans" in algorithms or "kmedoids" in algorithms):
        stab_k = int(
            params.get("kmeans", {}).get("k")
            or params.get("kmedoids", {}).get("k")
            or 3
        )
        try:
            stability = stability_analysis(
                D, X, stab_k, runs=int(stability_runs), seed=seed,
                include_kmeans="kmeans" in algorithms,
                include_kmedoids="kmedoids" in algorithms,
            )
        except Exception as exc:
            warnings_list.append(f"Stability analysis failed: {exc}")

    return {
        "ok": True,
        "task": "clustering",
        "features": prep_result["features"],
        "numeric_features": prep_result["numeric"],
        "categorical_features": prep_result["categorical"],
        "feature_names": prep_result["feature_names"],
        "results": results,
        "comparison": comparison,
        "preprocessing": prep_result,
        "plot_df": prep_result["plot_df"],
        "used_index": prep_result["used_index"],
        "ground_truth": prep_result["ground_truth"],
        "y_true": y_true,
        "elbow": elbow,
        "k_selection": k_selection,
        "stability": stability,
        "warnings": warnings_list,
        "config": dict(config),
        "seed": seed,
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
    }


def _clean_params(params: dict[str, Any]) -> dict[str, Any]:
    clean = {}
    for k, v in params.items():
        if isinstance(v, (np.integer,)):
            clean[k] = int(v)
        elif isinstance(v, (np.floating,)):
            clean[k] = float(v)
        elif isinstance(v, (np.bool_,)):
            clean[k] = bool(v)
        elif isinstance(v, dict):
            continue
        elif isinstance(v, (list, tuple)):
            continue
        else:
            clean[k] = v
    return clean

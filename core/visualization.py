"""Interactive Plotly charts and static Matplotlib charts used in reports.

Every function receives computed data.  No chart contains hard-coded values.
"""
from __future__ import annotations

import io
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = [
    "#7c5cff",
    "#22d3ee",
    "#34d399",
    "#fbbf24",
    "#fb7185",
    "#a78bfa",
    "#38bdf8",
    "#f472b6",
    "#a3e635",
    "#f97316",
    "#c084fc",
    "#2dd4bf",
]

GRID = "rgba(148,163,184,.12)"
TEXT = "#c7d2e8"
MUTED = "#93a1bd"


def _style(fig: go.Figure, title: str | None = None, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color=TEXT, size=12),
        title=dict(text=title, x=0.02, xanchor="left", font=dict(family="Space Grotesk", size=15, color="#eef2ff"))
        if title
        else None,
        height=height,
        margin=dict(l=48, r=24, t=58 if title else 24, b=48),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        hoverlabel=dict(bgcolor="#0f1522", bordercolor="rgba(124,92,255,.5)", font=dict(color="#e8ecf6")),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="rgba(148,163,184,.2)")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="rgba(148,163,184,.2)")
    return fig


def confusion_heatmap(cm: np.ndarray, labels: list[Any], title: str) -> go.Figure:
    cm = np.asarray(cm)
    text = cm.astype(int).astype(str)
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[str(v) for v in labels],
            y=[str(v) for v in labels],
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=14, color="#0b1020"),
            colorscale=[[0, "#0f1a2c"], [0.35, "#4338ca"], [0.7, "#7c5cff"], [1, "#22d3ee"]],
            showscale=True,
            colorbar=dict(title="Count", thickness=12, len=0.75),
            hovertemplate="Real: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Predicted class",
        yaxis_title="Real class",
        yaxis=dict(autorange="reversed"),
    )
    return _style(fig, title, height=430)


def metrics_comparison_bar(df: pd.DataFrame, metrics: list[str], title: str) -> go.Figure:
    fig = go.Figure()
    for i, metric in enumerate(metrics):
        if metric not in df.columns:
            continue
        fig.add_trace(
            go.Bar(
                name=metric,
                x=df.index.astype(str),
                y=df[metric],
                marker_color=PALETTE[i % len(PALETTE)],
                text=[f"{v:.3f}" for v in df[metric]],
                textposition="outside",
                hovertemplate=f"{metric}<br>%{{x}}: %{{y:.4f}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", xaxis_title="Algorithm")
    if len(df) and all(df[m].dropna().max() <= 1.05 for m in metrics if m in df.columns):
        fig.update_yaxes(range=[0, 1.08])
    return _style(fig, title, height=430)


def metric_line(df: pd.DataFrame, metric: str, title: str) -> go.Figure:
    fig = go.Figure()
    for i, col in enumerate(df.columns):
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col],
                mode="lines+markers",
                name=str(col),
                line=dict(color=PALETTE[i % len(PALETTE)], width=2),
                marker=dict(size=7),
                hovertemplate=f"{col}<br>%{{x}}: %{{y:.4f}}<extra></extra>",
            )
        )
    fig.update_layout(xaxis_title="Setting", yaxis_title=metric)
    return _style(fig, title, height=400)


def _cluster_color(label: Any, labels_present: list[Any]) -> str:
    if label == -1:
        return "#64748b"
    try:
        idx = labels_present.index(label)
    except ValueError:
        idx = 0
    return PALETTE[idx % len(PALETTE)]


def scatter_clusters(
    plot_df: pd.DataFrame,
    x: str,
    y: str,
    labels: np.ndarray,
    title: str,
    centers: pd.DataFrame | None = None,
    medoid_df: pd.DataFrame | None = None,
    axis_note: str = "",
) -> go.Figure:
    labels = np.asarray(labels)
    present = [v for v in pd.unique(labels) if v != -1]
    fig = go.Figure()
    for cluster in present:
        mask = labels == cluster
        sub = plot_df.loc[mask]
        fig.add_trace(
            go.Scatter(
                x=sub[x],
                y=sub[y],
                mode="markers",
                name=f"Cluster {cluster}",
                marker=dict(size=7, color=_cluster_color(cluster, present), opacity=0.82, line=dict(width=0)),
                customdata=np.asarray(sub.index),
                hovertemplate=f"{x}: %{{x}}<br>{y}: %{{y}}<br>Row: %{{customdata}}<extra>Cluster {cluster}</extra>",
            )
        )
    if (labels == -1).any():
        sub = plot_df.loc[labels == -1]
        fig.add_trace(
            go.Scatter(
                x=sub[x],
                y=sub[y],
                mode="markers",
                name="Noise (-1)",
                marker=dict(size=7, color="#64748b", symbol="x", opacity=0.75),
                customdata=np.asarray(sub.index),
                hovertemplate=f"{x}: %{{x}}<br>{y}: %{{y}}<br>Row: %{{customdata}}<extra>Noise</extra>",
            )
        )
    if centers is not None and len(centers):
        fig.add_trace(
            go.Scatter(
                x=centers[x],
                y=centers[y],
                mode="markers",
                name="Centroids",
                marker=dict(size=16, color="#fbbf24", symbol="diamond", line=dict(width=1, color="#1f2937")),
                hovertemplate=f"Centroid<br>{x}: %{{x:.3f}}<br>{y}: %{{y:.3f}}<extra></extra>",
            )
        )
    if medoid_df is not None and len(medoid_df):
        fig.add_trace(
            go.Scatter(
                x=medoid_df[x],
                y=medoid_df[y],
                mode="markers",
                name="Medoids",
                marker=dict(size=17, color="#fb7185", symbol="star", line=dict(width=1, color="#1f2937")),
                hovertemplate=f"Medoid (row %{{customdata}})<br>{x}: %{{x:.3f}}<br>{y}: %{{y:.3f}}<extra></extra>",
                customdata=np.asarray(medoid_df.index),
            )
        )
    fig.update_layout(xaxis_title=x, yaxis_title=y)
    if axis_note:
        fig.add_annotation(text=axis_note, xref="paper", yref="paper", x=0.99, y=0.01, showarrow=False,
                           font=dict(size=10, color=MUTED), xanchor="right")
    return _style(fig, title, height=480)


def scatter3d_clusters(
    plot_df: pd.DataFrame,
    x: str,
    y: str,
    z: str,
    labels: np.ndarray,
    title: str,
    axis_note: str = "",
) -> go.Figure:
    labels = np.asarray(labels)
    present = [v for v in pd.unique(labels) if v != -1]
    fig = go.Figure()
    for cluster in present:
        mask = labels == cluster
        sub = plot_df.loc[mask]
        fig.add_trace(
            go.Scatter3d(
                x=sub[x],
                y=sub[y],
                z=sub[z],
                mode="markers",
                name=f"Cluster {cluster}",
                marker=dict(size=3.5, color=_cluster_color(cluster, present), opacity=0.85),
                hovertemplate=f"{x}: %{{x}}<br>{y}: %{{y}}<br>{z}: %{{z}}<extra>Cluster {cluster}</extra>",
            )
        )
    if (labels == -1).any():
        sub = plot_df.loc[labels == -1]
        fig.add_trace(
            go.Scatter3d(
                x=sub[x], y=sub[y], z=sub[z], mode="markers", name="Noise (-1)",
                marker=dict(size=3.5, color="#64748b", symbol="x", opacity=0.7),
            )
        )
    fig.update_layout(
        scene=dict(
            xaxis_title=x, yaxis_title=y, zaxis_title=z,
            xaxis=dict(gridcolor=GRID, backgroundcolor="rgba(0,0,0,0)"),
            yaxis=dict(gridcolor=GRID, backgroundcolor="rgba(0,0,0,0)"),
            zaxis=dict(gridcolor=GRID, backgroundcolor="rgba(0,0,0,0)"),
        )
    )
    if axis_note:
        fig.add_annotation(text=axis_note, xref="paper", yref="paper", x=0.99, y=0.01, showarrow=False,
                           font=dict(size=10, color=MUTED), xanchor="right")
    return _style(fig, title, height=560)


def dendrogram_figure(linkage_matrix: np.ndarray, k: int, title: str) -> go.Figure:
    from scipy.cluster.hierarchy import dendrogram

    if linkage_matrix is None or len(linkage_matrix) == 0:
        return _style(go.Figure(), title)
    d = dendrogram(linkage_matrix, no_plot=True)
    xs: list[Any] = []
    ys: list[Any] = []
    for icoord, dcoord in zip(d["icoord"], d["dcoord"]):
        xs.extend(list(icoord) + [None])
        ys.extend(list(dcoord) + [None])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs, y=ys, mode="lines", line=dict(color="#7c5cff", width=1.4), hoverinfo="skip", name="Merges"
        )
    )
    if k and k > 1 and len(linkage_matrix) >= k:
        heights = sorted(linkage_matrix[:, 2], reverse=True)
        cut = (heights[k - 2] + heights[k - 1]) / 2
        fig.add_hline(
            y=cut,
            line=dict(color="#22d3ee", dash="dash", width=1.4),
            annotation_text=f"cut for k = {k}",
            annotation_position="top right",
            annotation_font=dict(color="#22d3ee", size=11),
        )
    fig.update_layout(xaxis=dict(showticklabels=False, title="Observations (dendrogram order)"), yaxis_title="Merge distance")
    return _style(fig, title, height=460)


def elbow_figure(k_values: list[int], inertias: list[float], title: str = "Elbow method (K-Means)") -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=k_values,
            y=inertias,
            mode="lines+markers",
            line=dict(color="#7c5cff", width=2.2),
            marker=dict(size=8, color="#22d3ee", line=dict(width=1, color="#0b1020")),
            hovertemplate="k = %{x}<br>Inertia = %{y:.2f}<extra></extra>",
        )
    )
    fig.update_layout(xaxis=dict(title="Number of clusters k", dtick=1), yaxis_title="Inertia (WCSS)")
    return _style(fig, title, height=400)


def silhouette_figure(
    silhouette_values: np.ndarray | None,
    labels: np.ndarray,
    score: float | None,
    title: str = "Silhouette plot",
    max_bars: int = 1500,
) -> go.Figure:
    labels = np.asarray(labels)
    if silhouette_values is None:
        # binned fallback for very large datasets
        return _style(
            go.Figure(
                go.Histogram(x=np.zeros(1), marker_color="#7c5cff", nbinsx=1)
            ).update_layout(xaxis_title="Silhouette value", yaxis_title="Frequency"),
            title,
        )
    sv = np.asarray(silhouette_values)
    keep = labels != -1
    sv = sv[keep]
    lb = labels[keep]
    present = list(pd.unique(lb))
    fig = go.Figure()
    y_cursor = 0
    for cluster in present:
        vals = np.sort(sv[lb == cluster])
        if len(vals) > max_bars:
            vals = np.sort(np.random.default_rng(0).choice(vals, max_bars, replace=False))
        fig.add_trace(
            go.Bar(
                x=vals,
                y=np.arange(y_cursor, y_cursor + len(vals)),
                orientation="h",
                marker_color=_cluster_color(cluster, present),
                name=f"Cluster {cluster}",
                hovertemplate="Silhouette = %{x:.4f}<extra></extra>",
            )
        )
        y_cursor += len(vals) + 6
    if score is not None:
        fig.add_vline(
            x=score,
            line=dict(color="#fbbf24", dash="dash", width=1.4),
            annotation_text=f"mean = {score:.3f}",
            annotation_position="top right",
            annotation_font=dict(color="#fbbf24", size=11),
        )
    fig.update_layout(xaxis_title="Silhouette coefficient", yaxis_title="Observations (grouped by cluster)", showlegend=False)
    return _style(fig, title, height=430)


def cluster_size_bar(labels: np.ndarray, title: str = "Cluster distribution") -> go.Figure:
    labels = np.asarray(labels)
    counts = pd.Series(labels).value_counts().sort_index()
    names = [("Noise (-1)" if v == -1 else f"Cluster {v}") for v in counts.index]
    colors = [_cluster_color(v, list(counts.index)) for v in counts.index]
    fig = go.Figure(
        go.Bar(
            x=names,
            y=counts.values,
            marker_color=colors,
            text=counts.values,
            textposition="outside",
            hovertemplate="%{x}<br>%{y} observations<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="", yaxis_title="Number of observations")
    return _style(fig, title, height=380)


def feature_histogram_by_cluster(
    plot_df: pd.DataFrame, feature: str, labels: np.ndarray, title: str | None = None
) -> go.Figure:
    labels = np.asarray(labels)
    present = [v for v in pd.unique(labels) if v != -1]
    fig = go.Figure()
    for cluster in present:
        sub = plot_df.loc[labels == cluster, feature]
        fig.add_trace(
            go.Histogram(
                x=sub,
                name=f"Cluster {cluster}",
                marker_color=_cluster_color(cluster, present),
                opacity=0.62,
                nbinsx=24,
            )
        )
    if (labels == -1).any():
        fig.add_trace(
            go.Histogram(
                x=plot_df.loc[labels == -1, feature],
                name="Noise (-1)",
                marker_color="#64748b",
                opacity=0.55,
                nbinsx=24,
            )
        )
    fig.update_layout(barmode="overlay", xaxis_title=feature, yaxis_title="Count")
    return _style(fig, title or f"Distribution of {feature} by cluster", height=400)


def correlation_heatmap(df: pd.DataFrame, title: str = "Correlation between numerical features") -> go.Figure:
    numeric = df.select_dtypes(include=[np.number])
    if numeric.shape[1] < 2:
        return _style(go.Figure(), title)
    corr = numeric.corr().round(3)
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=[str(c) for c in corr.columns],
            y=[str(c) for c in corr.index],
            colorscale=[[0, "#fb7185"], [0.5, "#0f1522"], [1, "#22d3ee"]],
            zmin=-1,
            zmax=1,
            text=corr.values,
            texttemplate="%{text:.2f}",
            textfont=dict(size=9),
            colorbar=dict(title="r", thickness=10),
            hovertemplate="%{y} / %{x}<br>r = %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(yaxis=dict(autorange="reversed"))
    return _style(fig, title, height=max(420, 26 * len(corr) + 160))


def distribution_figure(series: pd.Series, title: str) -> go.Figure:
    s = series.dropna()
    if pd.api.types.is_numeric_dtype(s):
        fig = go.Figure(go.Histogram(x=s, nbinsx=30, marker_color="#7c5cff", opacity=0.85))
        fig.update_layout(xaxis_title=str(series.name), yaxis_title="Count")
    else:
        counts = s.value_counts().head(20)
        fig = go.Figure(
            go.Bar(
                x=[str(v) for v in counts.index],
                y=counts.values,
                marker_color="#22d3ee",
                text=counts.values,
                textposition="outside",
            )
        )
        fig.update_layout(xaxis_title=str(series.name), yaxis_title="Count")
    return _style(fig, title, height=360)


def boxplot_figure(df: pd.DataFrame, numeric_cols: list[str], title: str = "Numerical feature distributions") -> go.Figure:
    cols = [c for c in numeric_cols if c in df.columns]
    if not cols:
        return _style(go.Figure(), title)
    fig = go.Figure()
    for i, col in enumerate(cols):
        fig.add_trace(go.Box(y=df[col].dropna(), name=col, marker_color=PALETTE[i % len(PALETTE)], boxpoints="outliers"))
    fig.update_layout(showlegend=False, yaxis_title="Value")
    return _style(fig, title, height=420)


def pairplot_figure(df: pd.DataFrame, cols: list[str], color_col: str | None, title: str) -> go.Figure:
    cols = [c for c in cols if c in df.columns][:5]
    if len(cols) < 2:
        return _style(go.Figure(), title)
    fig = px.scatter_matrix(
        df,
        dimensions=cols,
        color=color_col if color_col in df.columns else None,
        color_discrete_sequence=PALETTE,
        opacity=0.7,
    )
    fig.update_traces(diagonal_visible=False, marker=dict(size=4))
    return _style(fig, title, height=620)


def class_distribution_figure(counts: pd.DataFrame, title: str = "Target distribution") -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=counts["Class"].astype(str),
            y=counts["Count"],
            marker_color=[PALETTE[i % len(PALETTE)] for i in range(len(counts))],
            text=[f"{c} ({p:.1f}%)" for c, p in zip(counts["Count"], counts["Percentage"])],
            textposition="outside",
            hovertemplate="%{x}<br>%{y} observations<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Class", yaxis_title="Count")
    return _style(fig, title, height=380)


def inertia_method_comparison(comparison: pd.DataFrame, title: str = "Inertia per clustered point") -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=comparison.index.astype(str),
            y=comparison["Inertia / point"],
            marker_color=[PALETTE[i % len(PALETTE)] for i in range(len(comparison))],
            text=[f"{v:.3f}" for v in comparison["Inertia / point"]],
            textposition="outside",
            hovertemplate="%{x}<br>%{y:.4f}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Method", yaxis_title="Inertia / clustered point")
    return _style(fig, title, height=400)


# ---------------------------------------------------------------------------
# Static charts (PNG bytes) used in the PDF report
# ---------------------------------------------------------------------------

def _fig_to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="#0b1020", edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def static_confusion_matrices(results: list[dict[str, Any]], labels: list[Any]) -> bytes | None:
    if not results:
        return None
    n = len(results)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 3.9 * rows), facecolor="#0b1020")
    axes = np.atleast_1d(axes).ravel()
    for ax, res in zip(axes, results):
        cm = np.asarray(res.get("confusion") if res.get("confusion") is not None else res.get("metrics", {}).get("confusion", []))
        ax.imshow(cm, cmap="magma")
        ax.set_facecolor("#0b1020")
        ax.set_title(res["name"], color="#e8ecf6", fontsize=10)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels([str(v) for v in labels], color="#c7d2e8", fontsize=7, rotation=30, ha="right")
        ax.set_yticklabels([str(v) for v in labels], color="#c7d2e8", fontsize=7)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="#ffffff" if cm[i, j] < cm.max() * 0.6 else "#111827", fontsize=10)
        ax.set_xlabel("Predicted", color="#93a1bd", fontsize=8)
        ax.set_ylabel("Real", color="#93a1bd", fontsize=8)
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    return _fig_to_png(fig)


def static_metric_bar(comparison: pd.DataFrame, metrics: list[str], title: str = "Metric comparison") -> bytes:
    fig, ax = plt.subplots(figsize=(8.6, 4.2), facecolor="#0b1020")
    ax.set_facecolor("#0b1020")
    comparison[metrics].plot(kind="bar", ax=ax, color=PALETTE[: len(metrics)], rot=18)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score", color="#c7d2e8")
    ax.set_title(title, color="#e8ecf6")
    ax.tick_params(colors="#c7d2e8", labelsize=8)
    ax.grid(axis="y", color="#334155", alpha=0.4)
    ax.legend(facecolor="#0b1020", edgecolor="#334155", labelcolor="#c7d2e8", fontsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    return _fig_to_png(fig)


def static_scatter(
    plot_df: pd.DataFrame,
    labels: np.ndarray,
    x: str,
    y: str,
    title: str,
    centers: pd.DataFrame | None = None,
    medoid_df: pd.DataFrame | None = None,
) -> bytes | None:
    if x not in plot_df.columns or y not in plot_df.columns:
        return None
    labels = np.asarray(labels)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor="#0b1020")
    ax.set_facecolor("#0b1020")
    present = [v for v in pd.unique(labels) if v != -1]
    for cluster in present:
        sub = plot_df.loc[labels == cluster]
        ax.scatter(sub[x], sub[y], s=22, alpha=0.8, color=_cluster_color(cluster, present), label=f"Cluster {cluster}")
    if (labels == -1).any():
        sub = plot_df.loc[labels == -1]
        ax.scatter(sub[x], sub[y], s=20, alpha=0.6, color="#64748b", marker="x", label="Noise")
    if centers is not None and len(centers):
        ax.scatter(centers[x], centers[y], s=170, color="#fbbf24", marker="D", edgecolor="#111827", label="Centroids")
    if medoid_df is not None and len(medoid_df):
        ax.scatter(medoid_df[x], medoid_df[y], s=210, color="#fb7185", marker="*", edgecolor="#111827", label="Medoids")
    ax.set_xlabel(x, color="#c7d2e8")
    ax.set_ylabel(y, color="#c7d2e8")
    ax.set_title(title, color="#e8ecf6")
    ax.tick_params(colors="#c7d2e8", labelsize=8)
    ax.grid(color="#334155", alpha=0.3)
    legend = ax.legend(facecolor="#0b1020", edgecolor="#334155", fontsize=7, loc="best")
    for text in legend.get_texts():
        text.set_color("#c7d2e8")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    return _fig_to_png(fig)


def static_elbow(k_values: list[int], inertias: list[float]) -> bytes:
    fig, ax = plt.subplots(figsize=(7.2, 3.9), facecolor="#0b1020")
    ax.set_facecolor("#0b1020")
    ax.plot(k_values, inertias, marker="o", color="#7c5cff", markerfacecolor="#22d3ee")
    ax.set_xlabel("Number of clusters k", color="#c7d2e8")
    ax.set_ylabel("Inertia (WCSS)", color="#c7d2e8")
    ax.set_title("Elbow method (K-Means)", color="#e8ecf6")
    ax.tick_params(colors="#c7d2e8")
    ax.grid(color="#334155", alpha=0.35)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    return _fig_to_png(fig)


def static_dendrogram(linkage_matrix: np.ndarray, k: int, title: str) -> bytes:
    from scipy.cluster.hierarchy import dendrogram

    fig, ax = plt.subplots(figsize=(8.2, 4.2), facecolor="#0b1020")
    ax.set_facecolor("#0b1020")
    dendrogram(linkage_matrix, no_labels=True, ax=ax, color_threshold=0)
    if k > 1 and len(linkage_matrix) >= k:
        heights = sorted(linkage_matrix[:, 2], reverse=True)
        cut = (heights[k - 2] + heights[k - 1]) / 2
        ax.axhline(cut, color="#22d3ee", linestyle="--", linewidth=1.2)
    ax.set_title(title, color="#e8ecf6")
    ax.set_ylabel("Merge distance", color="#c7d2e8")
    ax.tick_params(colors="#c7d2e8", labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    return _fig_to_png(fig)


def static_silhouette(labels: np.ndarray, values: np.ndarray | None, score: float | None) -> bytes | None:
    if values is None:
        return None
    labels = np.asarray(labels)
    values = np.asarray(values)
    keep = labels != -1
    labels, values = labels[keep], values[keep]
    fig, ax = plt.subplots(figsize=(8.2, 4.0), facecolor="#0b1020")
    ax.set_facecolor("#0b1020")
    present = list(pd.unique(labels))
    y = 0
    for cluster in present:
        vals = np.sort(values[labels == cluster])
        ax.barh(range(y, y + len(vals)), vals, color=_cluster_color(cluster, present), height=1.0, label=f"Cluster {cluster}")
        y += len(vals) + 4
    if score is not None:
        ax.axvline(score, color="#fbbf24", linestyle="--", linewidth=1.2)
    ax.set_title("Silhouette plot", color="#e8ecf6")
    ax.set_xlabel("Silhouette coefficient", color="#c7d2e8")
    ax.set_yticks([])
    ax.tick_params(colors="#c7d2e8")
    legend = ax.legend(facecolor="#0b1020", edgecolor="#334155", fontsize=7)
    for text in legend.get_texts():
        text.set_color("#c7d2e8")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    return _fig_to_png(fig)


def static_cluster_sizes(labels: np.ndarray) -> bytes:
    counts = pd.Series(np.asarray(labels)).value_counts().sort_index()
    names = [("Noise" if v == -1 else f"C{v}") for v in counts.index]
    colors = [_cluster_color(v, list(counts.index)) for v in counts.index]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), facecolor="#0b1020")
    ax.set_facecolor("#0b1020")
    ax.bar(names, counts.values, color=colors)
    ax.set_title("Cluster distribution", color="#e8ecf6")
    ax.tick_params(colors="#c7d2e8")
    ax.grid(axis="y", color="#334155", alpha=0.35)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    return _fig_to_png(fig)


def tree_to_png(model, feature_names: list[str], class_names: list[str], title: str) -> bytes:
    from sklearn.tree import plot_tree

    depth = max(1, model.get_depth())
    fig, ax = plt.subplots(figsize=(max(10, depth * 2.1), max(6, depth * 1.35)), facecolor="#0b1020")
    ax.set_facecolor("#0b1020")
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=[str(c) for c in class_names],
        filled=True,
        rounded=True,
        fontsize=8,
        impurity=True,
        proportion=False,
        ax=ax,
    )
    ax.set_title(title, color="#e8ecf6", fontsize=14)
    fig.tight_layout()
    return _fig_to_png(fig)


def box_by_target(df: pd.DataFrame, feature: str, target: str, title: str | None = None) -> go.Figure:
    fig = go.Figure()
    classes = [c for c in pd.unique(df[target].dropna())]
    for i, cls in enumerate(classes[:12]):
        sub = df.loc[df[target] == cls, feature].dropna()
        fig.add_trace(
            go.Box(
                y=sub,
                name=str(cls),
                marker_color=PALETTE[i % len(PALETTE)],
                boxpoints="outliers",
                hovertemplate=f"{target} = {cls}<br>{feature}: %{{y}}<extra></extra>",
            )
        )
    fig.update_layout(showlegend=False, yaxis_title=feature, xaxis_title=target)
    return _style(fig, title or f"{feature} by {target}", height=420)


def scatter_target(df: pd.DataFrame, x: str, y: str, target: str | None, title: str) -> go.Figure:
    color = target if target and target in df.columns else None
    fig = px.scatter(
        df,
        x=x,
        y=y,
        color=color,
        color_discrete_sequence=PALETTE,
        opacity=0.78,
    )
    fig.update_traces(marker=dict(size=7))
    fig.update_layout(xaxis_title=x, yaxis_title=y)
    return _style(fig, title, height=470)


def missing_bar(profile: pd.DataFrame, title: str = "Missing values by column") -> go.Figure:
    view = profile[profile["Missing"] > 0].sort_values("Missing", ascending=True)
    if view.empty:
        return _style(go.Figure(), title)
    fig = go.Figure(
        go.Bar(
            x=view["Missing"],
            y=view["Column"],
            orientation="h",
            marker_color="#fb7185",
            text=view["Missing"],
            textposition="outside",
            hovertemplate="%{y}: %{x} missing<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Missing values", yaxis_title="")
    return _style(fig, title, height=max(320, 24 * len(view) + 130))


def cv_metrics_figure(rows: list[dict[str, Any]], metrics: list[str], title: str = "Cross-validation (mean ± std)") -> go.Figure:
    fig = go.Figure()
    for i, row in enumerate(rows):
        means = [row["cv"][m]["mean"] if m in row["cv"] and row["cv"][m].get("mean") is not None else 0 for m in metrics]
        stds = [row["cv"][m]["std"] if m in row["cv"] and row["cv"][m].get("std") is not None else 0 for m in metrics]
        fig.add_trace(
            go.Bar(
                name=row["name"],
                x=metrics,
                y=means,
                error_y=dict(type="data", array=stds, visible=True, color="#93a1bd"),
                marker_color=PALETTE[i % len(PALETTE)],
                text=[f"{v:.3f}" for v in means],
                textposition="outside",
                hovertemplate="%{x}: %{y:.4f}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.1]), yaxis_title="Score")
    return _style(fig, title, height=440)


def k_distance_figure(x: list, y: list, eps: float | None = None, title: str = "Sorted k-distance graph") -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            line=dict(color="#22d3ee", width=1.8),
            hovertemplate="Point %{x}<br>Distance %{y:.4f}<extra></extra>",
        )
    )
    if eps is not None:
        fig.add_hline(
            y=eps,
            line=dict(color="#fbbf24", dash="dash", width=1.4),
            annotation_text=f"eps = {eps:.4f}",
            annotation_position="top right",
            annotation_font=dict(color="#fbbf24", size=11),
        )
    fig.update_layout(xaxis_title="Points sorted by distance", yaxis_title="Distance to the k-th neighbour")
    return _style(fig, title, height=420)


def knn_curve_figure(curve: pd.DataFrame, title: str = "K-NN metrics vs k") -> go.Figure:
    fig = go.Figure()
    for i, metric in enumerate(["Precision", "Recall", "F1-score", "Accuracy"]):
        if metric not in curve.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=curve.index,
                y=curve[metric],
                mode="lines+markers",
                name=metric,
                line=dict(color=PALETTE[i % len(PALETTE)], width=2),
                marker=dict(size=7),
                hovertemplate=f"k = %{{x}}<br>{metric} = %{{y:.4f}}<extra></extra>",
            )
        )
    if "Precision" in curve.columns and len(curve):
        best_k = int(curve["Precision"].idxmax())
        fig.add_vline(
            x=best_k,
            line=dict(color="#fbbf24", dash="dash", width=1.2),
            annotation_text=f"best precision at k = {best_k}",
            annotation_position="top right",
            annotation_font=dict(color="#fbbf24", size=10),
        )
    fig.update_layout(xaxis=dict(title="k (number of neighbours)", dtick=1), yaxis=dict(title="Score", range=[0, 1.05]))
    return _style(fig, title, height=420)


def stability_hist(inertia: dict[str, list[float]], k: int, title: str = "Inertia over repeated runs") -> go.Figure:
    fig = go.Figure()
    for i, (name, values) in enumerate(inertia.items()):
        if not values:
            continue
        fig.add_trace(
            go.Histogram(
                x=values,
                name=name,
                opacity=0.62,
                marker_color=PALETTE[i % len(PALETTE)],
                nbinsx=15,
                hovertemplate=f"{name}<br>Inertia %{{x:.2f}}<br>Runs %{{y}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="overlay", xaxis_title="Inertia (SSE)", yaxis_title="Number of runs")
    return _style(fig, title, height=420)


def static_knn_curve(curve: pd.DataFrame) -> bytes:
    fig, ax = plt.subplots(figsize=(7.6, 3.8), facecolor="#0b1020")
    ax.set_facecolor("#0b1020")
    for i, metric in enumerate(["Precision", "Recall", "F1-score", "Accuracy"]):
        if metric in curve.columns:
            ax.plot(curve.index, curve[metric], marker="o", label=metric, color=PALETTE[i % len(PALETTE)])
    if "Precision" in curve.columns and len(curve):
        ax.axvline(int(curve["Precision"].idxmax()), color="#fbbf24", linestyle="--", linewidth=1.1)
    ax.set_xlabel("k (number of neighbours)", color="#c7d2e8")
    ax.set_ylabel("Score", color="#c7d2e8")
    ax.set_title("K-NN metrics vs k", color="#e8ecf6")
    ax.set_xticks(list(curve.index))
    ax.tick_params(colors="#c7d2e8")
    ax.grid(color="#334155", alpha=0.35)
    legend = ax.legend(facecolor="#0b1020", edgecolor="#334155", fontsize=7)
    for text in legend.get_texts():
        text.set_color("#c7d2e8")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    return _fig_to_png(fig)


def static_stability_hist(inertia: dict[str, list[float]], k: int) -> bytes:
    fig, ax = plt.subplots(figsize=(7.6, 3.8), facecolor="#0b1020")
    ax.set_facecolor("#0b1020")
    for i, (name, values) in enumerate(inertia.items()):
        if values:
            ax.hist(values, bins=15, alpha=0.6, label=name, color=PALETTE[i % len(PALETTE)])
    ax.set_xlabel("Inertia (SSE)", color="#c7d2e8")
    ax.set_ylabel("Number of runs", color="#c7d2e8")
    ax.set_title(f"Inertia over repeated runs (k = {k})", color="#e8ecf6")
    ax.tick_params(colors="#c7d2e8")
    ax.grid(color="#334155", alpha=0.3)
    legend = ax.legend(facecolor="#0b1020", edgecolor="#334155", fontsize=7)
    for text in legend.get_texts():
        text.set_color("#c7d2e8")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    return _fig_to_png(fig)


def silhouette_vs_k_figure(df: pd.DataFrame, chosen_k: int | None = None, title: str = "Silhouette vs k (K-Means)") -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=df["k"],
            y=df["Silhouette"],
            mode="lines+markers",
            line=dict(color="#34d399", width=2.2),
            marker=dict(size=8, color="#22d3ee", line=dict(width=1, color="#0b1020")),
            hovertemplate="k = %{x}<br>Silhouette = %{y:.4f}<extra></extra>",
        )
    )
    if chosen_k is not None:
        fig.add_vline(
            x=chosen_k,
            line=dict(color="#fbbf24", dash="dash", width=1.2),
            annotation_text=f"chosen k = {chosen_k}",
            annotation_position="top right",
            annotation_font=dict(color="#fbbf24", size=10),
        )
    fig.update_layout(xaxis=dict(title="Number of clusters k", dtick=1), yaxis_title="Mean silhouette")
    return _style(fig, title, height=400)


def static_silhouette_vs_k(df: pd.DataFrame) -> bytes:
    fig, ax = plt.subplots(figsize=(7.2, 3.8), facecolor="#0b1020")
    ax.set_facecolor("#0b1020")
    ax.plot(df["k"], df["Silhouette"], marker="o", color="#34d399", markerfacecolor="#22d3ee")
    ax.set_xlabel("Number of clusters k", color="#c7d2e8")
    ax.set_ylabel("Mean silhouette", color="#c7d2e8")
    ax.set_title("Silhouette vs k (K-Means)", color="#e8ecf6")
    ax.tick_params(colors="#c7d2e8")
    ax.grid(color="#334155", alpha=0.35)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    return _fig_to_png(fig)

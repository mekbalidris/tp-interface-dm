"""Export experiment artifacts: CSV, JSON and a structured dark PDF report."""
from __future__ import annotations

import html
import io
import json
import re
from typing import Any

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from . import interpretation, visualization as viz


# ---------------------------------------------------------------------------
# Compact history and serialisation
# ---------------------------------------------------------------------------
def compact_experiment(exp: dict[str, Any]) -> dict[str, Any]:
    """Shallow copy safe to keep in session history (drops fitted transformers)."""
    out = dict(exp)
    prep = exp.get("preprocessing")
    if isinstance(prep, dict):
        prep_copy = dict(prep)
        prep_copy.pop("transformer", None)
        out["preprocessing"] = prep_copy
    results = {}
    for key, res in exp.get("results", {}).items():
        r = dict(res)
        for heavy in ("_plot_centers", "_medoid_df"):
            r.pop(heavy, None)
        results[key] = r
    out["results"] = results
    out.pop("_figures_for_export", None)
    return out


def _json_default(value: Any):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, bytes):
        return None
    return str(value)


def metrics_json(exp: dict[str, Any]) -> bytes:
    payload = {
        "project": "Data Mining Studio",
        "task": exp.get("task"),
        "dataset": exp.get("dataset", {}),
        "target": exp.get("target"),
        "features": exp.get("features"),
        "config": exp.get("config"),
        "split": exp.get("split"),
        "timestamp": exp.get("timestamp"),
        "comparison": exp.get("comparison").reset_index().to_dict(orient="records")
        if isinstance(exp.get("comparison"), pd.DataFrame)
        else None,
        "results": {},
    }
    for key, res in exp.get("results", {}).items():
        item = {
            "name": res.get("name"),
            "error": res.get("error"),
            "params": res.get("params"),
            "metrics": res.get("metrics"),
            "cv": res.get("cv"),
            "time": res.get("time"),
            "details": res.get("details"),
        }
        if exp.get("task") == "clustering":
            item["evaluation"] = {
                k: v
                for k, v in res.get("evaluation", {}).items()
                if k != "silhouette_values"
            }
        payload["results"][key] = item
    return json.dumps(payload, indent=2, default=_json_default, ensure_ascii=False).encode("utf-8")


def comparison_csv(exp: dict[str, Any]) -> bytes:
    df = exp.get("comparison")
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame()
    return df.reset_index().to_csv(index=False).encode("utf-8")


def predictions_csv(exp: dict[str, Any]) -> bytes | None:
    if exp.get("task") != "classification":
        return None
    results = {k: v for k, v in exp.get("results", {}).items() if "error" not in v}
    if not results:
        return None
    first = next(iter(results.values()))
    base = pd.DataFrame({"Row": first["test_index"], "Real": first["y_test"]})
    for res in results.values():
        base[f"Predicted ({res['short']})"] = res["predictions"]
        base[f"Correct ({res['short']})"] = [
            str(a) == str(b) for a, b in zip(base["Real"], res["predictions"])
        ]
    return base.to_csv(index=False).encode("utf-8")


def assignments_csv(exp: dict[str, Any]) -> bytes | None:
    if exp.get("task") != "clustering":
        return None
    results = {k: v for k, v in exp.get("results", {}).items() if "error" not in v}
    if not results:
        return None
    used = exp.get("used_index", [])
    df = pd.DataFrame({"Row": used})
    for res in results.values():
        df[f"Cluster ({res['name']})"] = res["labels"]
    return df.to_csv(index=False).encode("utf-8")


def processed_dataset_csv(exp: dict[str, Any]) -> bytes | None:
    prep = exp.get("preprocessing") or {}
    if not isinstance(prep, dict):
        return None
    if exp.get("task") == "classification":
        X_train, X_test = prep.get("X_train"), prep.get("X_test")
        y_train, y_test = prep.get("y_train"), prep.get("y_test")
        if X_train is None or X_test is None:
            return None
        target = exp.get("target", "target")
        train = X_train.copy()
        train[target] = np.asarray(y_train)
        train["_split"] = "train"
        test = X_test.copy()
        test[target] = np.asarray(y_test)
        test["_split"] = "test"
        return pd.concat([train, test], axis=0).to_csv(index=True).encode("utf-8")
    X = prep.get("X")
    if isinstance(X, pd.DataFrame):
        return X.to_csv(index=True).encode("utf-8")
    return None


def figures_html(exp: dict[str, Any], figures: list[tuple[str, Any]]) -> bytes:
    """Bundle Plotly figures into one standalone interactive HTML file."""
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>Data Mining Studio - charts</title>",
        "<style>body{background:#080b12;color:#e8ecf6;font-family:Inter,system-ui,sans-serif;padding:24px}"
        "h2{font-family:Space Grotesk,sans-serif;margin-top:34px}hr{border-color:#334155}</style>",
        "</head><body>",
        f"<h1>Data Mining Studio - {html.escape(str(exp.get('task','experiment')).title())} charts</h1>",
    ]
    for title, fig in figures:
        try:
            parts.append(f"<h2>{html.escape(title)}</h2>")
            parts.append(fig.to_html(full_html=False, include_plotlyjs="cdn"))
            parts.append("<hr/>")
        except Exception:
            continue
    parts.append("</body></html>")
    return "".join(parts).encode("utf-8")


# ---------------------------------------------------------------------------
# PDF report
# ---------------------------------------------------------------------------
def _inline(text: str) -> str:
    text = html.escape(str(text))
    for source, target in (
        ("≈", "~"), ("→", "->"), ("−", "-"), ("≤", "<="), ("≥", ">="),
        ("≠", "!="), ("…", "..."), ("•", "-"), ("¥", "Y"),
    ):
        text = text.replace(source, target)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r'<font name="Courier" color="#c9bfff">\1</font>', text)
    return text


def _md_to_story(md: str, styles: dict[str, ParagraphStyle]) -> list:
    story: list = []
    for raw in md.splitlines():
        line = raw.rstrip()
        if not line.strip():
            story.append(Spacer(1, 0.12 * cm))
            continue
        if line.startswith("#### "):
            story.append(Paragraph(_inline(line[5:]), styles["h3"]))
        elif line.startswith("### "):
            story.append(Paragraph(_inline(line[4:]), styles["h2"]))
        elif line.startswith("## "):
            story.append(Paragraph(_inline(line[3:]), styles["h2"]))
        elif line.startswith("- "):
            story.append(Paragraph(_inline(line[2:]), styles["bullet"], bulletText="•"))
        else:
            story.append(Paragraph(_inline(line), styles["body"]))
    return story


def _table(df: pd.DataFrame, max_rows: int = 60) -> Table:
    view = df.head(max_rows).copy()
    data = [["" if pd.isna(c) else str(c) for c in view.columns]]
    for _, row in view.iterrows():
        row_data = []
        for c in view.columns:
            v = row[c]
            if pd.isna(v):
                row_data.append("")
            elif isinstance(v, float):
                row_data.append(f"{v:.4f}")
            else:
                row_data.append(str(v))
        data.append(row_data)
    t = Table(data, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a2340")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#e8ecf6")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.4),
                ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#c7d2e8")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#334155")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#0f1522"), colors.HexColor("#111a2b")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return t


def _image(png: bytes, max_width: float = 16.4 * cm) -> Image:
    try:
        from PIL import Image as PILImage

        with PILImage.open(io.BytesIO(png)) as im:
            w, h = im.size
        width = max_width
        height = width * h / max(w, 1)
        if height > 20 * cm:
            height = 20 * cm
            width = height * w / max(h, 1)
        return Image(io.BytesIO(png), width=width, height=height)
    except Exception:
        return Image(io.BytesIO(png), width=max_width, height=max_width * 0.55)


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "DMSTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=23,
            leading=27, textColor=colors.HexColor("#f4f7ff"), spaceAfter=8,
        ),
        "subtitle": ParagraphStyle(
            "DMSSubtitle", parent=base["Normal"], fontName="Helvetica", fontSize=10,
            leading=15, textColor=colors.HexColor("#93a1bd"), spaceAfter=10,
        ),
        "h2": ParagraphStyle(
            "DMSH2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=14,
            leading=18, textColor=colors.HexColor("#a78bfa"), spaceBefore=12, spaceAfter=6,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "DMSH3", parent=base["Heading3"], fontName="Helvetica-Bold", fontSize=11,
            leading=14, textColor=colors.HexColor("#67e8f9"), spaceBefore=9, spaceAfter=4,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "DMSBody", parent=base["Normal"], fontName="Helvetica", fontSize=9,
            leading=13.5, textColor=colors.HexColor("#c7d2e8"), spaceAfter=4,
        ),
        "bullet": ParagraphStyle(
            "DMSBullet", parent=base["Normal"], fontName="Helvetica", fontSize=9,
            leading=13.5, textColor=colors.HexColor("#c7d2e8"), leftIndent=13,
            bulletIndent=3, spaceAfter=3,
        ),
        "small": ParagraphStyle(
            "DMSSmall", parent=base["Normal"], fontName="Helvetica", fontSize=7.5,
            leading=10, textColor=colors.HexColor("#93a1bd"),
        ),
    }


def _decorate_page(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(colors.HexColor("#0b1020"))
    canvas.rect(0, 0, A4[0], A4[1], stroke=0, fill=1)
    canvas.setStrokeColor(colors.HexColor("#26324a"))
    canvas.setLineWidth(0.5)
    canvas.line(1.5 * cm, A4[1] - 1.15 * cm, A4[0] - 1.5 * cm, A4[1] - 1.15 * cm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(1.5 * cm, A4[1] - 0.95 * cm, "DATA MINING STUDIO  /  Academic Analytics Platform")
    canvas.drawRightString(A4[0] - 1.5 * cm, 1.05 * cm, f"Page {doc.page}")
    canvas.restoreState()


def _algo_table(exp: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for key, res in exp.get("results", {}).items():
        params = res.get("params") or {}
        param_text = ", ".join(f"{k}={v}" for k, v in params.items() if v is not None) or "-"
        rows.append(
            {
                "Algorithm": res.get("name", key),
                "Parameters": param_text,
                "Status": "error" if res.get("error") else "ok",
                "Time (s)": None if res.get("error") else round(float(res.get("time", 0)), 4),
            }
        )
    return pd.DataFrame(rows)


def _preprocessing_table(exp: dict[str, Any]) -> pd.DataFrame:
    cfg = exp.get("config") or {}
    return pd.DataFrame(
        {
            "Operation": [
                "Missing values",
                "Categorical encoding",
                "Scaling",
                "Outliers",
                "Duplicates",
                "Feature selection",
            ],
            "Setting": [
                cfg.get("missing_strategy", "-"),
                cfg.get("categorical_encoding", "-"),
                cfg.get("scaling", "-"),
                cfg.get("outlier_action", "-"),
                "remove" if cfg.get("drop_duplicates", True) else "keep",
                f"{len(exp.get('features', []))} feature(s)",
            ],
        }
    )


def build_pdf_report(exp: dict[str, Any]) -> bytes:
    styles = _styles()
    story: list = []
    dataset = exp.get("dataset") or {}
    task = exp.get("task", "experiment")
    title = f"{str(task).title()} report"
    story.append(Paragraph("DATA MINING STUDIO", styles["subtitle"]))
    story.append(Paragraph(_inline(title), styles["title"]))
    story.append(
        Paragraph(
            f"Dataset: <b>{html.escape(str(dataset.get('display', dataset.get('key', 'unknown'))))}</b>"
            f" &nbsp;·&nbsp; Generated: {html.escape(str(exp.get('timestamp', '')))}"
            f" &nbsp;·&nbsp; Task: {html.escape(str(task))}",
            styles["subtitle"],
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("1. Dataset description", styles["h2"]))
    desc_rows = {
        "Name": dataset.get("display", dataset.get("key", "unknown")),
        "Source": dataset.get("source", "Professor dataset"),
        "Rows": dataset.get("rows", "-"),
        "Columns": dataset.get("cols", "-"),
        "Target": exp.get("target", "-"),
        "Features used": ", ".join(exp.get("features", [])) or "-",
        "Ground truth (evaluation only)": exp.get("ground_truth") or "not used",
    }
    story.append(_table(pd.DataFrame({"Property": list(desc_rows), "Value": list(desc_rows.values())})))
    if dataset.get("description"):
        story.append(Spacer(1, 0.15 * cm))
        story.append(Paragraph(_inline(dataset["description"]), styles["body"]))

    story.append(Paragraph("2. Preprocessing", styles["h2"]))
    story.append(_table(_preprocessing_table(exp)))
    log = (exp.get("preprocessing") or {}).get("log") or []
    if log:
        story.append(Spacer(1, 0.12 * cm))
        for line in log:
            story.append(Paragraph(_inline(line), styles["bullet"], bulletText="•"))

    story.append(Paragraph("3. Algorithms and parameters", styles["h2"]))
    story.append(_table(_algo_table(exp)))

    story.append(Paragraph("4. Evaluation metrics", styles["h2"]))
    comparison = exp.get("comparison")
    if isinstance(comparison, pd.DataFrame) and not comparison.empty:
        story.append(_table(comparison.reset_index().drop(columns=["Algorithm key"], errors="ignore")))
    else:
        story.append(Paragraph("No comparison table is available.", styles["body"]))

    if task == "classification":
        for key, res in exp.get("results", {}).items():
            if "error" in res:
                story.append(Paragraph(f"{html.escape(res['name'])}: {html.escape(res['error'])}", styles["body"]))
                continue
            story.append(Paragraph(f"Per-class report - {html.escape(res['name'])}", styles["h3"]))
            report = res.get("metrics", {}).get("per_class", {})
            rows = []
            for label, values in report.items():
                if isinstance(values, dict):
                    rows.append(
                        {
                            "Class": label,
                            "Precision": round(float(values.get("precision", 0)), 4),
                            "Recall": round(float(values.get("recall", 0)), 4),
                            "F1-score": round(float(values.get("f1-score", 0)), 4),
                            "Support": int(values.get("support", 0)),
                        }
                    )
                else:
                    rows.append({"Class": label, "Precision": "", "Recall": "", "F1-score": "", "Support": values})
            story.append(_table(pd.DataFrame(rows)))
            cv = res.get("cv")
            if isinstance(cv, dict) and "error" not in cv:
                cv_rows = []
                for metric, values in cv.items():
                    if isinstance(values, dict) and values.get("mean") is not None:
                        cv_rows.append(
                            {
                                "Metric": metric,
                                "CV mean": round(values["mean"], 4),
                                "CV std": round(values["std"], 4),
                            }
                        )
                if cv_rows:
                    story.append(Paragraph("Cross-validation (training set)", styles["h3"]))
                    story.append(_table(pd.DataFrame(cv_rows)))

        # confusion matrices
        valid = [res for res in exp.get("results", {}).values() if "error" not in res]
        labels = exp.get("labels", [])
        if valid:
            png = viz.static_confusion_matrices(valid, labels)
            if png:
                story.append(PageBreak())
                story.append(Paragraph("5. Confusion matrices", styles["h2"]))
                story.append(_image(png))
            png = viz.static_metric_bar(
                comparison.reset_index().set_index("Model") if isinstance(comparison, pd.DataFrame) else pd.DataFrame(),
                ["Accuracy", "Precision", "Recall", "F1-score"],
                "Classification metric comparison",
            )
            story.append(Paragraph("6. Metric comparison", styles["h2"]))
            story.append(_image(png))
            if isinstance(exp.get("knn_curve"), pd.DataFrame) and not exp["knn_curve"].empty:
                story.append(Paragraph("K-NN metrics vs k (TP5)", styles["h2"]))
                story.append(_image(viz.static_knn_curve(exp["knn_curve"])))
        for res in valid:
            if res.get("tree_png"):
                story.append(PageBreak())
                story.append(Paragraph(f"Decision tree - {html.escape(res['name'])}", styles["h2"]))
                story.append(_image(res["tree_png"]))

    if task == "clustering":
        story.append(PageBreak())
        story.append(Paragraph("5. Cluster visualisations", styles["h2"]))
        elbow = exp.get("elbow")
        if elbow and elbow.get("inertia"):
            story.append(_image(viz.static_elbow(elbow["k"], elbow["inertia"])))
        if isinstance(exp.get("k_selection"), pd.DataFrame) and not exp["k_selection"].empty:
            story.append(Paragraph("Silhouette vs k (TP2/TP3)", styles["h3"]))
            story.append(_image(viz.static_silhouette_vs_k(exp["k_selection"])))
        plot_df = exp.get("plot_df")
        numeric = exp.get("numeric_features") or []
        if isinstance(plot_df, pd.DataFrame) and len(numeric) >= 2:
            for key, res in exp.get("results", {}).items():
                if "error" in res:
                    continue
                labels = np.asarray(res["labels"])
                centers = None
                if res.get("centers_original"):
                    centers = pd.DataFrame.from_dict(res["centers_original"], orient="index")
                medoid_df = None
                if res.get("medoid_positions"):
                    try:
                        medoid_df = plot_df.iloc[list(res["medoid_positions"])].copy()
                    except Exception:
                        medoid_df = None
                png = viz.static_scatter(
                    plot_df, labels, numeric[0], numeric[1],
                    f"{res['name']} - {numeric[0]} vs {numeric[1]}",
                    centers=centers, medoid_df=medoid_df,
                )
                if png:
                    story.append(Paragraph(f"{html.escape(res['name'])}", styles["h3"]))
                    story.append(_image(png))
                if res.get("_Z") is not None:
                    story.append(Paragraph(f"Dendrogram - {html.escape(res['name'])}", styles["h3"]))
                    try:
                        k = int(res.get("params", {}).get("k", 3))
                    except Exception:
                        k = 3
                    story.append(_image(viz.static_dendrogram(res["_Z"], k, f"{res['name']} dendrogram")))
                if res.get("evaluation", {}).get("silhouette_values") is not None:
                    png = viz.static_silhouette(
                        labels,
                        res["evaluation"]["silhouette_values"],
                        res["evaluation"].get("silhouette"),
                    )
                    if png:
                        story.append(Paragraph(f"Silhouette - {html.escape(res['name'])}", styles["h3"]))
                        story.append(_image(png))
                png = viz.static_cluster_sizes(labels)
                story.append(Paragraph(f"Cluster distribution - {html.escape(res['name'])}", styles["h3"]))
                story.append(_image(png))
        if isinstance(comparison, pd.DataFrame) and "Silhouette" in comparison.columns:
            png = viz.static_metric_bar(
                comparison.reset_index().set_index("Model"), ["Silhouette"], "Silhouette comparison"
            )
            story.append(Paragraph("Silhouette comparison", styles["h2"]))
            story.append(_image(png))
        stability = exp.get("stability")
        if isinstance(stability, dict) and stability.get("table") is not None:
            story.append(Paragraph("Stability over repeated runs (TP2/TP3)", styles["h2"]))
            story.append(_table(stability["table"]))
            if stability.get("inertia"):
                story.append(_image(viz.static_stability_hist(stability["inertia"], stability.get("k", 3))))

    story.append(PageBreak())
    story.append(Paragraph("7. Interpretation, conclusions and recommendations", styles["h2"]))
    interp = exp.get("interpretation")
    if not interp:
        interp = (
            interpretation.interpret_classification(exp)
            if task == "classification"
            else interpretation.interpret_clustering(exp)
        )
    story.extend(_md_to_story(interp, styles))

    story.append(Spacer(1, 0.4 * cm))
    story.append(
        Paragraph(
            "Report generated by Data Mining Studio. All metrics and charts are computed from the "
            "experiment data recorded by the platform. Interpretation thresholds are educational "
            "guidance, not additional academic results.",
            styles["small"],
        )
    )

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.45 * cm,
        bottomMargin=1.5 * cm,
        title=f"Data Mining Studio - {task} report",
        author="Data Mining Studio",
    )
    doc.build(story, onFirstPage=_decorate_page, onLaterPages=_decorate_page)
    buffer.seek(0)
    return buffer.getvalue()

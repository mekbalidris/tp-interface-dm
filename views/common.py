"""Shared UI helpers for the Streamlit views."""
from __future__ import annotations

import html
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from core import data as data_utils
from core import export, interpretation, preprocessing

ASSETS = Path(__file__).resolve().parent.parent / "assets"

NAV_ITEMS = [
    "Overview",
    "Datasets",
    "Data exploration",
    "Preprocessing",
    "Classification",
    "Clustering",
    "Experiments & comparison",
    "Reports",
]


def inject_css() -> None:
    css = (ASSETS / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def init_state() -> None:
    if st.session_state.get("_initialized"):
        return
    st.session_state._initialized = True
    st.session_state.datasets_cache = {}
    st.session_state.active_key = None
    st.session_state.active_df = None
    st.session_state.active_meta = None
    st.session_state.preprocessing_config = preprocessing.new_config()
    st.session_state.preview_result = None
    st.session_state.experiments = []
    st.session_state.current_experiment = None
    st.session_state.nav = "Overview"
    st.session_state.pdf_cache = {}
    st.session_state.last_clf = None
    st.session_state.last_clu = None


def goto(page: str) -> None:
    # The navigation radio is created before page render, so its key cannot be
    # changed directly here. Queue the request and apply it before the next
    # radio is instantiated.
    st.session_state._nav_pending = page
    st.rerun()


def active_dataset() -> tuple[pd.DataFrame | None, dict[str, Any] | None]:
    return st.session_state.get("active_df"), st.session_state.get("active_meta")


SHARED_PREPROCESSING_WIDGETS = [
    "dms_missing",
    "dms_encoding",
    "dms_scaling",
    "dms_outliers",
    "dms_dupes",
    "dms_highmiss",
    "dms_threshold",
    "dms_zero_missing",
]


def _clear_shared_preprocessing_widgets() -> None:
    for key in SHARED_PREPROCESSING_WIDGETS:
        st.session_state.pop(key, None)


def set_active_dataset(key: str, df: pd.DataFrame, meta: dict[str, Any]) -> None:
    _clear_shared_preprocessing_widgets()
    st.session_state.active_key = key
    st.session_state.active_df = df
    st.session_state.active_meta = meta
    st.session_state.preview_result = None
    if meta.get("source") == "User upload":
        # Uploaded data is treated as already prepared by default. The user can
        # still choose imputation/scaling/encoding explicitly if needed.
        st.session_state.preprocessing_config = preprocessing.new_config(
            missing_strategy="none",
            scaling="none",
            drop_duplicates=False,
            categorical_encoding="onehot",
        )
    else:
        st.session_state.preprocessing_config = preprocessing.new_config(
            zero_as_missing=list(meta.get("zero_as_missing", []))
        )
    st.session_state.last_clf = None
    st.session_state.last_clu = None


def open_builtin(key: str) -> None:
    cache = st.session_state.datasets_cache
    if key not in cache:
        with st.spinner(f"Loading {data_utils.BUILTIN_DATASETS[key]['display']}..."):
            df, meta = data_utils.load_builtin(key)
            cache[key] = {"df": df, "meta": meta}
    entry = cache[key]
    set_active_dataset(key, entry["df"], entry["meta"])


def page_header(kicker: str, title: str, subtitle: str, badges: list[str] | None = None) -> None:
    badge_html = ""
    if badges:
        classes = ["pill", "pill-accent", "pill-cyan", "pill-emerald", "pill-amber", "pill-rose"]
        badge_html = "<div class='hero-badges'>" + "".join(
            f"<span class='{classes[i % len(classes)]}'>{html.escape(b)}</span>"
            for i, b in enumerate(badges)
        ) + "</div>"
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-kicker">{html.escape(kicker)}</div>
          <div class="hero-title">{title}</div>
          <div class="hero-sub">{html.escape(subtitle)}</div>
          {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str | None = None) -> None:
    sub = f"<div class='section-sub'>{html.escape(subtitle)}</div>" if subtitle else ""
    st.markdown(
        f"<div class='section-head'><div><div class='section-title'>{html.escape(title)}</div>{sub}</div></div>",
        unsafe_allow_html=True,
    )


def kpi_cards(items: list[dict[str, str]]) -> None:
    cards = "".join(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{html.escape(item.get('label',''))}</div>
          <div class="kpi-value">{html.escape(str(item.get('value','')))}</div>
          <div class="kpi-hint">{html.escape(item.get('hint',''))}</div>
        </div>
        """
        for item in items
    )
    st.markdown(f"<div class='kpi-grid'>{cards}</div>", unsafe_allow_html=True)


def callout(text: str, level: str = "accent") -> None:
    cls = {"accent": "callout", "cyan": "callout callout-cyan", "emerald": "callout callout-emerald",
           "amber": "callout callout-amber", "rose": "callout callout-rose"}.get(level, "callout")
    st.markdown(f"<div class='{cls}'>{text}</div>", unsafe_allow_html=True)


def algo_card(name: str, family: str, description: str, badges: list[str] | None = None) -> None:
    badge_html = "".join(f"<span class='pill'>{html.escape(b)}</span>" for b in (badges or []))
    st.markdown(
        f"""
        <div class="algo-card">
          <div class="algo-title">{html.escape(name)}</div>
          <div class="tiny" style="margin-bottom:.35rem">{html.escape(family)}</div>
          <div class="algo-desc">{html.escape(description)}</div>
          <div class="hero-badges" style="margin-top:.55rem">{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def empty_state(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="glass" style="text-align:center;padding:2.6rem 1.5rem">
          <div style="font-family:'Space Grotesk';font-size:1.25rem;font-weight:600;margin-bottom:.4rem">
            {html.escape(title)}
          </div>
          <div class="muted" style="max-width:620px;margin:0 auto;line-height:1.6">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def dataset_badges(meta: dict[str, Any]) -> list[str]:
    return [str(t) for t in meta.get("tags", [])]


def render_preprocessing_controls(
    prefix: str, show_note: bool = True, numeric_options: list[str] | None = None
) -> dict[str, Any]:
    cfg = dict(st.session_state.preprocessing_config)
    if show_note:
        st.caption(
            "These settings are shared by the preprocessing workspace and the experiment pages. "
            "In supervised experiments, all learned transformations are fitted on the training set only."
        )
    c1, c2, c3 = st.columns(3)
    with c1:
        cfg["missing_strategy"] = st.selectbox(
            "Missing values",
            ["median", "mean", "mode", "drop_rows", "none"],
            index=["median", "mean", "mode", "drop_rows", "none"].index(cfg.get("missing_strategy", "median")),
            key="dms_missing",
            help="Imputation is fitted on training data only. 'drop_rows' removes incomplete rows; 'none' keeps them and blocks models that cannot handle missing values.",
        )
        cfg["categorical_encoding"] = st.selectbox(
            "Categorical encoding",
            ["onehot", "label", "none"],
            index=["onehot", "label", "none"].index(cfg.get("categorical_encoding", "onehot")),
            key="dms_encoding",
            help="One-Hot avoids an artificial order. Label encoding is compact but introduces an order.",
        )
    with c2:
        cfg["scaling"] = st.selectbox(
            "Scaling",
            ["none", "zscore", "minmax"],
            index=["none", "zscore", "minmax"].index(cfg.get("scaling", "none")),
            key="dms_scaling",
            help="Z-score: (x - mean) / std. Min-Max: (x - min) / (max - min). Recommended for distance-based methods.",
        )
        cfg["outlier_action"] = st.selectbox(
            "Outliers (IQR)",
            ["none", "clip", "remove"],
            index=["none", "clip", "remove"].index(cfg.get("outlier_action", "none")),
            key="dms_outliers",
            help="The IQR rule flags values outside [Q1 - 1.5·IQR, Q3 + 1.5·IQR]. Removing training outliers is allowed; clipping is safer.",
        )
    with c3:
        cfg["drop_duplicates"] = st.checkbox(
            "Remove duplicated rows",
            value=bool(cfg.get("drop_duplicates", True)),
            key="dms_dupes",
        )
        cfg["drop_high_missing"] = st.checkbox(
            "Drop features above a missing threshold",
            value=bool(cfg.get("drop_high_missing", False)),
            key="dms_highmiss",
        )
        cfg["high_missing_threshold"] = st.slider(
            "Missing threshold",
            min_value=0.3,
            max_value=0.95,
            value=float(cfg.get("high_missing_threshold", 0.8)),
            step=0.05,
            key="dms_threshold",
            disabled=not cfg["drop_high_missing"],
            format="%.0f%%",
        )
    if numeric_options:
        current_zero = [c for c in cfg.get("zero_as_missing", []) if c in numeric_options]
        cfg["zero_as_missing"] = st.multiselect(
            "Treat 0 as a missing value in (TP5/TP6 clinical convention)",
            options=numeric_options,
            default=current_zero,
            key="dms_zero_missing",
            help="Used for attributes where 0 means 'not measured' (e.g. glucose, insulin, skin thickness in the Pima diabetes data). Leave empty if 0 is a real value.",
        )
    st.session_state.preprocessing_config = cfg
    return cfg


def preprocessing_log(log: list[str]) -> None:
    if not log:
        st.caption("No cleaning operation was needed.")
        return
    for line in log:
        st.markdown(f"- {line}")


def render_interpretation(md: str, key: str | None = None) -> None:
    st.markdown(f"<div class='report'>{_md_simple(md)}</div>", unsafe_allow_html=True)


def _md_simple(md: str) -> str:
    """A small Markdown-to-HTML pass so the interpretation block matches the app theme."""
    out: list[str] = []
    in_list = False
    for raw in md.splitlines():
        line = raw.rstrip()
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline_md(line[2:])}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if line.startswith("#### "):
            out.append(f"<h3>{_inline_md(line[5:])}</h3>")
        elif line.startswith("### "):
            out.append(f"<h2>{_inline_md(line[4:])}</h2>")
        elif not line.strip():
            out.append("")
        else:
            out.append(f"<p>{_inline_md(line)}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def _inline_md(text: str) -> str:
    import re

    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    return text


def save_experiment(exp: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    exp = dict(exp)
    exp["id"] = uuid.uuid4().hex[:8]
    exp["dataset"] = meta
    if exp.get("task") == "classification":
        exp["name"] = f"Classification · {meta.get('display', 'dataset')} · {len([r for r in exp['results'].values() if 'error' not in r])} model(s)"
        exp["interpretation"] = interpretation.interpret_classification(exp)
    else:
        exp["name"] = f"Clustering · {meta.get('display', 'dataset')} · {len([r for r in exp['results'].values() if 'error' not in r])} method(s)"
        exp["interpretation"] = interpretation.interpret_clustering(exp)
    exp["summary"] = interpretation.summary_line(exp)
    compact = export.compact_experiment(exp)
    st.session_state.experiments.append(compact)
    st.session_state.current_experiment = exp
    return exp


def experiments_for_dataset(key: str, task: str | None = None) -> list[dict[str, Any]]:
    out = []
    for exp in st.session_state.get("experiments", []):
        if exp.get("dataset", {}).get("key") != key:
            continue
        if task and exp.get("task") != task:
            continue
        out.append(exp)
    return out


def render_artifact_exports(exp: dict[str, Any], prefix: str, figures: list[tuple[str, Any]] | None = None) -> None:
    st.caption(
        "All files below are generated from the recorded experiment. The PDF report includes the "
        "dataset description, preprocessing, parameters, metrics, charts and the interpretation."
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        pdf_key = f"{prefix}_pdf_{exp.get('id')}"
        if st.button("Prepare PDF report", key=f"{prefix}_prep_pdf_{exp.get('id')}"):
            with st.spinner("Building the PDF report..."):
                try:
                    st.session_state.pdf_cache[exp.get("id")] = export.build_pdf_report(exp)
                except Exception as exc:
                    st.error(f"Could not build the PDF: {exc}")
        if exp.get("id") in st.session_state.pdf_cache:
            st.download_button(
                "Download PDF report",
                data=st.session_state.pdf_cache[exp["id"]],
                file_name=f"data_mining_report_{exp.get('id')}.pdf",
                mime="application/pdf",
                key=f"{prefix}_dl_pdf_{exp.get('id')}",
            )
    with c2:
        st.download_button(
            "Metrics JSON",
            data=export.metrics_json(exp),
            file_name=f"metrics_{exp.get('id')}.json",
            mime="application/json",
            key=f"{prefix}_dl_json_{exp.get('id')}",
        )
        st.download_button(
            "Comparison CSV",
            data=export.comparison_csv(exp),
            file_name=f"comparison_{exp.get('id')}.csv",
            mime="text/csv",
            key=f"{prefix}_dl_comp_{exp.get('id')}",
        )
    with c3:
        if exp.get("task") == "classification":
            data = export.predictions_csv(exp)
            if data:
                st.download_button(
                    "Predictions CSV",
                    data=data,
                    file_name=f"predictions_{exp.get('id')}.csv",
                    mime="text/csv",
                    key=f"{prefix}_dl_pred_{exp.get('id')}",
                )
        else:
            data = export.assignments_csv(exp)
            if data:
                st.download_button(
                    "Cluster assignments CSV",
                    data=data,
                    file_name=f"assignments_{exp.get('id')}.csv",
                    mime="text/csv",
                    key=f"{prefix}_dl_assign_{exp.get('id')}",
                )
        processed = export.processed_dataset_csv(exp)
        if processed:
            st.download_button(
                "Processed dataset CSV",
                data=processed,
                file_name=f"processed_{exp.get('id')}.csv",
                mime="text/csv",
                key=f"{prefix}_dl_processed_{exp.get('id')}",
            )
    with c4:
        if figures:
            st.download_button(
                "Charts (HTML)",
                data=export.figures_html(exp, figures),
                file_name=f"charts_{exp.get('id')}.html",
                mime="text/html",
                key=f"{prefix}_dl_charts_{exp.get('id')}",
            )
        st.caption("The interactive charts are also visible directly in the app.")


def metric_table(df: pd.DataFrame, value_cols: list[str] | None = None, height: int | None = None) -> None:
    display = df.copy()
    if value_cols:
        for c in value_cols:
            if c in display.columns:
                display[c] = display[c].map(lambda v: None if pd.isna(v) else round(float(v), 4))
    st.dataframe(display, use_container_width=True, height=height)


def reset_active_for(key: str) -> None:
    if st.session_state.get("active_key") == key:
        st.session_state.preview_result = None
        st.session_state.last_clf = None
        st.session_state.last_clu = None

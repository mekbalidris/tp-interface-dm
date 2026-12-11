"""Data Mining Studio - entry point.

Run locally with:
    streamlit run app.py
"""
from __future__ import annotations

import html

import streamlit as st

st.set_page_config(
    page_title="Data Mining Studio",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

from views import (  # noqa: E402
    classification_view,
    clustering_view,
    common,
    datasets,
    experiments,
    exploration,
    overview,
    preprocessing_view,
    reports,
)

common.inject_css()
common.init_state()

PAGES = {
    "Overview": overview.render,
    "Datasets": datasets.render,
    "Data exploration": exploration.render,
    "Preprocessing": preprocessing_view.render,
    "Classification": classification_view.render,
    "Clustering": clustering_view.render,
    "Experiments & comparison": experiments.render,
    "Reports": reports.render,
}

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">DS</div>
          <div>
            <div class="brand-name">Data Mining Studio</div>
            <div class="brand-tag">Academic analytics</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pending = st.session_state.pop("_nav_pending", None)
    if pending in PAGES:
        st.session_state.nav = pending
    elif st.session_state.get("nav") not in PAGES:
        st.session_state.nav = "Overview"
    page = st.radio("Navigation", list(PAGES.keys()), key="nav", label_visibility="collapsed")

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    df = st.session_state.get("active_df")
    meta = st.session_state.get("active_meta")
    if df is not None and meta is not None:
        st.markdown(
            f"""
            <div class="sidebar-card">
              <div class="sidebar-label">Active dataset</div>
              <div class="sidebar-value">{html.escape(meta.get('display', 'dataset'))}</div>
              <div class="tiny" style="margin-top:.25rem">{meta.get('rows', '-')} × {meta.get('cols', '-')} · target {html.escape(str(meta.get('target', '-')))}</div>
              <div class="tiny" style="margin-top:.2rem">{html.escape(meta.get('source', ''))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="sidebar-card">
              <div class="sidebar-label">Active dataset</div>
              <div class="muted small" style="margin-top:.25rem">None selected. Open the dataset library to begin.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    experiments = st.session_state.get("experiments", [])
    st.markdown(
        f"""
        <div class="sidebar-card">
          <div class="sidebar-label">Session</div>
          <div class="sidebar-value">{len(experiments)} experiment(s)</div>
          <div class="tiny" style="margin-top:.25rem">{len([e for e in experiments if e.get('task') == 'classification'])} classification · {len([e for e in experiments if e.get('task') == 'clustering'])} clustering</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Academic reference"):
        st.markdown(
            "- **TP1** — statistics, missing values, normalisation, boxplots\n"
            "- **TP2 / TP3** — K-Means, K-Medoids, AGNES, DIANA, DBSCAN, silhouette, ARI, V-Measure\n"
            "- **TP4** — clustering comparison interface brief\n"
            "- **TP5** — k-NN, confusion matrix, precision / recall / F-measure\n"
            "- **TP6** — GaussianNB, MultinomialNB, cross-validation\n"
            "- **TP7** — C4.5-style entropy tree and CART, pruning, macro averages"
        )
    st.caption("Methods and metrics are restricted to the provided academic materials. No fabricated results.")

PAGES[page]()

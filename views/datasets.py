"""Dataset management: professor library, uploads and active dataset inspection."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import data as data_utils
from . import common


def _ensure_builtin_cache() -> None:
    cache = st.session_state.datasets_cache
    missing = [k for k in data_utils.BUILTIN_DATASETS if k not in cache]
    if not missing:
        return
    with st.spinner("Indexing the professor-provided datasets..."):
        for key in missing:
            df, meta = data_utils.load_builtin(key)
            cache[key] = {"df": df, "meta": meta}


def render() -> None:
    common.page_header(
        "Dataset management",
        "Every dataset in one place.",
        "The professor-provided ZIP is indexed automatically. You can also upload your own CSV or "
        "Excel file, inspect the structure and choose what to use next.",
        ["11 professor datasets", "CSV · XLSX · XLS", "Profiling & preview"],
    )
    tab_library, tab_upload, tab_active = st.tabs(["Professor library", "Upload a dataset", "Active dataset"])

    with tab_library:
        _ensure_builtin_cache()
        cache = st.session_state.datasets_cache
        common.section("Professor-provided datasets", "Loaded from the dataset/ folder attached to the project")
        keys = list(data_utils.BUILTIN_DATASETS.keys())
        cols = st.columns(3)
        for i, key in enumerate(keys):
            entry = cache.get(key)
            if not entry:
                continue
            meta = entry["meta"]
            df = entry["df"]
            with cols[i % 3]:
                with st.container(border=True):
                    st.markdown(
                        f"""
                        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:.5rem">
                          <div>
                            <div class="algo-title">{meta['display']}</div>
                            <div class="tiny mono">{meta['file']}</div>
                          </div>
                          <span class="pill pill-accent">{meta.get('target','-')}</span>
                        </div>
                        <div class="algo-desc" style="margin-top:.55rem">{meta['description']}</div>
                        <div class="hero-badges" style="margin-top:.55rem">
                        """
                        + "".join(f"<span class='pill'>{t}</span>" for t in meta.get("tags", []))
                        + f"""
                        </div>
                        <div class="tiny" style="margin-top:.5rem">{df.shape[0]:,} rows × {df.shape[1]} columns</div>
                        """,
                        unsafe_allow_html=True,
                    )
                    b1, b2 = st.columns([1, 1])
                    with b1:
                        if st.button("Open", key=f"open_{key}", use_container_width=True):
                            common.open_builtin(key)
                            common.goto("Data exploration")
                    with b2:
                        with st.expander("Preview"):
                            st.dataframe(df.head(5), use_container_width=True)
                            st.caption(
                                f"Target suggestion: {meta.get('target', '-')} · "
                                f"Numeric: {len(data_utils.profile_dataframe(df)['numeric_cols'])} · "
                                f"Categorical: {len(data_utils.profile_dataframe(df)['categorical_cols'])}"
                            )

    with tab_upload:
        common.section("Upload your own data", "CSV, XLSX or XLS · validated on import")
        uploaded = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"], key="dataset_uploader")
        if uploaded is not None:
            signature = (getattr(uploaded, "name", "upload"), getattr(uploaded, "size", 0))
            pending = st.session_state.get("uploaded_pending")
            if not pending or pending.get("signature") != signature:
                try:
                    with st.spinner("Reading and validating the file..."):
                        df, meta = data_utils.load_uploaded_file(uploaded)
                    st.session_state.uploaded_pending = {
                        "signature": signature,
                        "df": df,
                        "meta": meta,
                    }
                    pending = st.session_state.uploaded_pending
                    st.success(f"File loaded: {df.shape[0]:,} rows × {df.shape[1]} columns.")
                except Exception as exc:
                    st.error(str(exc))
                    pending = None
            if pending:
                df, meta = pending["df"], pending["meta"]
                profile = data_utils.profile_dataframe(df)
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("Rows", f"{profile['n_rows']:,}")
                with c2:
                    st.metric("Columns", f"{profile['n_cols']:,}")
                with c3:
                    st.metric("Missing values", f"{profile['missing_total']:,}")
                st.dataframe(df.head(12), use_container_width=True)
                with st.expander("Detected schema"):
                    st.dataframe(profile["dtype_table"], use_container_width=True, hide_index=True)
                tc1, tc2 = st.columns([1, 2])
                with tc1:
                    meta["target"] = st.selectbox(
                        "Default target column",
                        options=list(df.columns),
                        index=list(df.columns).index(meta["target"]) if meta.get("target") in df.columns else 0,
                        key=f"upload_target_{abs(hash(signature))}",
                        help="You can always change the target later on the experiment pages.",
                    )
                with tc2:
                    st.write("")
                    if st.button("Activate this dataset", use_container_width=True):
                        key = meta["key"]
                        st.session_state.datasets_cache[key] = {"df": df, "meta": meta}
                        common.set_active_dataset(key, df, meta)
                        common.goto("Data exploration")
        else:
            common.callout(
                "The platform validates the file, replaces '?' / empty tokens with missing values, "
                "converts numeric-looking text columns and reports unreadable files with an explicit message.",
                "cyan",
            )

    with tab_active:
        df, meta = common.active_dataset()
        if df is None:
            common.empty_state(
                "No active dataset",
                "Open a professor dataset or upload your own file to inspect it here.",
            )
        else:
            common.section(meta.get("display", "Active dataset"), meta.get("description", ""))
            profile = data_utils.profile_dataframe(df)
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                st.metric("Rows", f"{profile['n_rows']:,}")
            with c2:
                st.metric("Columns", f"{profile['n_cols']:,}")
            with c3:
                st.metric("Numeric", len(profile["numeric_cols"]))
            with c4:
                st.metric("Categorical", len(profile["categorical_cols"]))
            with c5:
                st.metric("Missing", f"{profile['missing_total']:,}")
            st.markdown(
                "".join(f"<span class='pill pill-cyan'>{t}</span> " for t in meta.get("tags", [])),
                unsafe_allow_html=True,
            )
            st.dataframe(df.head(20), use_container_width=True)
            st.caption(
                f"Source: {meta.get('source', 'unknown')} · Default target: {meta.get('target', '-')} · "
                f"Possible target columns: {', '.join(profile['possible_targets'][:10])}"
            )
            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("Explore this dataset", use_container_width=True):
                    common.goto("Data exploration")
            with b2:
                if st.button("Open preprocessing", use_container_width=True):
                    common.goto("Preprocessing")
            with b3:
                st.download_button(
                    "Download raw dataset (CSV)",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{meta.get('display', 'dataset').replace(' ', '_')}.csv",
                    mime="text/csv",
                    key="download_active_raw",
                    use_container_width=True,
                )

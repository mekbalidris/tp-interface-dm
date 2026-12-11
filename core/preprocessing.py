"""Preprocessing engine.

The functions below avoid data leakage in supervised learning: every learned
transformation (imputation, encoding, scaling, outlier bounds) is fitted on the
training data only and then applied to the test data.  The preview function is
clearly a preview and fits on the whole selected dataset.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

from . import data as data_utils

DEFAULT_CONFIG: dict[str, Any] = {
    "drop_duplicates": True,
    "missing_strategy": "median",  # none | drop_rows | mean | median | mode
    "categorical_encoding": "onehot",  # onehot | label | none
    "scaling": "none",  # none | minmax | zscore
    "outlier_action": "none",  # none | remove | clip
    "drop_high_missing": False,
    "high_missing_threshold": 0.8,
    "zero_as_missing": [],
}


def new_config(**overrides: Any) -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(overrides)
    return cfg


def _apply_zero_as_missing(df: pd.DataFrame, features: list[str], config: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """TP5/TP6: in some clinical attributes a 0 means 'not measured', not a real value."""
    cols = [c for c in config.get("zero_as_missing", []) if c in features and c in df.columns]
    if not cols:
        return df, []
    out = df.copy()
    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").replace(0, np.nan)
    return out, cols


def _sklearn_impute_strategy(strategy: str) -> str:
    return "most_frequent" if strategy == "mode" else strategy


def _numeric_pipeline(config: dict[str, Any], numeric_cols: list[str]) -> list[tuple]:
    steps: list[tuple] = []
    if config["missing_strategy"] not in ("none", "drop_rows"):
        steps.append(("imputer", SimpleImputer(strategy=_sklearn_impute_strategy(config["missing_strategy"]))))
    if config["scaling"] == "minmax":
        steps.append(("scaler", MinMaxScaler()))
    elif config["scaling"] == "zscore":
        steps.append(("scaler", StandardScaler()))
    return steps


def _categorical_pipeline(config: dict[str, Any], categorical_cols: list[str]) -> list[tuple]:
    steps: list[tuple] = []
    if config["categorical_encoding"] == "none":
        raise ValueError(
            "Categorical features are selected but categorical encoding is disabled. "
            "Choose One-Hot or Label encoding."
        )
    if config["missing_strategy"] not in ("none", "drop_rows"):
        steps.append(("imputer", SimpleImputer(strategy="most_frequent")))
    if config["categorical_encoding"] == "onehot":
        steps.append(
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        )
    else:
        steps.append(
            (
                "encoder",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            )
        )
    return steps


def build_transformer(
    config: dict[str, Any], numeric_cols: list[str], categorical_cols: list[str]
) -> ColumnTransformer:
    transformers = []
    if numeric_cols:
        transformers.append(("num", Pipeline(_numeric_pipeline(config, numeric_cols)), numeric_cols))
    if categorical_cols:
        transformers.append(
            ("cat", Pipeline(_categorical_pipeline(config, categorical_cols)), categorical_cols)
        )
    if not transformers:
        raise ValueError("No usable feature columns were selected.")
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_cv_pipeline(config, numeric_cols, categorical_cols, model) -> Pipeline:
    """Preprocessing + model appended, so cross-validation refits per fold."""
    return Pipeline([("prep", build_transformer(config, numeric_cols, categorical_cols)), ("model", model)])


def _outlier_bounds(df: pd.DataFrame, numeric_cols: list[str]) -> dict[str, tuple[float, float]]:
    bounds: dict[str, tuple[float, float]] = {}
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        bounds[col] = (float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr))
    return bounds


def _apply_clip(df: pd.DataFrame, bounds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    out = df.copy()
    for col, (low, high) in bounds.items():
        out[col] = out[col].clip(low, high)
    return out


def _outlier_mask(df: pd.DataFrame, bounds: dict[str, tuple[float, float]]) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for col, (low, high) in bounds.items():
        values = pd.to_numeric(df[col], errors="coerce")
        mask &= values.between(low, high) | values.isna()
    return mask


def outlier_report(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    numeric, _ = data_utils.feature_types(df, features)
    rows = []
    for col in numeric:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        low, high = (q1 - 1.5 * iqr, q3 + 1.5 * iqr) if iqr > 0 else (np.nan, np.nan)
        count = int(((series < low) | (series > high)).sum()) if iqr > 0 else 0
        rows.append(
            {
                "Feature": col,
                "Q1": round(float(q1), 4),
                "Q3": round(float(q3), 4),
                "IQR": round(float(iqr), 4),
                "Lower bound": round(float(low), 4) if iqr > 0 else None,
                "Upper bound": round(float(high), 4) if iqr > 0 else None,
                "Outliers": count,
                "Outliers %": round(count / max(len(series), 1) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def _missing_summary(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for col in features:
        miss = int(df[col].isna().sum())
        rows.append(
            {
                "Feature": col,
                "Missing": miss,
                "Missing %": round(miss / max(len(df), 1) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def _log_entry(log: list[str], text: str) -> None:
    log.append(text)


def prepare_classification(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    config: dict[str, Any],
    test_size: float = 0.25,
    random_state: int = 42,
    stratify: bool = True,
) -> dict[str, Any]:
    """Split first, then fit all preprocessing on the training part only."""
    warnings: list[str] = []
    log: list[str] = []
    features = [c for c in features if c in df.columns and c != target]

    if not features:
        return {"ok": False, "error": "Select at least one feature column."}

    work = df.copy()
    if config.get("drop_high_missing"):
        threshold = float(config.get("high_missing_threshold", 0.8))
        keep = [c for c in features if work[c].isna().mean() < threshold]
        dropped = [c for c in features if c not in keep]
        if dropped:
            log.append(
                f"Dropped {len(dropped)} feature(s) with at least {threshold:.0%} missing values: "
                + ", ".join(dropped)
            )
        features = keep
        if not features:
            return {"ok": False, "error": "Every selected feature exceeds the missing-value threshold."}

    before = len(work)
    if config.get("drop_duplicates", True):
        work = work.drop_duplicates(subset=features + [target])
        removed = before - len(work)
        _log_entry(log, f"Removed {removed} duplicated row(s) based on the selected features and target.")

    work, zero_cols = _apply_zero_as_missing(work, features, config)
    if zero_cols:
        _log_entry(log, "Replaced 0 by a missing value in: " + ", ".join(zero_cols) + " (zero means 'not measured').")

    target_missing = int(work[target].isna().sum())
    if target_missing:
        work = work.loc[work[target].notna()]
        _log_entry(log, f"Removed {target_missing} row(s) with a missing target value.")

    if len(work) < 10:
        return {"ok": False, "error": "Fewer than 10 usable rows remain after cleaning."}

    missing_before = int(work[features].isna().sum().sum())

    if config["missing_strategy"] == "drop_rows":
        before_drop = len(work)
        work = work.dropna(subset=features)
        _log_entry(log, f"Removed {before_drop - len(work)} row(s) containing missing feature values.")
    elif config["missing_strategy"] == "none" and missing_before > 0:
        return {
            "ok": False,
            "error": (
                "The selected features contain missing values and the missing-value strategy is "
                "'keep'. Choose an imputation strategy or drop the rows before running a model."
            ),
        }
    elif missing_before > 0:
        _log_entry(
            log,
            f"{missing_before} missing feature value(s) will be imputed with the "
            f"'{config['missing_strategy']}' strategy fitted on the training set only.",
        )

    numeric, categorical = data_utils.feature_types(work, features)
    if categorical and config["categorical_encoding"] == "none":
        return {
            "ok": False,
            "error": (
                "Categorical features are selected but categorical encoding is disabled. "
                "Choose One-Hot (recommended) or Label encoding."
            ),
        }
    if categorical:
        _log_entry(
            log,
            f"Encoded {len(categorical)} categorical feature(s) with "
            f"{'one-hot' if config['categorical_encoding'] == 'onehot' else 'label'} encoding.",
        )
    if config["scaling"] != "none":
        _log_entry(
            log,
            f"Applied {'Min-Max normalisation' if config['scaling'] == 'minmax' else 'Z-score standardisation'} "
            "to the numerical features (fitted on the training set).",
        )

    if len(work) < 20:
        warnings.append(
            "The cleaned dataset is very small. A single train/test split may be unstable; "
            "enable cross-validation to obtain a more reliable estimate."
        )

    y = work[target]
    stratify_vector = None
    if stratify:
        counts = y.value_counts()
        if len(counts) > 1 and counts.min() >= 2:
            stratify_vector = y
        else:
            warnings.append(
                "Stratification was disabled because at least one class has fewer than two observations."
            )

    try:
        train_df, test_df = train_test_split(
            work,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_vector,
        )
    except ValueError as exc:
        return {"ok": False, "error": f"Could not create the train/test split: {exc}"}

    train_df = train_df.copy()
    test_df = test_df.copy()
    _log_entry(
        log,
        f"Stratified {int((1 - test_size) * 100)}/{int(test_size * 100)} split: "
        f"{len(train_df)} training rows and {len(test_df)} test rows.",
    )

    bounds: dict[str, tuple[float, float]] = {}
    if config["outlier_action"] in ("remove", "clip") and numeric:
        bounds = _outlier_bounds(train_df, numeric)
        if config["outlier_action"] == "remove":
            mask = _outlier_mask(train_df, bounds)
            removed = int((~mask).sum())
            train_df = train_df.loc[mask]
            _log_entry(
                log,
                f"Removed {removed} training row(s) containing IQR outliers (bounds fitted on training data).",
            )
            if len(train_df) < 10:
                return {"ok": False, "error": "Too few training rows remain after outlier removal."}
        else:
            train_df = _apply_clip(train_df, bounds)
            test_df = _apply_clip(test_df, bounds)
            _log_entry(
                log,
                "Clipped numerical values to the IQR bounds learned on the training set.",
            )

    try:
        transformer = build_transformer(config, numeric, categorical)
        X_train = transformer.fit_transform(train_df[features])
        X_test = transformer.transform(test_df[features])
        feature_names = [str(name) for name in transformer.get_feature_names_out()]
    except Exception as exc:
        return {"ok": False, "error": f"Preprocessing failed: {exc}"}

    X_train = pd.DataFrame(np.asarray(X_train), columns=feature_names, index=train_df.index)
    X_test = pd.DataFrame(np.asarray(X_test), columns=feature_names, index=test_df.index)

    raw_labels = pd.unique(y.dropna()).tolist()
    try:
        labels = sorted(raw_labels)
    except TypeError:
        labels = sorted(raw_labels, key=lambda v: str(v))
    return {
        "ok": True,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": train_df[target].reset_index(drop=True),
        "y_test": test_df[target].reset_index(drop=True),
        "train_raw": train_df[features].reset_index(drop=True),
        "test_raw": test_df[features].reset_index(drop=True),
        "train_index": train_df.index,
        "test_index": test_df.index,
        "features": features,
        "numeric": numeric,
        "categorical": categorical,
        "feature_names": feature_names,
        "transformer": transformer,
        "config": dict(config),
        "labels": labels,
        "log": log,
        "warnings": warnings,
        "outlier_bounds": bounds,
        "test_distribution": test_df[target].value_counts(dropna=False).to_dict(),
        "train_distribution": train_df[target].value_counts(dropna=False).to_dict(),
        "n_train": len(train_df),
        "n_test": len(test_df),
        "target": target,
    }


def prepare_clustering(
    df: pd.DataFrame,
    features: list[str],
    config: dict[str, Any],
    ground_truth: str | None = None,
) -> dict[str, Any]:
    warnings: list[str] = []
    log: list[str] = []
    features = [c for c in features if c in df.columns]
    if not features:
        return {"ok": False, "error": "Select at least one feature column."}

    work = df.copy()
    if config.get("drop_high_missing"):
        threshold = float(config.get("high_missing_threshold", 0.8))
        keep = [c for c in features if work[c].isna().mean() < threshold]
        dropped = [c for c in features if c not in keep]
        if dropped:
            log.append(
                f"Dropped {len(dropped)} feature(s) with at least {threshold:.0%} missing values: "
                + ", ".join(dropped)
            )
        features = keep
        if not features:
            return {"ok": False, "error": "Every selected feature exceeds the missing-value threshold."}

    before = len(work)
    if config.get("drop_duplicates", True):
        work = work.drop_duplicates(subset=features)
        _log_entry(log, f"Removed {before - len(work)} duplicated row(s) based on the clustering features.")

    work, zero_cols = _apply_zero_as_missing(work, features, config)
    if zero_cols:
        _log_entry(log, "Replaced 0 by a missing value in: " + ", ".join(zero_cols) + " (zero means 'not measured').")

    missing_before = int(work[features].isna().sum().sum())

    if config["missing_strategy"] == "drop_rows":
        before_drop = len(work)
        work = work.dropna(subset=features)
        _log_entry(log, f"Removed {before_drop - len(work)} row(s) containing missing feature values.")
    elif config["missing_strategy"] == "none" and missing_before > 0:
        return {
            "ok": False,
            "error": (
                "The selected features contain missing values and the missing-value strategy is "
                "'keep'. Choose an imputation strategy or drop the rows before clustering."
            ),
        }
    elif missing_before > 0:
        _log_entry(
            log,
            f"{missing_before} missing value(s) will be imputed with the '{config['missing_strategy']}' strategy.",
        )

    if len(work) < 5:
        return {"ok": False, "error": "Fewer than 5 usable rows remain after cleaning."}

    numeric, categorical = data_utils.feature_types(work, features)
    if categorical and config["categorical_encoding"] == "none":
        return {
            "ok": False,
            "error": (
                "Categorical features are selected but categorical encoding is disabled. "
                "Choose One-Hot (recommended) or Label encoding."
            ),
        }
    if categorical:
        _log_entry(
            log,
            f"Encoded {len(categorical)} categorical feature(s) with "
            f"{'one-hot' if config['categorical_encoding'] == 'onehot' else 'label'} encoding.",
        )

    bounds: dict[str, tuple[float, float]] = {}
    if config["outlier_action"] in ("remove", "clip") and numeric:
        bounds = _outlier_bounds(work, numeric)
        if config["outlier_action"] == "remove":
            mask = _outlier_mask(work, bounds)
            removed = int((~mask).sum())
            work = work.loc[mask]
            _log_entry(log, f"Removed {removed} row(s) containing IQR outliers.")
            if len(work) < 5:
                return {"ok": False, "error": "Too few rows remain after outlier removal."}
        else:
            work = _apply_clip(work, bounds)
            _log_entry(log, "Clipped numerical values to the IQR bounds.")

    if config["scaling"] != "none":
        _log_entry(
            log,
            f"Applied {'Min-Max normalisation' if config['scaling'] == 'minmax' else 'Z-score standardisation'} "
            "to the numerical features. Distance-based methods are scale sensitive.",
        )

    if len(work) > 4000:
        warnings.append(
            "More than 4000 rows are used. Distance-matrix methods (K-Medoids, DIANA, DBSCAN, AGNES) "
            "may require a lot of memory and time."
        )

    try:
        transformer = build_transformer(config, numeric, categorical)
        X = transformer.fit_transform(work[features])
        feature_names = [str(name) for name in transformer.get_feature_names_out()]
    except Exception as exc:
        return {"ok": False, "error": f"Preprocessing failed: {exc}"}

    X = pd.DataFrame(np.asarray(X), columns=feature_names, index=work.index)
    plot_df = work[features].copy()
    y_true = None
    if ground_truth and ground_truth in df.columns and ground_truth not in features:
        y_true = df.loc[work.index, ground_truth]

    return {
        "ok": True,
        "X": X,
        "plot_df": plot_df,
        "used_index": np.asarray(work.index),
        "features": features,
        "numeric": numeric,
        "categorical": categorical,
        "feature_names": feature_names,
        "transformer": transformer,
        "config": dict(config),
        "y_true": y_true,
        "ground_truth": ground_truth if y_true is not None else None,
        "log": log,
        "warnings": warnings,
        "outlier_bounds": bounds,
        "n_used": len(work),
        "n_original": len(df),
    }


def preview_pipeline(
    df: pd.DataFrame,
    features: list[str],
    config: dict[str, Any],
    target: str | None = None,
) -> dict[str, Any]:
    """Fit on the whole dataset *for preview only* (not for model evaluation)."""
    features = [c for c in features if c in df.columns and c != target]
    if not features:
        return {"ok": False, "error": "Select at least one feature column."}
    work = df.copy()
    log: list[str] = []
    if config.get("drop_high_missing"):
        threshold = float(config.get("high_missing_threshold", 0.8))
        keep = [c for c in features if work[c].isna().mean() < threshold]
        dropped = [c for c in features if c not in keep]
        if dropped:
            log.append(
                f"Dropped {len(dropped)} feature(s) with at least {threshold:.0%} missing values: "
                + ", ".join(dropped)
            )
        features = keep
        if not features:
            return {"ok": False, "error": "Every selected feature exceeds the missing-value threshold."}

    before = len(work)
    if config.get("drop_duplicates", True):
        work = work.drop_duplicates(subset=features)
        log.append(f"Removed {before - len(work)} duplicated row(s).")
    if target and target in work.columns:
        work = work.loc[work[target].notna()]

    work, zero_cols = _apply_zero_as_missing(work, features, config)
    if zero_cols:
        log.append("Replaced 0 by a missing value in: " + ", ".join(zero_cols) + " (zero means 'not measured').")

    if config["missing_strategy"] == "drop_rows":
        before_drop = len(work)
        work = work.dropna(subset=features)
        log.append(f"Removed {before_drop - len(work)} row(s) containing missing feature values.")
    elif config["missing_strategy"] == "none" and work[features].isna().any().any():
        return {
            "ok": False,
            "error": "Missing values are present. Choose an imputation strategy or drop the rows.",
        }

    numeric, categorical = data_utils.feature_types(work, features)
    if categorical and config["categorical_encoding"] == "none":
        return {"ok": False, "error": "Enable categorical encoding to include categorical features."}

    if config["outlier_action"] in ("remove", "clip") and numeric:
        bounds = _outlier_bounds(work, numeric)
        if config["outlier_action"] == "remove":
            mask = _outlier_mask(work, bounds)
            log.append(f"Removed {int((~mask).sum())} row(s) containing IQR outliers.")
            work = work.loc[mask]
        else:
            work = _apply_clip(work, bounds)
            log.append("Clipped numerical values to the IQR bounds.")

    if len(work) < 2:
        return {"ok": False, "error": "Fewer than 2 rows remain after cleaning."}

    try:
        transformer = build_transformer(config, numeric, categorical)
        transformed = transformer.fit_transform(work[features])
        names = [str(n) for n in transformer.get_feature_names_out()]
    except Exception as exc:
        return {"ok": False, "error": f"Preprocessing failed: {exc}"}

    processed = pd.DataFrame(np.asarray(transformed), columns=names, index=work.index)
    if target and target in work.columns:
        processed[target] = work[target]
    return {
        "ok": True,
        "processed": processed,
        "preview_rows": len(work),
        "features_used": features,
        "numeric": numeric,
        "categorical": categorical,
        "log": log,
        "transformer": transformer,
        "missing_before": int(df[features].isna().sum().sum()),
        "missing_after": int(processed[names].isna().sum().sum()),
    }


def recommendations(
    df: pd.DataFrame,
    features: list[str],
    algorithm: str | None = None,
) -> list[dict[str, str]]:
    """Explain which preprocessing operations are relevant and why."""
    notes: list[dict[str, str]] = []
    selected = [c for c in features if c in df.columns]
    if not selected:
        return notes
    numeric, categorical = data_utils.feature_types(df, selected)
    missing = int(df[selected].isna().sum().sum())
    missing_cols = [c for c in selected if df[c].isna().any()]

    if missing:
        notes.append(
            {
                "title": "Missing values detected",
                "body": (
                    f"{missing} missing value(s) affect {len(missing_cols)} selected feature(s). "
                    "Choose median/mean imputation for numerical data, most-frequent imputation "
                    "for categorical data, or drop the incomplete rows."
                ),
                "level": "amber",
            }
        )
    if categorical:
        notes.append(
            {
                "title": "Categorical encoding required",
                "body": (
                    f"{len(categorical)} categorical feature(s) must be encoded before using "
                    "distance-based, probabilistic or tree models. One-Hot encoding avoids "
                    "creating an artificial order; label encoding is possible but introduces one."
                ),
                "level": "cyan",
            }
        )
    scale_algorithms = {"knn", "kmeans", "kmedoids", "agnes", "diana", "dbscan"}
    if algorithm in scale_algorithms and numeric:
        notes.append(
            {
                "title": "Feature scaling recommended",
                "body": (
                    "This method relies on distances. Attributes measured on very different "
                    "scales would dominate the distance. Min-Max normalisation or Z-score "
                    "standardisation puts them on comparable scales (TP2, TP3, TP5)."
                ),
                "level": "accent",
            }
        )
    report = outlier_report(df, selected)
    if not report.empty and int(report["Outliers"].sum()) > 0:
        notes.append(
            {
                "title": "Potential outliers detected",
                "body": (
                    f"The IQR rule flags {int(report['Outliers'].sum())} value(s) across "
                    f"{int((report['Outliers'] > 0).sum())} numerical feature(s). K-Means and "
                    "distance-based methods are sensitive to outliers; K-Medoids is more robust. "
                    "Inspect the boxplots before removing anything."
                ),
                "level": "amber",
            }
        )
    high_missing = [c for c in selected if df[c].isna().mean() >= 0.6]
    if high_missing:
        notes.append(
            {
                "title": "High missing rate",
                "body": (
                    "These selected feature(s) are missing in at least 60% of the rows: "
                    + ", ".join(high_missing)
                    + ". Consider excluding them instead of imputing most of their values."
                ),
                "level": "rose",
            }
        )
    if not notes:
        notes.append(
            {
                "title": "No critical issue detected",
                "body": "No missing values, categorical columns or extreme outlier pattern were detected in the selected features.",
                "level": "emerald",
            }
        )
    return notes

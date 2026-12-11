"""Dataset registry, loading, validation and profiling.

All datasets integrated here come from the professor-provided ZIP folder
(``dataset/``).  Nothing in this module fabricates data or statistics.
"""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import arff

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"

MISSING_TOKENS = ["", "?", "undefined", "Undefined", "null", "NULL", "NaN", "nan", "N/A", "NA"]


BUILTIN_DATASETS: dict[str, dict[str, Any]] = {
    "iris": {
        "file": "IRIS 1.csv",
        "display": "Iris",
        "description": "150 flowers described by 4 numeric measurements. The species "
        "column is coded 1, 2 and 3 (50 flowers per class). Classic benchmark used "
        "in TP1 and TP7.",
        "target": "species",
        "tasks": ["classification", "clustering"],
        "tags": ["Small", "Numeric", "3 classes"],
    },
    "breast": {
        "file": "breast.csv",
        "display": "Breast Cancer (diagnosis)",
        "description": "500 observations described by 18 numeric cell-nuclei "
        "measurements. The diagnosis column is binary (0 / 1). Used in TP1 for "
        "cleaning, normalisation and boxplots.",
        "target": "diagnosis",
        "tasks": ["classification", "clustering"],
        "tags": ["Medium", "Numeric", "Binary"],
    },
    "diabetes": {
        "file": "diabetes.arff",
        "display": "Pima Diabetes",
        "description": "768 patients, 8 numeric clinical attributes and a binary "
        "class (tested_negative / tested_positive). Main dataset of TP5 (k-NN) and "
        "TP6 (GaussianNB / MultinomialNB).",
        "target": "class",
        "tasks": ["classification", "clustering"],
        "tags": ["Medium", "Numeric", "Binary"],
        "zero_as_missing": ["plas", "pres", "skin", "insu", "mass"],
    },
    "heart": {
        "file": "heart.csv",
        "display": "Heart Disease",
        "description": "289 patients, 13 clinical attributes and a binary output "
        "column. A mixed medical classification dataset.",
        "target": "output",
        "tasks": ["classification", "clustering"],
        "tags": ["Medium", "Mixed", "Binary"],
    },
    "hepatitis": {
        "file": "hepatitis.csv",
        "display": "Hepatitis",
        "description": "142 patients described by 19 attributes (age, sex, clinical "
        "signs, biological measurements). The class column is binary (1 / 2).",
        "target": "class",
        "tasks": ["classification", "clustering"],
        "tags": ["Small", "Mixed", "Binary"],
    },
    "hepatitis_balanced": {
        "file": "hepatitisequilibre.arff",
        "display": "Hepatitis (balanced)",
        "description": "Balanced 70-row version of the hepatitis data with 19 "
        "attributes. The Class column (DIE / LIVE) is the target.",
        "target": "Class",
        "tasks": ["classification", "clustering"],
        "tags": ["Small", "Mixed", "Binary"],
    },
    "contact_lenses": {
        "file": "contact-lenses.arff",
        "display": "Contact Lenses",
        "description": "24 patients, 4 purely categorical attributes and a 3-class "
        "target (none / soft / hard). Excellent for decision trees and for showing "
        "categorical encoding.",
        "target": "contact-lenses",
        "tasks": ["classification"],
        "tags": ["Tiny", "Categorical", "3 classes"],
    },
    "ecoli": {
        "file": "ecoli.csv",
        "display": "Ecoli",
        "description": "336 protein localisation records with 7 normalised numeric "
        "measurements and a multi-class label. The file has no header row; the "
        "loader adds the standard attribute names.",
        "target": "class",
        "tasks": ["classification", "clustering"],
        "tags": ["Medium", "Numeric", "Multi-class"],
    },
    "horse_colic": {
        "file": "horse-colic.csv",
        "display": "Horse Colic",
        "description": "300 equine hospital records with 27 clinical attributes and "
        "several missing values coded '?'. The outcome column is the usual target.",
        "target": "outcome",
        "tasks": ["classification", "clustering"],
        "tags": ["Medium", "Mixed", "Missing values"],
    },
    "hypothyroid": {
        "file": "hypothyroid.arff",
        "display": "Hypothyroid",
        "description": "3772 patients, 29 mixed clinical attributes and a 4-class "
        "thyroid diagnosis. Main dataset of TP2 and TP3 for the clustering "
        "comparison (K-Means, K-Medoids, AGNES, DIANA, DBSCAN).",
        "target": "Class",
        "tasks": ["classification", "clustering"],
        "tags": ["Large", "Mixed", "4 classes"],
    },
    "lymph": {
        "file": "lymph.arff",
        "display": "Lymphography",
        "description": "148 records described by 18 categorical / ordinal "
        "lymph-node attributes and a 4-class diagnosis.",
        "target": "class",
        "tasks": ["classification", "clustering"],
        "tags": ["Small", "Categorical", "4 classes"],
    },
}

# Standard attribute names for the header-less ecoli file.
ECOLI_COLUMNS = ["mcg", "gvh", "lip", "chg", "aac", "alm1", "alm2", "class"]


def _decode_arff_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(
                lambda v: v.decode("utf-8", errors="ignore") if isinstance(v, (bytes, bytearray)) else v
            )
    return out


def _strip_strings(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include=["object"]).columns:
        out[col] = out[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    return out


def _coerce_numeric_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Convert object columns that are numeric apart from missing tokens."""
    out = df.copy()
    for col in out.select_dtypes(include=["object"]).columns:
        series = out[col].replace(MISSING_TOKENS, np.nan)
        converted = pd.to_numeric(series, errors="coerce")
        non_missing = series.notna().sum()
        if non_missing > 0 and converted.notna().sum() >= 0.98 * non_missing:
            out[col] = converted
    return out


def load_builtin(key: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    meta = dict(BUILTIN_DATASETS[key])
    path = DATASET_DIR / meta["file"]
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if meta["file"].lower().endswith(".arff"):
        raw, _ = arff.loadarff(str(path))
        df = _decode_arff_frame(pd.DataFrame(raw))
    else:
        if key == "ecoli":
            df = pd.read_csv(path, header=None, names=ECOLI_COLUMNS)
        else:
            df = pd.read_csv(path)

    df.columns = [str(c).strip() for c in df.columns]
    df = _strip_strings(df)
    df = df.replace(MISSING_TOKENS, np.nan)
    df = _coerce_numeric_strings(df)
    df = df.reset_index(drop=True)

    meta.update(
        {
            "key": key,
            "source": "Professor dataset",
            "path": str(path),
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
        }
    )
    return df, meta


def load_uploaded_file(uploaded_file) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a user CSV / Excel file with validation and useful errors."""
    name = getattr(uploaded_file, "name", "uploaded.csv")
    suffix = Path(name).suffix.lower()
    data = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()

    if not data:
        raise ValueError("The uploaded file is empty.")

    try:
        if suffix == ".csv":
            df = _read_csv_bytes(data)
        elif suffix in (".xlsx", ".xls"):
            df = pd.read_excel(io.BytesIO(data))
        else:
            raise ValueError(
                f"Unsupported file type '{suffix or 'unknown'}'. Please upload a CSV, XLSX or XLS file."
            )
    except ValueError:
        raise
    except Exception as exc:  # pragma: no cover - depends on malformed user files
        raise ValueError(f"Could not read the file: {exc}") from exc

    if df.empty or df.shape[1] == 0:
        raise ValueError("The file does not contain a readable table.")

    df.columns = [str(c).strip() or f"column_{i + 1}" for i, c in enumerate(df.columns)]
    df = _strip_strings(df)
    df = df.replace(MISSING_TOKENS, np.nan)
    df = _coerce_numeric_strings(df)
    df = df.reset_index(drop=True)

    if df.shape[0] < 2:
        raise ValueError("The dataset must contain at least two non-empty rows.")

    meta = {
        "key": f"upload:{name}",
        "file": name,
        "display": Path(name).stem,
        "description": "User-uploaded dataset.",
        "target": guess_target(df),
        "tasks": ["classification", "clustering"],
        "tags": ["Uploaded"],
        "source": "User upload",
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
    }
    return df, meta


def _read_csv_bytes(data: bytes) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text = data.decode(encoding)
            try:
                sep = pd.read_csv(io.StringIO(text), sep=None, engine="python", nrows=5)
                if sep.shape[1] <= 1:
                    raise ValueError
            except Exception:
                pass
            return pd.read_csv(io.StringIO(text), sep=None, engine="python")
        except Exception as exc:  # try next encoding
            last_error = exc
    raise ValueError(f"Could not decode the CSV file: {last_error}")


def guess_target(df: pd.DataFrame) -> str | None:
    known = [
        "class",
        "target",
        "species",
        "diagnosis",
        "output",
        "contact-lenses",
        "outcome",
        "label",
        "result",
    ]
    lower = {str(c).lower(): c for c in df.columns}
    for name in known:
        if name in lower:
            return lower[name]
    # a categorical column with repeated values is the most plausible target
    candidates: list[tuple[int, str]] = []
    n = max(len(df), 1)
    for col in df.columns:
        series = df[col].dropna()
        if series.empty:
            continue
        nunique = series.nunique()
        is_numeric = pd.api.types.is_numeric_dtype(series)
        if 2 <= nunique <= max(2, min(30, int(n * 0.2))) and not is_numeric:
            candidates.append((nunique, col))
    if candidates:
        return sorted(candidates, key=lambda item: item[0])[0][1]
    if len(df.columns) > 0:
        return df.columns[-1]
    return None


def suggest_features(
    df: pd.DataFrame,
    target: str | None,
    missing_threshold: float = 0.6,
    drop_id_like: bool = True,
) -> tuple[list[str], list[str]]:
    """Return (suggested features, notes explaining automatic exclusions)."""
    features: list[str] = []
    notes: list[str] = []
    n = max(len(df), 1)
    for col in df.columns:
        if target is not None and col == target:
            continue
        series = df[col]
        missing_ratio = float(series.isna().mean())
        if missing_ratio >= missing_threshold:
            notes.append(
                f"`{col}` excluded automatically: {missing_ratio:.0%} missing values."
            )
            continue
        if str(col).lower().endswith("measured") or str(col).lower().startswith("tbg"):
            notes.append(
                f"`{col}` looks like a measurement indicator / redundant column; TP2/TP3 removed such flags. "
                "It is kept in the list but you may exclude it."
            )
        if drop_id_like and len(df) > 20:
            name = str(col).lower()
            if any(token in name for token in ("hospital number", "patient id", "identifier", " id")):
                notes.append(f"`{col}` excluded automatically: looks like an identifier.")
                continue
            if series.nunique(dropna=True) >= 0.98 * n and not pd.api.types.is_float_dtype(series):
                notes.append(
                    f"`{col}` excluded automatically: {series.nunique(dropna=True)} distinct values for {n} rows."
                )
                continue
        if series.notna().sum() == 0:
            continue
        features.append(col)
    if not features:
        features = [c for c in df.columns if c != target][:1]
    return features, notes


def feature_types(df: pd.DataFrame, features: list[str]) -> tuple[list[str], list[str]]:
    numeric: list[str] = []
    categorical: list[str] = []
    for col in features:
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            categorical.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in df.columns if c not in numeric_cols]
    missing = df.isna().sum()
    dtype_table = pd.DataFrame(
        {
            "Column": df.columns,
            "Type": [str(t) for t in df.dtypes],
            "Non-null": [int(df[c].notna().sum()) for c in df.columns],
            "Missing": [int(missing[c]) for c in df.columns],
            "Missing %": [round(float(missing[c]) / max(len(df), 1) * 100, 2) for c in df.columns],
            "Unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )

    describe = None
    if numeric_cols:
        describe = df[numeric_cols].describe().T.reset_index().rename(columns={"index": "Column"})
        modes = []
        for col in numeric_cols:
            series = df[col].dropna()
            modes.append(series.mode().iloc[0] if not series.mode().empty else np.nan)
        describe["Mode"] = modes
        describe = describe.round(4)

    cat_summary: dict[str, dict[str, int]] = {}
    for col in categorical_cols:
        counts = df[col].value_counts(dropna=False).head(12)
        cat_summary[col] = {str(k): int(v) for k, v in counts.items()}

    possible_targets: list[str] = []
    for col in df.columns:
        s = df[col].dropna()
        if s.empty:
            continue
        nunique = s.nunique()
        if 2 <= nunique <= 20:
            possible_targets.append(col)

    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "missing_total": int(missing.sum()),
        "missing_columns": int((missing > 0).sum()),
        "duplicates": int(df.duplicated().sum()),
        "dtype_table": dtype_table,
        "describe": describe,
        "cat_summary": cat_summary,
        "possible_targets": possible_targets,
        "memory_kb": round(float(df.memory_usage(deep=True).sum()) / 1024, 1),
    }


def target_distribution(df: pd.DataFrame, target: str) -> pd.DataFrame:
    counts = df[target].value_counts(dropna=False)
    out = pd.DataFrame({"Class": counts.index.astype(str), "Count": counts.values})
    out["Percentage"] = (out["Count"] / max(len(df), 1) * 100).round(2)
    return out


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [re.sub(r"\s+", " ", str(c)).strip() for c in out.columns]
    return out

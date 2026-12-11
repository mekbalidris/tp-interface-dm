"""Core engine tests.

Run with:
    python tests/test_core.py
"""
from __future__ import annotations

import io
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import classification as clf  # noqa: E402
from core import clustering as clu  # noqa: E402
from core import data as data_utils  # noqa: E402
from core import export, interpretation  # noqa: E402
from core import preprocessing as prep  # noqa: E402

warnings.filterwarnings("ignore")


def test_load_all_builtin_datasets() -> None:
    assert len(data_utils.BUILTIN_DATASETS) >= 10
    for key, meta in data_utils.BUILTIN_DATASETS.items():
        df, loaded = data_utils.load_builtin(key)
        assert isinstance(df, pd.DataFrame) and not df.empty, key
        assert loaded["rows"] == len(df)
        assert meta["target"] in df.columns, (key, meta["target"])
        profile = data_utils.profile_dataframe(df)
        assert profile["n_cols"] == df.shape[1]
    # 'none' is a valid contact-lens class, not a missing token
    lenses, _ = data_utils.load_builtin("contact_lenses")
    assert (lenses["contact-lenses"] == "none").sum() == 15
    # the raw Iris file contains duplicated rows; they must not be silently removed
    iris, _ = data_utils.load_builtin("iris")
    assert len(iris) == 150
    assert int(iris.duplicated().sum()) == 3


def test_upload_loader() -> None:
    class Upload:
        def __init__(self, name: str, payload: bytes):
            self.name = name
            self._payload = payload
            self.size = len(payload)

        def getvalue(self) -> bytes:
            return self._payload

    csv = b"a,b,class\n1,2,x\n3,?,y\n? ,4,x\n"
    df, meta = data_utils.load_uploaded_file(Upload("toy.csv", csv))
    assert df.shape == (3, 3)
    assert df["a"].isna().sum() == 1
    assert meta["target"] == "class"

    buffer = io.BytesIO()
    pd.DataFrame({"x": [1, 2, 3, 4], "y": ["a", "b", "a", "b"], "target": [0, 1, 0, 1]}).to_excel(
        buffer, index=False
    )
    xdf, _ = data_utils.load_uploaded_file(Upload("toy.xlsx", buffer.getvalue()))
    assert xdf.shape == (4, 3)

    try:
        data_utils.load_uploaded_file(Upload("bad.txt", b"hello"))
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("invalid extension should raise ValueError")


def test_classification_iris() -> None:
    df, meta = data_utils.load_builtin("iris")
    features = [c for c in df.columns if c != "species"]
    config = prep.new_config(scaling="zscore", missing_strategy="median", categorical_encoding="onehot")
    result = clf.run_classification(
        df, "species", features, config,
        algorithms=["knn", "gaussian_nb", "c45", "cart"],
        params={
            "knn": {"n_neighbors": 5},
            "c45": {"auto_prune": True, "max_depth": 0},
            "cart": {"auto_prune": True, "max_depth": 0},
        },
        test_size=0.25, seed=42, stratify=True, cv_enabled=True, cv_folds=5,
    )
    assert result["ok"], result.get("error")
    for key, res in result["results"].items():
        if "error" in res:
            continue
        m = res["metrics"]
        for metric in ("Accuracy", "Precision", "Recall", "F1-score"):
            assert 0.0 <= m[metric] <= 1.0, (key, metric, m[metric])
        cm = np.asarray(m["confusion"])
        assert int(cm.sum()) == result["preprocessing"]["n_test"]
        assert res["time"] >= 0
        assert len(res["predictions"]) == result["preprocessing"]["n_test"]
    assert isinstance(result["knn_curve"], pd.DataFrame)
    assert list(result["knn_curve"].index) == list(range(1, 11))
    interp = interpretation.interpret_classification(result)
    assert "Results interpretation" in interp
    blob = export.metrics_json(result)
    assert b"Accuracy" in blob


def test_multinomial_requires_nonnegative() -> None:
    df, _ = data_utils.load_builtin("iris")
    features = [c for c in df.columns if c != "species"]
    result = clf.run_classification(
        df, "species", features, prep.new_config(scaling="zscore"),
        algorithms=["multinomial_nb"], params={"multinomial_nb": {"alpha": 1.0}},
        test_size=0.25, seed=1, stratify=True,
    )
    assert not result["ok"]
    assert "non-negative" in result.get("error", "")


def test_preprocessing_no_leakage() -> None:
    rng = np.random.default_rng(0)
    n = 100
    df = pd.DataFrame(
        {
            "x": np.concatenate([rng.normal(0, 1, 50), rng.normal(100, 1, 50)]),
            "y": rng.normal(5, 2, n),
            "target": [0] * 50 + [1] * 50,
        }
    )
    config = prep.new_config(scaling="zscore", missing_strategy="median", outlier_action="none")
    result = prep.prepare_classification(df, "target", ["x", "y"], config, test_size=0.3, random_state=42)
    assert result["ok"], result.get("error")
    scaler = result["transformer"].named_transformers_["num"].named_steps["scaler"]
    train_mean = float(result["train_raw"]["x"].mean())
    train_std = float(result["train_raw"]["x"].std(ddof=0))
    assert abs(float(scaler.mean_[0]) - train_mean) < 1e-9
    assert abs(float(scaler.scale_[0]) - train_std) < 1e-9
    expected_test = (result["test_raw"]["x"] - train_mean) / train_std
    assert np.allclose(result["X_test"]["x"].to_numpy(), expected_test.to_numpy())


def test_clustering_iris() -> None:
    df, meta = data_utils.load_builtin("iris")
    features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    config = prep.new_config(scaling="zscore", missing_strategy="median")
    result = clu.run_clustering(
        df, features, config,
        ["kmeans", "kmedoids", "agnes", "diana", "dbscan"],
        {
            "kmeans": {"k": 3, "n_init": 5},
            "kmedoids": {"k": 3, "n_init": 2},
            "agnes": {"k": 3, "linkage": "auto"},
            "diana": {"k": 3},
            "dbscan": {"k": 3, "auto_tune": True, "eps": 0.5, "min_samples": 5},
        },
        ground_truth="species", seed=42, stability_runs=5,
    )
    assert result["ok"], result.get("error")
    n_used = result["preprocessing"]["n_used"]
    for key, res in result["results"].items():
        assert "error" not in res, (key, res.get("error"))
        labels = np.asarray(res["labels"])
        assert len(labels) == n_used
        ev = res["evaluation"]
        assert ev["clustered"] + ev["noise"] == n_used
        assert ev["n_clusters"] >= 1
        assert ev["inertia"] >= 0
        if ev["silhouette"] is not None:
            assert -1.0 <= ev["silhouette"] <= 1.0
        if key == "diana":
            assert len(np.unique(labels)) == 3
        if key == "kmedoids":
            assert len(res["medoid_positions"]) == 3
            assert all(0 <= m < n_used for m in res["medoid_positions"])
        if key in ("kmeans", "kmedoids"):
            assert ev["noise"] == 0
    assert result["stability"] is not None
    assert set(result["stability"]["table"]["Method"]) == {"K-Means", "K-Medoids"}
    assert result["elbow"] is not None and len(result["elbow"]["k"]) == len(result["elbow"]["inertia"])
    interp = interpretation.interpret_clustering(result)
    assert "Metric interpretation" in interp
    assert export.assignments_csv(export.compact_experiment(result)) is not None


def test_export_pdf() -> None:
    df, meta = data_utils.load_builtin("diabetes")
    features = [c for c in df.columns if c != "class"]
    result = clf.run_classification(
        df, "class", features, prep.new_config(scaling="zscore", missing_strategy="median"),
        algorithms=["gaussian_nb", "cart"],
        params={"cart": {"auto_prune": True, "max_depth": 0}},
        test_size=0.25, seed=42, stratify=True,
    )
    assert result["ok"], result.get("error")
    result["dataset"] = meta
    result["id"] = "test"
    result["interpretation"] = interpretation.interpret_classification(result)
    result["summary"] = interpretation.summary_line(result)
    compact = export.compact_experiment(result)
    pdf = export.build_pdf_report(compact)
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 20_000
    assert export.predictions_csv(compact)
    assert export.processed_dataset_csv(compact)


def main() -> None:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except Exception as exc:  # pragma: no cover - test runner
            failures += 1
            print(f"FAIL  {test.__name__}: {type(exc).__name__}: {exc}")
    if failures:
        raise SystemExit(f"{failures} test(s) failed")
    print(f"\nAll {len(tests)} tests passed.")


if __name__ == "__main__":
    main()

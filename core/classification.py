"""Supervised classification: KNN, GaussianNB, MultinomialNB, C4.5-style and CART.

The implementations and metrics follow TP5, TP6 and TP7:
* k-NN with k neighbours, confusion matrix, accuracy, precision, recall, F-measure;
* GaussianNB and MultinomialNB (Laplace alpha, non-negative counts), plus optional
  stratified k-fold cross-validation;
* C4.5-style tree = entropy criterion with cost-complexity pruning selected by
  cross-validation (the notebook explicitly calls this a C4.5-style approximation);
* CART = gini criterion with cost-complexity pruning.
"""
from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import data as data_utils
from . import preprocessing as prep
from . import visualization as viz

CLASSIFIERS: dict[str, dict[str, Any]] = {
    "knn": {
        "name": "K-Nearest Neighbors",
        "short": "KNN",
        "family": "Instance-based",
        "description": "Classifies an observation by majority vote among its k nearest "
        "neighbours. Distance-based, so feature scaling matters (TP5).",
        "key_params": "k (number of neighbours)",
        "supports": "Binary and multi-class, numeric features (or encoded categorical).",
    },
    "gaussian_nb": {
        "name": "Gaussian Naive Bayes",
        "short": "GaussianNB",
        "family": "Probabilistic",
        "description": "Estimates P(class) and a normal distribution P(x|class) for each "
        "attribute, then applies Bayes' rule. Suits continuous numeric attributes (TP6).",
        "key_params": "No mandatory parameter",
        "supports": "Binary and multi-class, numeric features.",
    },
    "multinomial_nb": {
        "name": "Multinomial Naive Bayes",
        "short": "MultinomialNB",
        "family": "Probabilistic",
        "description": "Treats each attribute as a non-negative count and uses Laplace "
        "smoothing. Only valid for non-negative features; feature scale changes its "
        "behaviour (TP6).",
        "key_params": "alpha (Laplace smoothing)",
        "supports": "Binary and multi-class, non-negative numeric features.",
    },
    "c45": {
        "name": "C4.5-style decision tree",
        "short": "C4.5-style",
        "family": "Tree",
        "description": "Entropy / information-gain tree with cost-complexity pruning "
        "chosen by cross-validation. scikit-learn uses binary splits, so this is the "
        "C4.5-style approximation described in TP7, not the original C4.5.",
        "key_params": "max depth, pruning strength (ccp_alpha)",
        "supports": "Binary and multi-class, mixed features after encoding.",
    },
    "cart": {
        "name": "CART decision tree",
        "short": "CART",
        "family": "Tree",
        "description": "Gini-impurity tree with binary splits and cost-complexity "
        "pruning chosen by cross-validation, exactly as in TP7.",
        "key_params": "max depth, pruning strength (ccp_alpha)",
        "supports": "Binary and multi-class, mixed features after encoding.",
    },
}


def _minority_label(y: pd.Series) -> Any:
    counts = y.value_counts()
    return counts.idxmin()


def default_positive_class(labels: list[Any]) -> Any:
    if len(labels) != 2:
        return None
    if 1 in labels:
        return 1
    if "tested_positive" in [str(v) for v in labels]:
        for v in labels:
            if str(v) == "tested_positive":
                return v
    return None


def _compatible(df: pd.DataFrame, features: list[str], key: str) -> tuple[bool, list[str]]:
    warns: list[str] = []
    numeric, categorical = data_utils.feature_types(df, features)
    if key == "multinomial_nb":
        negative = []
        for col in numeric:
            if pd.to_numeric(df[col], errors="coerce").min() < 0:
                negative.append(col)
        if negative:
            return False, [
                "MultinomialNB requires non-negative values, but these features contain "
                "negative values: " + ", ".join(negative)
            ]
        if not numeric and not categorical:
            return False, ["No usable feature."]
        warns.append(
            "MultinomialNB treats the values as counts. On continuous measurements it can "
            "be weaker than GaussianNB, as observed in TP6."
        )
    if key == "gaussian_nb" and categorical:
        warns.append(
            "GaussianNB models each attribute with a normal distribution. One-hot encoded "
            "categorical attributes are not continuous, so the normality assumption is weak."
        )
    if key in ("knn", "gaussian_nb", "multinomial_nb") and categorical:
        warns.append(
            "Categorical features will be encoded numerically. This is required for these "
            "models; One-Hot encoding avoids an artificial order."
        )
    return True, warns


def recommend_classifiers(
    df: pd.DataFrame, features: list[str], target: str
) -> list[dict[str, Any]]:
    numeric, categorical = data_utils.feature_types(df, features)
    n = len(df)
    counts = df[target].value_counts()
    n_classes = len(counts)
    imbalance = (counts.max() / max(counts.min(), 1)) if len(counts) > 1 else 1.0
    nonnegative = all(
        pd.to_numeric(df[c], errors="coerce").min() >= 0 for c in numeric
    ) if numeric else True
    recommendations: list[dict[str, Any]] = []

    recommendations.append(
        {
            "key": "knn",
            "recommended": bool(numeric),
            "priority": 95 if (numeric and n <= 5000) else 55,
            "reason": (
                "Distance-based and distribution-free: a natural choice for a numeric "
                "feature space. Z-score standardisation is recommended because k-NN uses "
                "Euclidean distances (TP5)."
            )
            if numeric
            else "k-NN needs numeric distances; encode categorical features first.",
            "warnings": [],
        }
    )
    recommendations.append(
        {
            "key": "gaussian_nb",
            "recommended": bool(numeric),
            "priority": 90 if numeric else 60,
            "reason": (
                "GaussianNB is designed for continuous numeric attributes and remains "
                "usable on small training sets because it estimates few parameters per "
                "class (TP6)."
            )
            if numeric
            else "GaussianNB expects numeric attributes; encode categorical features first.",
            "warnings": [],
        }
    )
    recommendations.append(
        {
            "key": "multinomial_nb",
            "recommended": bool(nonnegative and numeric and n_classes >= 2),
            "priority": 55 if (nonnegative and numeric) else 20,
            "reason": (
                "All selected numeric attributes are non-negative, so they can be treated "
                "as counts. Note that TP6 showed this model can lag behind GaussianNB on "
                "continuous clinical measurements."
            )
            if (nonnegative and numeric)
            else "MultinomialNB requires non-negative count-like attributes.",
            "warnings": [] if nonnegative else ["Negative values are present."],
        }
    )
    recommendations.append(
        {
            "key": "c45",
            "recommended": True,
            "priority": 85 if (categorical or n_classes > 2) else 78,
            "reason": (
                "Entropy-based trees represent non-linear boundaries and remain "
                "interpretable. They are a strong choice when categorical attributes are "
                "present and the class is multi-valued (TP7). This implementation is the "
                "C4.5-style binary-split approximation."
            ),
            "warnings": [],
        }
    )
    recommendations.append(
        {
            "key": "cart",
            "recommended": True,
            "priority": 84 if (categorical or n_classes > 2) else 77,
            "reason": (
                "CART's Gini criterion and binary splits are directly available in "
                "scikit-learn and produce a readable tree (TP7)."
            ),
            "warnings": [],
        }
    )
    if imbalance >= 2:
        for rec in recommendations:
            rec["warnings"].append(
                "The target classes are imbalanced "
                f"({', '.join(f'{k}: {v}' for k, v in counts.items())}). "
                "Accuracy alone can be misleading; inspect precision, recall and F1-score."
            )
    return sorted(recommendations, key=lambda r: (r["recommended"], r["priority"]), reverse=True)


def _make_model(key: str, params: dict[str, Any], seed: int, n_train: int) -> Any:
    if key == "knn":
        k = int(params.get("n_neighbors", 5))
        k = max(1, min(k, max(1, n_train)))
        return KNeighborsClassifier(n_neighbors=k)
    if key == "gaussian_nb":
        return GaussianNB()
    if key == "multinomial_nb":
        return MultinomialNB(alpha=float(params.get("alpha", 1.0)))
    if key in ("c45", "cart"):
        criterion = "entropy" if key == "c45" else "gini"
        depth = params.get("max_depth", 0)
        return DecisionTreeClassifier(
            criterion=criterion,
            max_depth=None if not depth else int(depth),
            min_samples_split=int(params.get("min_samples_split", 2)),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            ccp_alpha=float(params.get("ccp_alpha", 0.0)),
            random_state=seed,
        )
    raise ValueError(f"Unknown classifier: {key}")


def _prune_tree(
    key: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict[str, Any],
    seed: int,
) -> tuple[Any, dict[str, Any], list[str]]:
    notes: list[str] = []
    criterion = "entropy" if key == "c45" else "gini"
    depth = params.get("max_depth", 0)
    base = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=None if not depth else int(depth),
        min_samples_split=int(params.get("min_samples_split", 2)),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        random_state=seed,
    )
    if not params.get("auto_prune", True):
        base.set_params(ccp_alpha=float(params.get("ccp_alpha", 0.0)))
        return base, {"auto_prune": False, "ccp_alpha": float(params.get("ccp_alpha", 0.0))}, notes

    try:
        path = base.cost_complexity_pruning_path(X_train, y_train)
        alphas = sorted({float(a) for a in path.ccp_alphas if a >= 0})
        if len(alphas) > 1:
            if len(alphas) > 40:
                idx = np.linspace(0, len(alphas) - 1, 40).astype(int)
                alphas = [alphas[i] for i in sorted(set(idx))]
            counts = y_train.value_counts()
            folds = int(min(5, counts.min())) if len(counts) else 2
            if folds < 2:
                folds = 2
            grid = GridSearchCV(
                DecisionTreeClassifier(
                    criterion=criterion,
                    max_depth=None if not depth else int(depth),
                    min_samples_split=int(params.get("min_samples_split", 2)),
                    min_samples_leaf=int(params.get("min_samples_leaf", 1)),
                    random_state=seed,
                ),
                param_grid={"ccp_alpha": alphas},
                cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed),
                scoring="accuracy",
                error_score=0.0,
            )
            grid.fit(X_train, y_train)
            notes.append(
                f"Cost-complexity pruning selected ccp_alpha = {grid.best_params_['ccp_alpha']:.6g} "
                f"with {folds}-fold cross-validation on the training set (TP7)."
            )
            return grid.best_estimator_, {
                "auto_prune": True,
                "ccp_alpha": float(grid.best_params_["ccp_alpha"]),
                "cv_folds": folds,
            }, notes
    except Exception as exc:  # pruning must never make the whole experiment fail
        notes.append(f"Automatic pruning could not be applied ({exc}); the unpruned tree was used.")
        return base, {"auto_prune": False, "ccp_alpha": 0.0}, notes
    return base, {"auto_prune": False, "ccp_alpha": 0.0}, notes


def _metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    labels: list[Any],
    positive: Any,
    is_binary: bool,
) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    accuracy = float(accuracy_score(y_true, y_pred))
    if is_binary:
        precision = float(precision_score(y_true, y_pred, pos_label=positive, average="binary", zero_division=0))
        recall = float(recall_score(y_true, y_pred, pos_label=positive, average="binary", zero_division=0))
        f1 = float(f1_score(y_true, y_pred, pos_label=positive, average="binary", zero_division=0))
        pos_idx = labels.index(positive)
        other_idx = 1 - pos_idx if len(labels) == 2 else None
        tn = int(cm[other_idx, other_idx]) if other_idx is not None else None
        fp = int(cm[other_idx, pos_idx]) if other_idx is not None else None
        fn = int(cm[pos_idx, other_idx]) if other_idx is not None else None
        tp = int(cm[pos_idx, pos_idx])
        cells = {"TP": tp, "TN": tn, "FP": fp, "FN": fn}
    else:
        precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
        f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        cells = {}
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=[str(v) for v in labels],
        output_dict=True, zero_division=0,
    )
    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        **cells,
        "confusion": cm.tolist(),
        "per_class": report,
    }


def _cv_scores(
    key: str,
    params: dict[str, Any],
    prep_result: dict[str, Any],
    labels: list[Any],
    positive: Any,
    is_binary: bool,
    folds: int,
    seed: int,
) -> dict[str, Any] | None:
    try:
        raw_model = _make_model(key, params, seed, len(prep_result["y_train"]))
        pipeline = prep.build_cv_pipeline(
            prep_result["config"], prep_result["numeric"], prep_result["categorical"], raw_model
        )
        if is_binary:
            scorers = {
                "Accuracy": make_scorer(accuracy_score),
                "Precision": make_scorer(precision_score, pos_label=positive, average="binary", zero_division=0),
                "Recall": make_scorer(recall_score, pos_label=positive, average="binary", zero_division=0),
                "F1-score": make_scorer(f1_score, pos_label=positive, average="binary", zero_division=0),
            }
        else:
            scorers = {
                "Accuracy": make_scorer(accuracy_score),
                "Precision": make_scorer(precision_score, average="macro", zero_division=0),
                "Recall": make_scorer(recall_score, average="macro", zero_division=0),
                "F1-score": make_scorer(f1_score, average="macro", zero_division=0),
            }
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_validate(
                pipeline,
                prep_result["train_raw"],
                prep_result["y_train"],
                cv=cv,
                scoring=scorers,
                error_score=np.nan,
            )
        out = {}
        for metric in scorers:
            values = np.asarray(scores[f"test_{metric}"], dtype=float)
            values = values[~np.isnan(values)]
            out[metric] = {
                "mean": float(values.mean()) if len(values) else None,
                "std": float(values.std()) if len(values) else None,
                "fold_values": [float(v) for v in values],
            }
        return out
    except Exception as exc:
        return {"error": str(exc)}


def run_classification(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    config: dict[str, Any],
    algorithms: list[str],
    params: dict[str, dict[str, Any]],
    test_size: float = 0.25,
    seed: int = 42,
    stratify: bool = True,
    positive_class: Any = None,
    cv_enabled: bool = False,
    cv_folds: int = 10,
    knn_curve_enabled: bool = True,
) -> dict[str, Any]:
    if not algorithms:
        return {"ok": False, "error": "Select at least one classification algorithm."}

    prep_result = prep.prepare_classification(
        df, target, features, config, test_size=test_size, random_state=seed, stratify=stratify
    )
    if not prep_result.get("ok"):
        return prep_result

    labels = prep_result["labels"]
    if len(labels) < 2:
        return {"ok": False, "error": "The target must contain at least two classes."}
    is_binary = len(labels) == 2
    if is_binary:
        if positive_class is None:
            positive_class = default_positive_class(labels)
        if positive_class is None or positive_class not in labels:
            positive_class = labels[-1]
    else:
        positive_class = None

    X_train = prep_result["X_train"]
    X_test = prep_result["X_test"]
    y_train = prep_result["y_train"]
    y_test = prep_result["y_test"]
    results: dict[str, Any] = {}
    run_warnings = list(prep_result["warnings"])

    for key in algorithms:
        params_for_algo = dict(params.get(key, {}))
        t0 = time.perf_counter()
        try:
            if key == "multinomial_nb":
                if np.nanmin(np.asarray(X_train, dtype=float)) < 0 or np.nanmin(np.asarray(X_test, dtype=float)) < 0:
                    results[key] = {
                        "key": key,
                        "name": CLASSIFIERS[key]["name"],
                        "error": (
                            "MultinomialNB requires non-negative features. The current "
                            "preprocessing produces negative values (scaling or negative raw "
                            "values). Set scaling to 'none' or exclude those features."
                        ),
                    }
                    continue
            model_notes: list[str] = []
            if key in ("c45", "cart"):
                model, prune_info, model_notes = _prune_tree(key, X_train, y_train, params_for_algo, seed)
                params_for_algo.update(prune_info)
            else:
                model = _make_model(key, params_for_algo, seed, len(y_train))

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_train, y_train)
                pred = model.predict(X_test)

            metrics = _metrics(y_test, pred, labels, positive_class, is_binary)
            elapsed = time.perf_counter() - t0

            details: dict[str, Any] = {}
            if key == "knn":
                details = {"n_neighbors": int(getattr(model, "n_neighbors", params_for_algo.get("n_neighbors", 5)))}
            elif key == "gaussian_nb":
                details = {
                    "priors": {str(c): float(p) for c, p in zip(model.classes_, model.class_prior_)},
                    "theta": pd.DataFrame(
                        model.theta_, index=[str(c) for c in model.classes_], columns=prep_result["feature_names"]
                    ).round(4).to_dict(),
                    "variance": pd.DataFrame(
                        model.var_, index=[str(c) for c in model.classes_], columns=prep_result["feature_names"]
                    ).round(4).to_dict(),
                }
            elif key == "multinomial_nb":
                details = {
                    "alpha": float(model.alpha),
                    "priors": {str(c): float(np.exp(p)) for c, p in zip(model.classes_, model.class_log_prior_)},
                    "feature_log_prob": pd.DataFrame(
                        model.feature_log_prob_,
                        index=[str(c) for c in model.classes_],
                        columns=prep_result["feature_names"],
                    ).round(4).to_dict(),
                }
            elif key in ("c45", "cart"):
                importances = sorted(
                    zip(prep_result["feature_names"], model.feature_importances_),
                    key=lambda item: item[1],
                    reverse=True,
                )[:12]
                details = {
                    "depth": int(model.get_depth()),
                    "leaves": int(model.get_n_leaves()),
                    "ccp_alpha": float(model.ccp_alpha),
                    "feature_importance": [(str(f), float(v)) for f, v in importances],
                    "criterion": "entropy" if key == "c45" else "gini",
                }

            viz_result: dict[str, Any] = {}
            if key in ("c45", "cart"):
                try:
                    tree_title = "C4.5-style tree (entropy, pruned)" if key == "c45" else "CART tree (gini, pruned)"
                    viz_result["tree_png"] = viz.tree_to_png(
                        model, prep_result["feature_names"], labels, tree_title
                    )
                except Exception as exc:
                    run_warnings.append(f"Tree drawing failed for {CLASSIFIERS[key]['short']}: {exc}")

            cv_result = None
            if cv_enabled:
                cv_result = _cv_scores(
                    key, params_for_algo, prep_result, labels, positive_class, is_binary,
                    folds=max(2, int(cv_folds)), seed=seed,
                )

            results[key] = {
                "key": key,
                "name": CLASSIFIERS[key]["name"],
                "short": CLASSIFIERS[key]["short"],
                "params": _clean_params(params_for_algo),
                "metrics": metrics,
                "predictions": [str(v) for v in pred],
                "y_test": [str(v) for v in y_test.tolist()],
                "test_index": [int(i) if isinstance(i, (int, np.integer)) else str(i) for i in prep_result["test_index"]],
                "time": float(elapsed),
                "details": details,
                "notes": model_notes,
                "cv": cv_result,
                "tree_png": viz_result.get("tree_png"),
                "labels": labels,
                "positive_class": positive_class,
                "is_binary": is_binary,
            }
        except Exception as exc:
            results[key] = {
                "key": key,
                "name": CLASSIFIERS[key]["name"],
                "short": CLASSIFIERS[key]["short"],
                "error": f"{type(exc).__name__}: {exc}",
            }

    valid = {k: v for k, v in results.items() if "error" not in v}
    if not valid:
        return {
            "ok": False,
            "error": "No algorithm could be trained. " + " | ".join(
                f"{v['name']}: {v['error']}" for v in results.values()
            ),
        }

    comparison = pd.DataFrame(
        {
            "Algorithm key": list(valid.keys()),
            "Model": [valid[name]["short"] for name in valid],
            "Accuracy": [valid[name]["metrics"]["Accuracy"] for name in valid],
            "Precision": [valid[name]["metrics"]["Precision"] for name in valid],
            "Recall": [valid[name]["metrics"]["Recall"] for name in valid],
            "F1-score": [valid[name]["metrics"]["F1-score"] for name in valid],
            "Time (s)": [valid[name]["time"] for name in valid],
        }
    ).set_index("Model", drop=True)

    knn_curve = None
    if knn_curve_enabled and "knn" in algorithms:
        curve_rows = []
        for kk in range(1, 11):
            try:
                knn_model = KNeighborsClassifier(n_neighbors=max(1, min(kk, len(y_train))))
                knn_model.fit(X_train, y_train)
                knn_pred = knn_model.predict(X_test)
                km = _metrics(y_test, knn_pred, labels, positive_class, is_binary)
                curve_rows.append(
                    {
                        "k": kk,
                        "Accuracy": km["Accuracy"],
                        "Precision": km["Precision"],
                        "Recall": km["Recall"],
                        "F1-score": km["F1-score"],
                    }
                )
            except Exception:
                continue
        if curve_rows:
            knn_curve = pd.DataFrame(curve_rows).set_index("k")

    test_counts = y_test.value_counts()
    baseline = float(test_counts.max() / max(len(y_test), 1))
    return {
        "ok": True,
        "task": "classification",
        "target": target,
        "features": prep_result["features"],
        "labels": labels,
        "is_binary": is_binary,
        "positive_class": positive_class,
        "results": results,
        "comparison": comparison,
        "knn_curve": knn_curve,
        "preprocessing": prep_result,
        "baseline": baseline,
        "test_distribution": {str(k): int(v) for k, v in test_counts.items()},
        "train_distribution": {str(k): int(v) for k, v in y_train.value_counts().items()},
        "warnings": run_warnings,
        "config": dict(config),
        "split": {"test_size": test_size, "seed": seed, "stratify": stratify},
        "cv_enabled": cv_enabled,
        "cv_folds": cv_folds if cv_enabled else None,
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
        else:
            clean[k] = v
    return clean


def compare_from_results(result: dict[str, Any]) -> pd.DataFrame:
    return result["comparison"].copy()

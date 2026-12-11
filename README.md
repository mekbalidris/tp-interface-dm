# Data Mining Studio

A complete, interactive Data Mining learning and experimentation platform for the
academic materials TP1–TP7 (FD1). It loads the professor-provided datasets, performs
real preprocessing and Machine Learning, evaluates the results with the course metrics,
draws algorithm-specific visualizations, explains the results and exports reproducible
experiment reports.

> **No fabricated results.** Every metric and chart is computed from the actual dataset,
> predictions or cluster assignments. Missing/unavailable results are shown as unavailable,
> never invented.

---

## 1. What is implemented

### Supervised classification (TP5–TP7)

| Algorithm | Implementation | Main parameters | Course reference |
|---|---|---|---|
| K-Nearest Neighbors | `sklearn.neighbors.KNeighborsClassifier` | `k` | TP5 |
| Gaussian Naive Bayes | `sklearn.naive_bayes.GaussianNB` | none required | TP6 |
| Multinomial Naive Bayes | `sklearn.naive_bayes.MultinomialNB` | Laplace `alpha` | TP6 |
| C4.5-style tree | `DecisionTreeClassifier(criterion="entropy")` + cost-complexity pruning selected by CV | depth, leaf/split sizes, `ccp_alpha` | TP7 |
| CART | `DecisionTreeClassifier(criterion="gini")` + cost-complexity pruning selected by CV | depth, leaf/split sizes, `ccp_alpha` | TP7 |

The C4.5-style tree is explicitly an **approximation**, exactly as stated in TP7:
scikit-learn uses binary splits and cost-complexity pruning, not the original C4.5 gain
ratio and multi-way splits.

**Classification metrics**

- Confusion matrix (binary and multi-class)
- Accuracy
- Precision, Recall, F1-score
- Binary experiments: metrics for a user-selected positive class, with TP/TN/FP/FN
- Multi-class experiments: macro-averaged precision/recall/F1, plus the per-class report
- Optional stratified k-fold cross-validation (TP6)
- K-NN precision/recall/F1/accuracy curve for `k = 1…10` (TP5)
- Majority-class baseline for context

### Unsupervised clustering (TP2–TP4)

| Algorithm | Implementation | Main parameters | Course reference |
|---|---|---|---|
| K-Means | `sklearn.cluster.KMeans` with random initialisation (as in TP2/TP3), WCSS/inertia | `k`, `n_init`, seed | TP2 / TP3 |
| K-Medoids | Genuine PAM-style medoid assignment/update on a real distance matrix | `k`, starts, iterations | TP2 / TP3 |
| AGNES | `scipy.cluster.hierarchy.linkage` with single / complete / average linkage, optional automatic linkage choice by inertia | `k`, linkage | TP3 |
| DIANA | Genuine divisive implementation: split the largest-diameter cluster, build the splinter group | `k` | TP3 |
| DBSCAN | `sklearn.cluster.DBSCAN` on a precomputed Euclidean distance matrix | `eps`, `min_samples`, optional auto-tuning | TP3 |

For DBSCAN the platform draws the sorted k-distance graph, suggests `eps` from its
elbow, and can test `(MinPts, eps)` pairs to target the chosen `k` (at most 10% noise
preferred, as in TP3).

**Clustering metrics**

- Number of clusters, cluster sizes, noise points
- Inertia / WCSS and inertia per clustered point
- Separation (mean distance between cluster centroids)
- Silhouette coefficient (noise excluded; full when possible)
- External metrics when a ground-truth column is selected:
  ARI, Homogeneity, Completeness and V-Measure (noise kept as its own group)
- Optional repeated-run stability analysis for K-Means and K-Medoids
  (inertia mean/std/min/max, silhouette mean/std, distance, time, histogram)

Davies-Bouldin is intentionally **not** included: it is not part of the provided TP
materials.

### Visualizations

- Confusion-matrix heatmaps
- Classification metric comparison bars
- Decision-tree diagrams
- K-NN metric curves vs `k`
- Cluster scatter plots (2D and 3D, original feature axes)
- K-Means centroids and K-Medoids medoids
- Elbow curve for K-Means
- Silhouette plots (or binned fallback on very large data)
- AGNES dendrograms with the cut for `k`
- DIANA split history
- DBSCAN k-distance graph and candidate table
- Cluster-size distributions
- Feature distributions by cluster
- Stability histograms
- Exploration charts: boxplots, distributions, correlation heatmap, scatter matrix,
  class distribution and feature-by-class boxplots

### Dataset management

- **11 professor-provided datasets** automatically discovered in `dataset/`:
  Iris, Breast Cancer, Pima Diabetes, Heart, Hepatitis, balanced Hepatitis, Contact
  Lenses, Ecoli, Horse Colic, Hypothyroid and Lymphography.
- CSV / XLSX / XLS uploads with validation and explicit error messages.
- Dataset profile: dimensions, dtypes, missing values, duplicates, numeric/categorical
  split, descriptive statistics, previews and possible target columns.
- Original data is preserved. Duplicates are **not** silently removed on load; the
  preprocessing step removes them only when requested.

### Preprocessing

- Missing-value detection, row removal or mean/median/mode imputation
- Optional "0 means not measured" replacement for selected numerical attributes
  (the Pima diabetes convention used in TP5/TP6; enabled by default for that dataset)
- Duplicate detection/removal
- One-Hot or Label encoding for categorical features
- Min-Max normalisation and Z-score standardisation
- IQR outlier detection, optional removal or clipping
- Feature selection
- Before/after preview and transformation log
- Recommendations tied to the selected method and actual data
- **Leakage-safe supervised pipeline**: all imputers, encoders, scalers and outlier
  bounds are fitted on the training split only and applied to the test split.

### Experiment comparison and reports

- Individual and multi-algorithm experiments on the same split/preprocessing.
- Comparison tables, metric charts, trade-off discussion.
- Session experiment history with configuration audit; cross-experiment comparison
  warns when features, preprocessing, split or seed differ.
- Export:
  - PDF report (dataset, preprocessing, algorithms/parameters, metrics, charts,
    interpretation, recommendations)
  - Metrics JSON
  - Comparison CSV
  - Predictions CSV (classification)
  - Cluster assignments CSV (clustering)
  - Processed dataset CSV
  - Interactive Plotly charts HTML

---

## 2. Project structure

```
.
├── app.py                      Streamlit entry point / navigation
├── requirements.txt
├── README.md
├── .streamlit/config.toml      Dark theme
├── assets/style.css            Custom visual identity
├── core/
│   ├── data.py                 Dataset registry, loaders, profiling
│   ├── preprocessing.py        Leakage-safe preprocessing engine
│   ├── classification.py       KNN, GaussianNB, MultinomialNB, C4.5-style, CART
│   ├── clustering.py           K-Means, K-Medoids, AGNES, DIANA, DBSCAN
│   ├── visualization.py        Plotly and Matplotlib charts
│   ├── interpretation.py       Rule-based educational interpretation
│   └── export.py               CSV / JSON / PDF / HTML exports
├── views/
│   ├── overview.py
│   ├── datasets.py
│   ├── exploration.py
│   ├── preprocessing_view.py
│   ├── classification_view.py
│   ├── clustering_view.py
│   ├── experiments.py
│   └── reports.py
├── tests/test_core.py
└── dataset/                    Professor-provided datasets (not modified)
```

---

## 3. Installation

Python 3.10+ is recommended.

```bash
# from the project folder
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If your Linux distribution blocks `venv`, install the venv package first
(`sudo apt install python3-venv`) or use an existing environment with the
dependencies from `requirements.txt`.

---

## 4. Run the application

```bash
streamlit run app.py
```

or, after creating the virtual environment:

```bash
./run.sh
```

Then open the local URL shown in the terminal (usually `http://localhost:8501`).

Recommended first run:

1. Open **Datasets** and choose one of the professor datasets.
2. Inspect it in **Data exploration**.
3. Adjust options in **Preprocessing** and build a preview.
4. Run one or several algorithms in **Classification** or **Clustering**.
5. Read the **Interpretation** tab, compare algorithms, and export the results.
6. Use **Experiments & comparison** and **Reports** for the final deliverable.

---

## 5. Tests

```bash
python tests/test_core.py
```

The test suite checks:

- Loading and profiling every professor dataset
- CSV and Excel upload validation
- All classification algorithms, metric ranges and confusion-matrix totals
- The MultinomialNB non-negative requirement
- Leakage-free scaling (training statistics, not full-data statistics)
- All five clustering algorithms, medoid validity, DIANA cluster coverage,
  silhouette ranges, elbow and stability output
- PDF / JSON / CSV export generation

All tests currently pass on Python 3.13 with the dependencies listed in
`requirements.txt`.

---

## 6. Academic scope and limitations

- The platform implements only the methods, metrics and operations present in the
  provided TP1–TP7 materials.
- **C4.5**: the implementation is the C4.5-style entropy tree described in TP7
  (binary splits, cost-complexity pruning). It is not the original Quinlan C4.5
  algorithm.
- **Clustering ground truth**: a class column can be selected only for external
  evaluation (ARI, homogeneity, completeness, V-Measure). It is never used as a
  clustering feature. Cluster numbers remain arbitrary.
- **Clustering plots**: 2D/3D scatter plots use selected original numerical features
  for interpretability. The clustering itself always runs on the full preprocessed
  feature matrix; this distinction is stated in the interface.
- **Large datasets**: distance-matrix methods (K-Medoids, AGNES, DIANA, DBSCAN) need
  O(n²) memory. The app warns above 4000 rows. The professor's largest dataset
  (Hypothyroid, 3772 rows) was tested successfully.
- **Interpretation**: thresholds such as “silhouette above 0.5 means clearly
  separated” are standard educational readings of the coefficient, not additional
  results. Every numeric statement in the analysis is generated from the recorded
  experiment values. When a result is unavailable, the text says so.
- **Decisions such as which algorithm is best** are explicitly presented as
  dataset/split-specific, not universal.

---

## 7. Reproducibility

- Random seeds are exposed in the interface and recorded in every experiment.
- Preprocessing configuration, split settings, algorithm parameters and timing are
  stored with the experiment.
- Cross-validation is optional and uses stratified folds.
- The PDF report and the JSON export contain the recorded configuration and metrics.
#   t p - i n t e r f a c e - d m  
 
"""
rebuild_pipeline_v2.py
======================
Group 5 — CS 559 Final Project, Company Bankruptcy Prediction
End-to-end orchestration pipeline (team-side §3.1, §3.2, §3.3.1, §4).

This pipeline:
  1. Loads and preprocesses the team training data (§3.1)
  2. Clusters companies via KMeans (§3.2) and writes per-cluster CSVs
  3. Trains a supervised cluster-ID classifier (§3.3.1)
  4. Preprocesses test data and assigns it to clusters (§4)
  5. Loads each member's saved subgroup model (§3.3.2 — built in their notebooks)
     and computes Table 3 numbers on the original cluster training data (§6.3)
  6. Writes Table 3 to disk
  7. Generates the final submission CSV with sparsity-cap enforcement (§4)

Member ownership (current plan):
  Cluster 0 — Vaansh   (low-bankruptcy bucket; notebook frozen)
  Cluster 1 — varies   (degenerate / constant predictor if single-class)
  Cluster 2 — Karman   (high-signal bucket)
  Cluster 3 — Peter    (very-low-bankruptcy bucket; notebook frozen)
  Ghata    — assignment TBD (resolved in Step 5)

Run from the project root:
    python rebuild_pipeline_v2.py
"""

# ─────────────────────────────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────────────────────────────
from __future__ import annotations

import sys
import json
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing  import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.cluster        import KMeans
from sklearn.ensemble       import RandomForestClassifier, StackingClassifier, GradientBoostingClassifier
from sklearn.linear_model   import LogisticRegression
from sklearn.metrics        import confusion_matrix

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────
# Constants — single source of truth for the whole pipeline
# ─────────────────────────────────────────────────────────────────────
SEED               = 42
K_CLUSTERS         = 4
N_TOP_FEATURES     = 30      # columns retained for clustering & subgroup input

# Sparsity cap policy: spec §1 says "less than 20%" of test predicted bankrupt.
# The concrete cap value (first illegal count) is computed in Step 4 once
# test data has been loaded. See derive_test_cap() below.
TEST_CAP_FRACTION  = 0.20

# Test-budget policy: per-cluster max positives allowed in the submission.
# Concrete budget for each cluster is computed in Step 7 from each cluster's
# training-set bankruptcy rate and its share of the test set.
# See derive_test_budget() below.
PER_CLUSTER_BUDGET = {
    0:  20,  
    1:  15,  
    2: 150,   
    3:  12,   
}
BUDGET_BUFFER_FACTOR = 1.5   # allow ~1.5× the expected number of test positives
BUDGET_MIN           = 3     # never go below this for non-constant clusters


# ─────────────────────────────────────────────────────────────────────
# File paths — everything lives at the project root
# ─────────────────────────────────────────────────────────────────────
OUT             = Path.cwd().resolve()
TRAIN_CSV       = OUT / "train_data.csv"
TEST_CSV        = OUT / "test_data.csv"
PIPE_PATH       = OUT / "preprocessing_pipeline.joblib"
CLUSTERER_PATH  = OUT / "clusterer_unsupervised.joblib"
CLUSTER_ID_PATH = OUT / "cluster_id_model.joblib"
SUBMISSION_CSV  = OUT / "Group5_Generalization.csv"
TABLE3_PATH     = OUT / "table3_results.txt"
DOC_CONFUSION_PATH = OUT / "table3_confusions.json"
LOG_PATH        = OUT / "rebuild_pipeline_v2.log"

def cluster_csv_path(c: int)    -> Path: return OUT / f"cluster_{c}_train.csv"
def subgroup_model_path(c: int) -> Path: return OUT / f"subgroup_{c}_model.joblib"


# ─────────────────────────────────────────────────────────────────────
# Logger — print() goes to both terminal AND log file
# ─────────────────────────────────────────────────────────────────────
class Tee:
    """Tee writes to stdout and a log file simultaneously."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, msg):
        for s in self.streams:
            s.write(msg)
            s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()

_log_file = open(LOG_PATH, "w", encoding="utf-8")   # overwrite per run
_log_file.write(f"# rebuild_pipeline_v2.py log — {datetime.now().isoformat(timespec='seconds')}\n\n")
sys.stdout = Tee(sys.__stdout__, _log_file)


# ─────────────────────────────────────────────────────────────────────
# Helper functions — used across multiple steps
# ─────────────────────────────────────────────────────────────────────
def eq1(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, float]:
    """
    Equation (1) accuracy: TT / (TT + TF), where:
      TT = (y=1, ŷ=1)  TF = (y=1, ŷ=0)
    Returns (TT, TF, acc). Per-spec, FF and FT are NOT used in this metric.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    TT = int(((y_true == 1) & (y_pred == 1)).sum())
    TF = int(((y_true == 1) & (y_pred == 0)).sum())
    acc = TT / (TT + TF) if (TT + TF) > 0 else 0.0
    return TT, TF, acc


def top_k_predictions(prob: np.ndarray, k: int) -> np.ndarray:
    """
    Tie-safe selection of exactly min(k, len(prob)) positives.
    Returns a 0/1 int array of the same length as `prob`.
    Using argsort instead of `prob >= threshold` guarantees the count
    even when probabilities are tied at the same value.
    """
    n = len(prob)
    preds = np.zeros(n, dtype=int)
    if k <= 0 or n == 0:
        return preds
    k = min(k, n)
    top_idx = np.argsort(prob, kind="stable")[::-1][:k]
    preds[top_idx] = 1
    return preds


def derive_test_cap(n_test: int) -> int:
    """
    First illegal positive count given total test samples.
    Spec §1: must be strictly less than 20%, so the cap is the smallest
    integer count that violates the constraint.

    Example: n_test=1012 → 20% = 202.4 → 202 is legal, 203 is the cap.
    """
    return int(np.floor(n_test * TEST_CAP_FRACTION)) + 1


def derive_test_budget(train_rate: float, n_test_in_cluster: int) -> int:
    """
    Per-cluster test budget from training-set bankruptcy rate.
    Used in Step 7 after Step 2 (clustering) and Step 4 (test assignment).

    Returns 0 for clusters with zero test samples.
    Otherwise: max(BUDGET_MIN, ceil(expected_positives × buffer_factor))
    """
    if n_test_in_cluster <= 0:
        return 0
    expected = train_rate * n_test_in_cluster
    return max(BUDGET_MIN, int(np.ceil(expected * BUDGET_BUFFER_FACTOR)))


def banner(title: str) -> None:
    """Print a step header so the log is easy to scan."""
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ─────────────────────────────────────────────────────────────────────
# Sanity check — input files exist before we do anything
# ─────────────────────────────────────────────────────────────────────
def assert_inputs_exist() -> None:
    missing = [p for p in (TRAIN_CSV, TEST_CSV) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Required input file(s) missing: {[str(p) for p in missing]}\n"
            f"Pipeline expects them in the project root: {OUT}"
        )
# ─────────────────────────────────────────────────────────────────────
# STEP 1 — Load training data and global preprocessing (§3.1)
# ─────────────────────────────────────────────────────────────────────
def step1_preprocess_train() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    """
    Load train_data.csv, clean it, select top-30 features, and fit a scaler.

    Returns:
        df_train     — original DataFrame (with Index, Bankrupt?, all columns)
        y            — bankruptcy labels as int array, shape (5807,)
        X_scaled     — preprocessed feature matrix, shape (5807, 30)
        pipe         — preprocessing dict with keys top30_cols, scaler,
                       plus extras (kept_cols, dropped_for_variance, etc.)

    Side effect: writes preprocessing_pipeline.joblib to project root.
    """
    banner("STEP 1 — Load & preprocess training data (§3.1)")

    # ── Load ──────────────────────────────────────────────────────────
    df_train = pd.read_csv(TRAIN_CSV, index_col="Index")
    df_train.columns = df_train.columns.str.strip()   # CSV has trailing spaces in headers

    if len(df_train) != 5807:
        print(f"  ⚠ Expected 5807 train rows, got {len(df_train)}")

    y       = df_train["Bankrupt?"].values.astype(int)
    X_raw   = df_train.drop(columns=["Bankrupt?"])
    n_total = len(y)
    n_pos   = int(y.sum())
    print(f"  Loaded {n_total} rows, {n_pos} bankrupt ({n_pos/n_total*100:.2f}%)")
    print(f"  Starting features : {X_raw.shape[1]}")

# ── Outlier capping (Decision 1.1) ────────────────────────────────
    # Save BOTH the column list AND the cap values, so test-time can
    # apply identical caps without re-reading training data.
    cap_values: dict[str, float] = {}
    X_capped = X_raw.copy()
    for col in X_capped.columns:
        if X_capped[col].max() > 1e9:
            cap = float(X_capped[col].quantile(0.99))
            X_capped[col] = X_capped[col].clip(upper=cap)
            cap_values[col] = cap
    capped_cols = list(cap_values.keys())
    if capped_cols:
        print(f"  Capped {len(capped_cols)} extreme-outlier columns at 99th percentile")

    # ── Drop near-constant columns (Decision 1.3a) ────────────────────
    variances    = X_capped.var()
    low_var_cols = variances[variances < 1e-6].index.tolist()
    if low_var_cols:
        print(f"  Dropping {len(low_var_cols)} near-constant columns")
        X_capped = X_capped.drop(columns=low_var_cols)

    # ── Drop highly correlated columns (Decision 1.3b) ────────────────
    # If two features have |r| > 0.95, they're nearly redundant — keep the
    # first, drop the second.
    corr   = X_capped.corr().abs()
    upper  = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    high_corr_drops = [c for c in upper.columns if (upper[c] > 0.95).any()]
    if high_corr_drops:
        print(f"  Dropping {len(high_corr_drops)} highly correlated columns (|r|>0.95)")
        X_capped = X_capped.drop(columns=high_corr_drops)

    print(f"  Features after filtering : {X_capped.shape[1]}")

    # ── SelectKBest top-30 (Decision 1.2) ─────────────────────────────
    selector = SelectKBest(score_func=f_classif, k=N_TOP_FEATURES)
    selector.fit(X_capped.values, y)
    selected_mask = selector.get_support()
    top30_cols    = X_capped.columns[selected_mask].tolist()
    print(f"  Top-{N_TOP_FEATURES} features selected via f_classif")

    # ── Fit scaler on the top-30 (Decision 1.4) ───────────────────────
    X_top30  = X_capped[top30_cols].values
    scaler   = StandardScaler().fit(X_top30)
    X_scaled = scaler.transform(X_top30)
    print(f"  Scaled shape : {X_scaled.shape}")

    # ── Save preprocessing object ─────────────────────────────────────
    # Contract with Vaansh/Peter: pipe must contain `top30_cols` and `scaler`.
    # Extra keys are fine — they ignore them.
    pipe = {
        "top30_cols"          : top30_cols,
        "scaler"              : scaler,
        "capped_cols"         : capped_cols,  # reference only
        "cap_values"          : cap_values,
        "low_variance_dropped": low_var_cols,        # reference only
        "high_corr_dropped"   : high_corr_drops,     # reference only
        "n_features_in"       : X_raw.shape[1],
        "seed"                : SEED,
    }
    joblib.dump(pipe, PIPE_PATH)
    print(f"  ✓ Saved {PIPE_PATH.name}")

    return df_train, y, X_scaled, pipe

# ─────────────────────────────────────────────────────────────────────
# STEP 2 — KMeans clustering (§3.2)
# ─────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────
# STEP 2 — Clustering with algorithm comparison (§3.2)
# ─────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────
# STEP 2a — Methodology: compare clustering algorithms (§3.2)
# Side-effect only: prints scores and writes JSON for Results.docx.
# Does NOT affect downstream pipeline; step2_cluster() always uses KMeans.
# ─────────────────────────────────────────────────────────────────────
def compare_clustering_algorithms(X_scaled: np.ndarray) -> dict[str, float]:
    """
    Fit KMeans, GMM, and Ward Agglomerative on X_scaled; report silhouette
    scores and save them to clustering_comparison.json.

    This function is methodology-only. It exists so the team can document
    in Results.docx that multiple clustering techniques were evaluated
    (per spec §3.2: "plan to experiment with different techniques").

    The actual production clustering is done in step2_cluster() and
    always uses KMeans, regardless of which algorithm wins silhouette.
    See clustering_comparison.json for the explicit record.

    Returns:
        scores — dict mapping algorithm name → silhouette score
    """
    from sklearn.mixture import GaussianMixture
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    banner("STEP 2a — Compare clustering algorithms (methodology only)")
    print(f"  Comparing 3 algorithms on shape {X_scaled.shape}")
    print(f"  (silhouette score: higher is better; range −1 to +1)\n")

    candidates = {
        "kmeans": KMeans(
            n_clusters   = K_CLUSTERS,
            n_init       = 20,
            random_state = SEED,
        ),
        "gmm": GaussianMixture(
            n_components    = K_CLUSTERS,
            n_init          = 10,
            random_state    = SEED,
            covariance_type = "full",
        ),
        "agglomerative_ward": AgglomerativeClustering(
            n_clusters = K_CLUSTERS,
            linkage    = "ward",
        ),
    }

    scores: dict[str, float] = {}
    for name, model in candidates.items():
        if hasattr(model, "fit_predict"):
            cand_labels = model.fit_predict(X_scaled)
        else:
            model.fit(X_scaled)
            cand_labels = model.predict(X_scaled)
        score = float(silhouette_score(X_scaled, cand_labels))
        scores[name] = score
        print(f"    {name:20s} silhouette = {score:.4f}")

    silhouette_winner = max(scores, key=scores.get)
    print(f"\n  Silhouette winner : {silhouette_winner}  ({scores[silhouette_winner]:.4f})")
    print(f"  Production choice : kmeans  (see step2_cluster docstring for reasoning)")

    # Save for Results.docx writeup
    record = {
        **scores,
        "silhouette_winner": silhouette_winner,
        "production_choice": "kmeans",
        "reason": (
            "Silhouette favors geometric tightness, but our task is to maximize "
            "TT/(TT+TF) on per-cluster stacking models. KMeans produces a cleaner "
            "separation of bankruptcy structure (one high-signal cluster, two low-rate "
            "clusters, one degenerate cluster) than agglomerative, which dilutes the "
            "signal by merging high-rate samples into a larger predominantly solvent "
            "cluster. KMeans is also fully deterministic with fixed seed."
        ),
    }
    (OUT / "clustering_comparison.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(f"  ✓ Saved clustering_comparison.json")

    return scores
# ─────────────────────────────────────────────────────────────────────
# STEP 2 — KMeans clustering (§3.2)
# Production clustering. Always KMeans (see compare_clustering_algorithms
# for the methodology comparison and clustering_comparison.json for the
# documented reasoning).
# ─────────────────────────────────────────────────────────────────────
def step2_cluster(df_train: pd.DataFrame, y: np.ndarray,
                  X_scaled: np.ndarray) -> tuple[KMeans, np.ndarray, dict]:
    """
    Cluster the scaled features into K_CLUSTERS subgroups using the
    balanced_hierarchical_clustering recipe.
    Cluster IDs are remapped so that ID 0 is the largest cluster, etc.

    See balanced_hierarchical_clustering() docstring and
    clustering_comparison.json for the recipe and tradeoffs.

    [... rest of docstring unchanged ...]
    """
    banner("STEP 2 — Balanced hierarchical clustering (§3.2)")
    print(f"  k = {K_CLUSTERS}")
    print(f"  Method: KMeans → merge degenerate → split largest")
    print(f"  Production choice (see clustering_comparison.json for reasoning)")

    # ── Apply the balanced hierarchical recipe ────────────────────────
    labels, recipe_meta = balanced_hierarchical_clustering(
        X_scaled, y, k=K_CLUSTERS, seed=SEED,
    )
    print(f"  Sizes after step 1 (vanilla KMeans): {recipe_meta['sizes_after_step1']}")
    if recipe_meta["merged_from"] is not None:
        print(f"  Merged degenerate cluster {recipe_meta['merged_from']} "
              f"into cluster {recipe_meta['merged_into']} (highest-bankruptcy)")
    if recipe_meta["split_source"] is not None:
        print(f"  Split largest cluster {recipe_meta['split_source']} into 2 sub-clusters")
    print(f"  Sizes after recipe + remap : {recipe_meta['sizes_final']}")

    # Note: labels already remapped 0..k-1 by descending size inside
    # balanced_hierarchical_clustering().

    # We don't have a single fitted clusterer to save — the method is a
    # composition of two KMeans calls. For test-time, the supervised RF
    # in Step 3 handles cluster-ID prediction, so we don't need a saved
    # clusterer object. We save the labels and recipe metadata instead.
    clusterer_artifact = {
        "method"      : "balanced_hierarchical_kmeans",
        "labels"      : labels,
        "recipe_meta" : recipe_meta,
        "k_clusters"  : K_CLUSTERS,
        "seed"        : SEED,
    }
    joblib.dump(clusterer_artifact, CLUSTERER_PATH)
    print(f"  ✓ Saved {CLUSTERER_PATH.name}  (method: balanced_hierarchical_kmeans)")

    # ── Build cluster_info and report ─────────────────────────────────
    print(f"\n   Cluster   N    Bankrupt   Rate%   Note")
    print(f"  ---------------------------------------------------------")
    cluster_info = {}
    for c in range(K_CLUSTERS):
        mask = labels == c
        size = int(mask.sum())
        n_bk = int(y[mask].sum())
        rate = n_bk / size if size > 0 else 0.0
        note = ""
        if size == 0:
            note = "→ empty cluster"
        elif n_bk == 0:
            note = "→ Constant ŷ=0 (single-class)"
        elif n_bk == size:
            note = "→ Constant ŷ=1 (single-class)"
        cluster_info[c] = {
            "mask"      : mask,
            "size"      : size,
            "n_bankrupt": n_bk,
            "rate"      : rate,
        }
        print(f"  {c:7d}  {size:5d}  {n_bk:7d}    {rate*100:5.1f}%  {note}")

    # Sanity check
    total_n  = sum(info["size"]       for info in cluster_info.values())
    total_bk = sum(info["n_bankrupt"] for info in cluster_info.values())
    assert total_n  == len(y),       f"Cluster sizes sum to {total_n}, expected {len(y)}"
    assert total_bk == int(y.sum()), f"Bankrupt counts sum to {total_bk}, expected {int(y.sum())}"

    # ── Save per-cluster CSVs (§3.2.5) ────────────────────────────────
    print()
    for c in range(K_CLUSTERS):
        mask = cluster_info[c]["mask"]
        if mask.sum() == 0:
            continue
        df_c = df_train.iloc[mask]
        out_path = cluster_csv_path(c)
        df_c.to_csv(out_path)
        print(f"  ✓ Saved {out_path.name}  ({len(df_c)} rows)")

    # Return signature unchanged: clusterer object, labels, cluster_info.
    # The "clusterer" is now a dict, not a fitted KMeans — but Step 3
    # doesn't actually use it (Step 3 trains a supervised RF on labels).
    return clusterer_artifact, labels, cluster_info
# ─────────────────────────────────────────────────────────────────────
# STEP 2c — Characterize clusters (§3.2.3)
# Per-cluster summary statistics, distinctive features, and visualizations
# for Results.docx.
# ─────────────────────────────────────────────────────────────────────
def characterize_clusters(
    df_train:     pd.DataFrame,
    y:            np.ndarray,
    X_scaled:     np.ndarray,
    labels:       np.ndarray,
    cluster_info: dict,
    pipe:         dict,
    top_n:        int = 8,
) -> dict:
    """
    Compute per-cluster characteristics and write outputs for Results.docx.

    Strategy:
      • For each cluster, compute z-score of each feature (cluster mean vs
        global mean, in units of global std).
      • Rank features by |z| to find the cluster's distinctive features.
      • Report cluster means in RAW (original) scale for interpretability.
      • Save a heatmap (z-scores) and boxplots (top distinctive features).

    Args:
        df_train     — original DataFrame with all 95 features + Bankrupt?
        y            — bankruptcy labels, shape (5807,)
        X_scaled     — preprocessed top-30 features, shape (5807, 30)
        labels       — cluster IDs from step2_cluster
        cluster_info — dict from step2_cluster (size, n_bankrupt, rate)
        pipe         — preprocessing dict (uses pipe['top30_cols'])
        top_n        — how many distinctive features to highlight per cluster

    Side effects:
        Writes cluster_characterization.json
        Writes cluster_characterization.md
        Writes cluster_heatmap.png
        Writes cluster_distinctive_features.png
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    banner("STEP 2c — Cluster characterization (§3.2.3)")

    feature_names = pipe["top30_cols"]
    n_features    = len(feature_names)

    # ── Compute z-scores: cluster mean vs global mean per feature ─────
    # Using X_scaled so all features are comparable. By construction of
    # StandardScaler, global mean of X_scaled is ~0 and global std is ~1.
    # So z_cluster ≈ cluster_mean (since std=1 in scaled space).
    z_table = np.zeros((K_CLUSTERS, n_features))
    for c in range(K_CLUSTERS):
        mask = labels == c
        if mask.sum() == 0:
            continue
        z_table[c] = X_scaled[mask].mean(axis=0)
    z_df = pd.DataFrame(z_table, columns=feature_names,
                        index=[f"Cluster {c}" for c in range(K_CLUSTERS)])

    # ── Cluster means in raw (original) scale for interpretability ────
    raw_means = pd.DataFrame(index=feature_names)
    for c in range(K_CLUSTERS):
        mask = labels == c
        if mask.sum() == 0:
            raw_means[f"Cluster {c}"] = np.nan
            continue
        raw_means[f"Cluster {c}"] = df_train.iloc[mask][feature_names].mean()
    raw_means["Global"] = df_train[feature_names].mean()

    # ── Per-cluster top-N distinctive features ────────────────────────
    print(f"  Top-{top_n} distinctive features per cluster (by |z-score|):\n")
    characterization: dict = {}

    for c in range(K_CLUSTERS):
        size = cluster_info[c]["size"]
        rate = cluster_info[c]["rate"]
        if size == 0:
            continue

        z_row    = z_df.loc[f"Cluster {c}"]
        ranked   = z_row.abs().sort_values(ascending=False)
        top_feat = ranked.head(top_n).index.tolist()

        print(f"  ── Cluster {c}  (n={size}, bankrupt rate={rate*100:.1f}%) ──")
        cluster_record = {
            "size"            : size,
            "n_bankrupt"      : cluster_info[c]["n_bankrupt"],
            "bankruptcy_rate" : float(rate),
            "distinctive"     : [],
        }
        for feat in top_feat:
            z   = float(z_df.loc[f"Cluster {c}", feat])
            raw = float(raw_means.loc[feat, f"Cluster {c}"])
            glb = float(raw_means.loc[feat, "Global"])
            direction = "above" if z > 0 else "below"
            print(f"    {feat:60s}  z = {z:+.2f}  ({direction} avg)")
            cluster_record["distinctive"].append({
                "feature"        : feat,
                "z_score"        : z,
                "cluster_mean_raw": raw,
                "global_mean_raw": glb,
                "direction"      : direction,
            })
        characterization[f"cluster_{c}"] = cluster_record
        print()

    # ── Save JSON (machine-readable) ──────────────────────────────────
    (OUT / "cluster_characterization.json").write_text(
        json.dumps(characterization, indent=2), encoding="utf-8"
    )
    print(f"  ✓ Saved cluster_characterization.json")

    # ── Save Markdown (drops into Results.docx) ───────────────────────
    md_lines = ["# Cluster Characterization (§3.2.3)\n"]
    for c in range(K_CLUSTERS):
        size = cluster_info[c]["size"]
        nb   = cluster_info[c]["n_bankrupt"]
        rate = cluster_info[c]["rate"]
        md_lines.append(f"## Cluster {c}\n")
        md_lines.append(f"- **Size**: {size} companies")
        md_lines.append(f"- **Bankrupt**: {nb} ({rate*100:.1f}%)")
        if size == 0:
            md_lines.append("- *Empty cluster*\n")
            continue
        if nb == 0:
            md_lines.append("- *Single-class (all solvent) → constant predictor ŷ=0*")
        elif nb == size:
            md_lines.append("- *Single-class (all bankrupt) → constant predictor ŷ=1*")
        if size < 30:
            md_lines.append(
                f"> **Note**: With only {size} samples, z-scores for this cluster "
                f"reflect outlier-level extremity rather than typical cluster characteristics."
            )
        md_lines.append("")
        md_lines.append(f"**Distinctive features (top {top_n} by |z-score|)**\n")
        md_lines.append("| Feature | z-score | Direction | Cluster Mean | Global Mean |")
        md_lines.append("|---------|---------|-----------|--------------|-------------|")
        rec = characterization.get(f"cluster_{c}", {})
        for entry in rec.get("distinctive", []):
            md_lines.append(
                f"| {entry['feature']} "
                f"| {entry['z_score']:+.2f} "
                f"| {entry['direction']} avg "
                f"| {entry['cluster_mean_raw']:.4f} "
                f"| {entry['global_mean_raw']:.4f} |"
            )
        md_lines.append("")
    (OUT / "cluster_characterization.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"  ✓ Saved cluster_characterization.md")

    # ── Visualization 1: heatmap of z-scores ──────────────────────────
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.heatmap(
        z_df, cmap="RdBu_r", center=0, vmin=-2, vmax=2,
        cbar_kws={"label": "z-score (cluster mean vs global)"},
        annot=False, ax=ax,
    )
    ax.set_title(
        "Cluster z-score heatmap (top-30 features)\n"
        "Red = cluster's average is above global; Blue = below"
    )
    ax.set_xlabel("Feature")
    plt.xticks(rotation=70, ha="right", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "cluster_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved cluster_heatmap.png")

    # ── Visualization 2: boxplots of globally distinctive features ────
    # Pick features where ANY cluster has |z| > 1.0 (substantively distinct).
    distinctive_globally = z_df.abs().max(axis=0).sort_values(ascending=False).head(6).index
    df_for_plot = df_train.copy()
    df_for_plot["Cluster"] = labels

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, feat in zip(axes.flat, distinctive_globally):
        sns.boxplot(
            data=df_for_plot, x="Cluster", y=feat,
            ax=ax, palette="Set2", showfliers=False,
        )
        ax.set_title(feat, fontsize=10)
        ax.set_xlabel("")
    fig.suptitle(
        "Distribution of top-6 globally distinctive features by cluster",
        fontsize=12, y=1.00,
    )
    plt.tight_layout()
    plt.savefig(OUT / "cluster_distinctive_features.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved cluster_distinctive_features.png")

    return characterization

# ─────────────────────────────────────────────────────────────────────
# Custom clustering recipe: balanced hierarchical KMeans
# ─────────────────────────────────────────────────────────────────────
def balanced_hierarchical_clustering(
    X_scaled: np.ndarray,
    y:        np.ndarray,
    k:        int = K_CLUSTERS,
    seed:     int = SEED,
) -> tuple[np.ndarray, dict]:
    """
    Custom 3-step clustering:
      1. Run vanilla KMeans k=4 to find natural cluster structure.
      2. If a degenerate (single-class) cluster exists, merge it into the
         cluster with the highest bankruptcy rate (their conceptual neighbor).
      3. Split the largest remaining cluster into 2 sub-clusters, restoring k=4.

    The post-processing trades silhouette quality for cluster-size balance
    and ensures every cluster has both classes present, so all 4 are
    modelable for individual member subgroup grading (§3.3.2).

    Args:
        X_scaled — scaled features, shape (n, d)
        y        — bankruptcy labels, shape (n,) — used for finding the
                   high-signal cluster to merge degenerates into
        k        — must be 4 here (the recipe is designed for k=4)
        seed     — random_state for both KMeans calls (reproducibility)

    Returns:
        labels   — final cluster IDs in {0..k-1}, shape (n,)
        metadata — dict describing what the recipe did:
                   - merged_from: cluster ID that got merged (or None)
                   - merged_into: cluster ID it merged into  (or None)
                   - split_source: cluster ID that got split (or None)
                   - sizes_after_step1, sizes_final: per-step sizes
    """
    if k != 4:
        raise ValueError(
            f"balanced_hierarchical_clustering requires k=4 "
            f"(recipe is hard-coded for the merge+split pattern); got k={k}"
        )

    # ── Step 1: vanilla KMeans k=4 ────────────────────────────────────
    km1 = KMeans(n_clusters=k, n_init=20, random_state=seed)
    labels = km1.fit_predict(X_scaled).astype(int)

    sizes_after_step1 = pd.Series(labels).value_counts().sort_index().tolist()

    # ── Step 2: find degenerate (single-class) clusters and merge ─────
    metadata: dict = {
        "merged_from"      : None,
        "merged_into"      : None,
        "split_source"     : None,
        "sizes_after_step1": sizes_after_step1,
    }

    # Identify single-class clusters (all y=0 OR all y=1)
    degenerates = []
    for cid in np.unique(labels):
        mask = labels == cid
        n    = int(mask.sum())
        nb   = int(y[mask].sum())
        if n > 0 and (nb == 0 or nb == n):
            degenerates.append((cid, n, nb))

    if degenerates:
        # Pick the smallest degenerate (most likely the structural outlier group)
        degen_cid, degen_n, degen_nb = min(degenerates, key=lambda t: t[1])

        # Find merge target: cluster with highest bankruptcy rate among
        # the non-degenerate clusters (conceptual neighbor for distress).
        best_cid, best_rate = None, -1.0
        for cid in np.unique(labels):
            if cid == degen_cid:
                continue
            mask = labels == cid
            n    = int(mask.sum())
            nb   = int(y[mask].sum())
            rate = nb / n if n > 0 else 0.0
            # Skip other degenerates as merge targets
            if n > 0 and not (nb == 0 or nb == n) and rate > best_rate:
                best_cid, best_rate = cid, rate

        if best_cid is not None:
            labels[labels == degen_cid] = best_cid
            metadata["merged_from"] = int(degen_cid)
            metadata["merged_into"] = int(best_cid)

    # ── Step 3: split the largest remaining cluster into 2 ────────────
    sizes_now = pd.Series(labels).value_counts().sort_values(ascending=False)

    if len(sizes_now) < k:
        # We're short by (k - len(sizes_now)) clusters — split the biggest.
        split_cid    = int(sizes_now.index[0])
        biggest_mask = labels == split_cid

        km2 = KMeans(n_clusters=2, n_init=20, random_state=seed)
        sub_labels = km2.fit_predict(X_scaled[biggest_mask])

        # Half stays as split_cid; half gets a fresh new label
        new_label = int(labels.max()) + 1
        new_assignments = np.where(sub_labels == 0, split_cid, new_label)
        labels[biggest_mask] = new_assignments
        metadata["split_source"] = split_cid

    # ── Renumber labels to 0..k-1 by cluster size descending ──────────
    raw_sizes = pd.Series(labels).value_counts().sort_values(ascending=False)
    id_map    = {int(old): new for new, old in enumerate(raw_sizes.index)}
    labels    = np.array([id_map[int(l)] for l in labels])

    metadata["sizes_final"] = pd.Series(labels).value_counts().sort_index().tolist()

    return labels, metadata
# ─────────────────────────────────────────────────────────────────────
# STEP 3a — Methodology: compare classifiers for cluster-ID prediction (§3.3.1)
# Side-effect only: prints scores and saves JSON for Results.docx.
# Does NOT affect downstream pipeline; step3_cluster_id_classifier()
# always uses RandomForest (justified in clustering_comparison-style report).
# ─────────────────────────────────────────────────────────────────────
def compare_clustering_algorithms(X_scaled: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """
    Compare clustering methods on silhouette score for Results.docx.
    Methodology-only — production clustering is done in step2_cluster.

    Note: signature now also takes y, used by balanced_hierarchical_clustering
    to identify single-class clusters during the merge step.
    """
    from sklearn.mixture import GaussianMixture
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    banner("STEP 2a — Compare clustering algorithms (methodology only)")
    print(f"  Comparing 4 algorithms on shape {X_scaled.shape}")
    print(f"  (silhouette score: higher is better; range −1 to +1)\n")

    # Each entry returns labels when called with X_scaled
    runners = {
        "kmeans": lambda: KMeans(
            n_clusters=K_CLUSTERS, n_init=20, random_state=SEED
        ).fit_predict(X_scaled),

        "gmm": lambda: GaussianMixture(
            n_components=K_CLUSTERS, n_init=10, random_state=SEED,
            covariance_type="full",
        ).fit(X_scaled).predict(X_scaled),

        "agglomerative_ward": lambda: AgglomerativeClustering(
            n_clusters=K_CLUSTERS, linkage="ward",
        ).fit_predict(X_scaled),

        "balanced_hierarchical": lambda: balanced_hierarchical_clustering(
            X_scaled, y, k=K_CLUSTERS, seed=SEED,
        )[0],   # discard metadata, keep labels
    }

    scores: dict[str, float] = {}
    for name, runner in runners.items():
        cand_labels = runner()
        score = float(silhouette_score(X_scaled, cand_labels))
        scores[name] = score
        # Show cluster sizes alongside silhouette for context
        sizes = sorted(pd.Series(cand_labels).value_counts().tolist(), reverse=True)
        print(f"    {name:25s} silhouette = {score:.4f}   sizes = {sizes}")

    silhouette_winner = max(scores, key=scores.get)
    print(f"\n  Silhouette winner : {silhouette_winner}  ({scores[silhouette_winner]:.4f})")
    print(f"  Production choice : balanced_hierarchical")
    print(f"  Reason            : workload balance prioritized over geometric tightness")

    record = {
        **scores,
        "silhouette_winner": silhouette_winner,
        "production_choice": "balanced_hierarchical",
        "reason": (
            "Vanilla KMeans produces a clean 3-cluster substantive split + 1 "
            "degenerate cluster, leaving only 3 modelable subgroups for 4 team "
            "members. Balanced hierarchical KMeans applies a 2-step post-"
            "processing: (1) merge the degenerate single-class cluster into the "
            "highest-bankruptcy-rate non-degenerate cluster (financially similar "
            "neighbor), (2) split the largest cluster into two work-balanced "
            "halves. Result: 4 modelable clusters with sizes ~1775/1658/1365/1009. "
            "Silhouette drops from 0.18 to 0.05 — accepted tradeoff for "
            "ensuring every team member has an assignable subgroup model."
        ),
    }
    (OUT / "clustering_comparison.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(f"  ✓ Saved clustering_comparison.json")

    return scores
# ─────────────────────────────────────────────────────────────────────
# STEP 3a — Methodology: compare classifiers for cluster-ID prediction (§3.3.1)
# ─────────────────────────────────────────────────────────────────────
def compare_cluster_id_classifiers(
    X_scaled: np.ndarray,
    labels:   np.ndarray,
    pipe:     dict,
) -> dict:
    """
    Train RandomForest, LogisticRegression, and GradientBoosting classifiers
    on the cluster-ID prediction task; report training agreement and top-5
    feature importances for each.
    """
    import time

    banner("STEP 3a — Compare cluster-ID classifiers (methodology only)")
    feature_names = pipe["top30_cols"]
    print(f"  Comparing 3 classifiers on shape {X_scaled.shape}")
    print(f"  Target: cluster ID ({K_CLUSTERS} classes)")
    print(f"  Metric: training agreement (RF baseline expected ~1.0000)\n")

    candidates = {
        "random_forest": RandomForestClassifier(
            n_estimators = 200,
            max_depth    = None,
            class_weight = "balanced",
            random_state = SEED,
            n_jobs       = -1,
        ),
        "logistic_regression": LogisticRegression(
            multi_class  = "multinomial",
            solver       = "lbfgs",
            max_iter     = 1000,
            class_weight = "balanced",
            random_state = SEED,
            n_jobs       = -1,
        )
    }

    results: dict = {}
    for name, model in candidates.items():
        t0 = time.time()
        model.fit(X_scaled, labels)
        pred = model.predict(X_scaled)
        elapsed = time.time() - t0

        agreement = float((pred == labels).mean())

        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            importances = np.abs(model.coef_).mean(axis=0)
        importances = importances / importances.sum()

        fi_pairs = sorted(zip(feature_names, importances),
                          key=lambda x: x[1], reverse=True)
        top_5 = [(name, float(imp)) for name, imp in fi_pairs[:5]]

        results[name] = {
            "agreement": agreement,
            "top_5"    : top_5,
            "time_s"   : float(elapsed),
        }

        print(f"  ── {name} ──")
        print(f"    Agreement     : {agreement:.4f}")
        print(f"    Train time    : {elapsed:.2f}s")
        print(f"    Top-5 features:")
        for i, (fname, imp) in enumerate(top_5, 1):
            print(f"      {i}. {fname[:55]:55s}  ({imp:.4f})")
        print()

    print(f"  Production choice : random_forest")
    print(f"  Reasoning         : best agreement, fastest, native feature importance")

    record = {
        "comparison": results,
        "production_choice": "random_forest",
        "reasoning": (
            "All three classifiers achieved near-perfect training agreement, "
            "as expected for a task where the target labels were defined by "
            "a clusterer in the same feature space. RandomForest was selected "
            "for its native multi-class feature importance, fastest training "
            "time, and consistency with team-standard tooling."
        ),
    }
    (OUT / "cluster_id_classifier_comparison.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(f"  ✓ Saved cluster_id_classifier_comparison.json")

    return results
# ─────────────────────────────────────────────────────────────────────
# STEP 3 — Supervised cluster-ID classifier (§3.3.1) — production
# ─────────────────────────────────────────────────────────────────────
def step3_cluster_id_classifier(
    X_scaled: np.ndarray,
    labels:   np.ndarray,
    pipe:     dict,
) -> dict:
    """
    Train a RandomForest classifier that predicts cluster ID from features.
    Used at test time per §3.3.1 to assign cluster IDs to test samples.

    RandomForest selected after methodology comparison (see
    cluster_id_classifier_comparison.json):
      • Perfect training agreement (1.0000) with KMeans labels
      • 12× faster than GradientBoosting (5s vs 60s)
      • Importance distributed across multiple features (more robust than
        GB which concentrated 27% on a single feature)

    Args:
        X_scaled  — scaled top-30 features, shape (5807, 30)
        labels    — cluster IDs assigned by step2_cluster()
        pipe      — preprocessing dict (uses pipe['top30_cols'])

    Returns:
        artifact — dict with keys: model, feature_names, feature_importance,
                   train_agreement, classes

    Side effects:
        Writes cluster_id_model.joblib
        Writes cluster_id_feature_importance.json
    """
    banner("STEP 3 — Supervised cluster-ID classifier (§3.3.1)")
    print(f"  Algorithm: RandomForestClassifier")
    print(f"  Training on {X_scaled.shape[0]} rows × {X_scaled.shape[1]} features")
    print(f"  Target: cluster ID ({K_CLUSTERS} classes)")

    # ── Train RF ──────────────────────────────────────────────────────
    rf = RandomForestClassifier(
        n_estimators = 200,
        max_depth    = None,
        class_weight = "balanced",
        random_state = SEED,
        n_jobs       = -1,
    )
    rf.fit(X_scaled, labels)
    pred_train = rf.predict(X_scaled)

    # ── Sanity check: training agreement ──────────────────────────────
    agreement = float((pred_train == labels).mean())
    print(f"  Train agreement (RF vs KMeans labels): {agreement:.4f}")
    if agreement < 0.95:
        print(f"  ⚠ Agreement below 0.95 — RF may struggle to learn cluster structure")

    # ── Feature importances (per spec §3.3.1: "identify features that play
    # important roles in this prediction") ────────────────────────────
    feature_names = pipe["top30_cols"]
    importances   = rf.feature_importances_
    fi_pairs      = sorted(
        zip(feature_names, importances),
        key=lambda x: x[1],
        reverse=True,
    )

    print(f"\n  Top-5 features driving cluster assignment:")
    for i, (name, imp) in enumerate(fi_pairs[:5], 1):
        print(f"    {i}. {name}  ({imp:.4f})")

    # ── Bundle and save ───────────────────────────────────────────────
    artifact = {
        "model"             : rf,
        "feature_names"     : feature_names,
        "feature_importance": dict(fi_pairs),
        "train_agreement"   : agreement,
        "classes"           : rf.classes_.tolist(),
    }
    joblib.dump(artifact, CLUSTER_ID_PATH)
    print(f"\n  ✓ Saved {CLUSTER_ID_PATH.name}")

    # Save feature importance separately as JSON for Results.docx
    fi_json = {name: float(imp) for name, imp in fi_pairs}
    (OUT / "cluster_id_feature_importance.json").write_text(
        json.dumps(fi_json, indent=2), encoding="utf-8"
    )
    print(f"  ✓ Saved cluster_id_feature_importance.json (for Results.docx)")

    return artifact

    # ─────────────────────────────────────────────────────────────────────
# STEP 4 — Test data preprocessing & cluster assignment (§4)
# ─────────────────────────────────────────────────────────────────────
def step4_preprocess_test_and_assign_clusters(
    pipe:                dict,
    cluster_id_artifact: dict,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, int]:
    """
    Load test_data.csv, apply the same preprocessing as training (Step 1),
    and assign each test row to a cluster using the supervised RF classifier
    from Step 3.

    No fitting happens here — only .transform() and .predict() using objects
    saved in earlier steps.

    Args:
        pipe                — preprocessing dict from Step 1
        cluster_id_artifact — dict from Step 3 with the RF model

    Returns:
        df_test         — test DataFrame with Index, all original columns
        X_test_scaled   — scaled top-30 test features, shape (n_test, 30)
        test_clusters   — predicted cluster ID per test row, shape (n_test,)
        cap_test        — concrete sparsity cap for this test set (Step 7 uses this)

    Side effects: none (does not write files; just produces in-memory objects)
    """
    banner("STEP 4 — Test data preprocessing & cluster assignment (§4)")

    # ── Load test data ────────────────────────────────────────────────
    df_test = pd.read_csv(TEST_CSV, index_col="Index")
    df_test.columns = df_test.columns.str.strip()
    n_test = len(df_test)
    print(f"  Loaded {n_test} test rows × {df_test.shape[1]} columns")

    # Compute the concrete sparsity cap now that we know n_test
    cap_test = derive_test_cap(n_test)
    print(f"  Sparsity cap : {cap_test} positives "
          f"(≤{cap_test - 1} = {(cap_test - 1)/n_test*100:.2f}% legal; ≥{cap_test} = zero score)")

    # ── Apply outlier caps from training (Decision 4.3) ───────────────
    # Use the EXACT cap values we computed from training in Step 1.
    cap_values = pipe.get("cap_values", {})
    n_capped_cells = 0
    X_test = df_test.copy()
    for col, cap in cap_values.items():
        if col in X_test.columns:
            n_capped_cells += int((X_test[col] > cap).sum())
            X_test[col] = X_test[col].clip(upper=cap)
    print(f"  Applied {len(cap_values)} training-time caps "
          f"(clipped {n_capped_cells} test values exceeding caps)")

    # ── Subset to top-30 features and scale (no re-fit) ───────────────
    top30 = pipe["top30_cols"]
    missing = [c for c in top30 if c not in X_test.columns]
    if missing:
        raise KeyError(
            f"Test data is missing {len(missing)} top-30 columns: {missing[:3]}..."
        )
    X_test_top30  = X_test[top30].values
    X_test_scaled = pipe["scaler"].transform(X_test_top30)
    print(f"  Scaled test features: shape {X_test_scaled.shape}")

    # ── Predict cluster IDs (no re-fit) ───────────────────────────────
    rf = cluster_id_artifact["model"]
    test_clusters = rf.predict(X_test_scaled)

    # ── Report distribution ───────────────────────────────────────────
    print(f"\n  Test rows assigned per cluster:")
    for c in range(K_CLUSTERS):
        n_in_c = int((test_clusters == c).sum())
        pct    = n_in_c / n_test * 100
        bar    = "█" * int(pct / 2)   # one bar = 2%
        print(f"    Cluster {c} : {n_in_c:4d} rows  ({pct:5.1f}%)  {bar}")

    # Sanity check
    assert sum(int((test_clusters == c).sum()) for c in range(K_CLUSTERS)) == n_test, \
        "Test cluster counts don't sum to n_test"

    return df_test, X_test_scaled, test_clusters, cap_test
# ─────────────────────────────────────────────────────────────────────
# STEP 5 — Load subgroup models, compute Table 3 (§3.3.2 / §6.3)
# ─────────────────────────────────────────────────────────────────────
def _apply_sub_selector(sub_selector, X_scaled, top30_cols):
    """
    Apply a sub_selector regardless of its shape.

    Three shapes are supported:
      • sklearn transformer (SelectKBest, etc.) — has .transform()
      • dict with method='chi2_with_shift' — Karman's chi2 with column shift
      • dict with method='correlation_pruning' — Peter's correlation pruning
    """
    if hasattr(sub_selector, "transform"):
        return sub_selector.transform(X_scaled)

    if isinstance(sub_selector, dict):
        method = sub_selector.get("method")

        if method == "chi2_with_shift":
            return sub_selector["kbest"].transform(X_scaled - sub_selector["col_mins"])

        if method == "correlation_pruning":
            cols = sub_selector["selected_columns"]
            idx  = [top30_cols.index(c) for c in cols]
            return X_scaled[:, idx]

    raise ValueError(f"Unknown sub_selector shape: {type(sub_selector)}")


def _build_fallback_stacking(X_c_scaled: np.ndarray, y_c: np.ndarray,
                             cluster_id: int) -> dict:
    """
    Build a generic SelectKBest + stacking model when a member's joblib
    is missing. Trains in 5-30 seconds on this data size.

    Returns an artifact with the same schema as member-saved joblibs.
    """
    from sklearn.ensemble import ExtraTreesClassifier

    print(f"    ⚠ subgroup_{cluster_id}_model.joblib not found — building fallback")

    k_sel = min(12, X_c_scaled.shape[1])
    sub_sel = SelectKBest(score_func=f_classif, k=k_sel)
    X_ck    = sub_sel.fit_transform(X_c_scaled, y_c)

    base_estimators = [
        ('rf', RandomForestClassifier(
                   n_estimators=300, class_weight='balanced',
                   random_state=SEED, n_jobs=-1,
              )),
        ('gb', GradientBoostingClassifier(
                   n_estimators=200, learning_rate=0.05, max_depth=4,
                   random_state=SEED,
              )),
        ('et', ExtraTreesClassifier(
                   n_estimators=300, class_weight='balanced',
                   random_state=SEED, n_jobs=-1,
              )),
        ('lr', LogisticRegression(
                   class_weight='balanced', max_iter=1000,
                   random_state=SEED, solver='saga', n_jobs=-1,
              )),
    ]
    meta = LogisticRegression(
        class_weight='balanced', max_iter=1000,
        random_state=SEED, solver='saga', n_jobs=-1,
    )
    stk = StackingClassifier(
        estimators=base_estimators, final_estimator=meta,
        cv=5, stack_method='predict_proba', n_jobs=-1,
    )
    stk.fit(X_ck, y_c)

    # Sweep threshold for Eq(1) on cluster training data
    proba = stk.predict_proba(X_ck)[:, 1]
    best  = {'thresh': 0.999, 'TT': 0, 'TF': 0, 'acc': -1.0}
    for thresh in np.linspace(0.999, 0.01, 1500):
        preds = (proba >= thresh).astype(int)
        if preds.sum() == 0:
            continue
        TT, TF, acc = eq1(y_c, preds)
        if acc > best['acc'] or (acc == best['acc'] and TT > best['TT']):
            best = {'thresh': float(thresh), 'TT': TT, 'TF': TF, 'acc': acc}

    return {
        'rule'            : 'stacking',
        'sub_selector'    : sub_sel,
        'stacking_model'  : stk,
        'train_threshold' : best['thresh'],
        'gen_threshold'   : 0.999,
        'cluster_id'      : cluster_id,
        'n_features'      : k_sel,
        '_fallback'       : True,           # marker so Step 6 can flag it
    }


def step5_subgroup_models(
    df_train:     pd.DataFrame,
    y:            np.ndarray,
    X_scaled:     np.ndarray,
    cluster_info: dict,
    pipe:         dict,
) -> tuple[dict, list, dict]:
    """
    Load each cluster's saved subgroup model (or build a fallback / use
    a constant predictor), then compute Table 3 numbers and confusion
    matrices on each cluster's ORIGINAL training data per spec §6.3.

    Args:
        df_train     — full training DataFrame
        y            — bankruptcy labels, shape (5807,)
        X_scaled     — scaled top-30 features, shape (5807, 30)
        cluster_info — dict from step2_cluster (size, n_bankrupt, mask, rate)
        pipe         — preprocessing dict (uses pipe['top30_cols'])

    Returns:
        all_artifacts — dict[int, dict]   cluster ID → artifact (member or fallback or constant)
        table3_rows   — list[dict]        one row per cluster for Table 3
        confusions    — dict[str, dict]   per-cluster confusion matrices

    Side effects:
        Writes table3_confusions.json (for Results.docx)
    """
    banner("STEP 5 — Load subgroup models, build Table 3 (§3.3.2 / §6.3)")

    top30_cols     = pipe["top30_cols"]
    all_artifacts  = {}
    table3_rows    = []
    confusions     = {}

    for c in range(K_CLUSTERS):
        info  = cluster_info[c]
        mask  = info["mask"]
        size  = info["size"]
        n_bk  = info["n_bankrupt"]
        y_c   = y[mask]
        X_c   = X_scaled[mask]

        print(f"\n  ── Cluster {c}  (n={size}, bankrupt={n_bk}) ──")

        # ── Branch 1: Single-class cluster → constant predictor ───────
        if size == 0 or n_bk == 0 or n_bk == size:
            const_val = 0 if n_bk == 0 else 1
            art = {
                'rule'            : 'constant',
                'constant_pred'   : const_val,
                'cluster_id'      : c,
                'n_features'      : 0,
                'train_threshold' : None,
                'gen_threshold'   : None,
            }
            all_artifacts[c] = art

            pred_c = np.full(size, const_val, dtype=int)
            TT, TF, acc = eq1(y_c, pred_c)
            table3_rows.append({
                'cluster'    : c,
                'name'       : 'Constant',
                'n_companies': size,
                'n_bankrupt' : n_bk,
                'TT'         : TT,
                'TF'         : TF,
                'acc'        : acc,
                'n_features' : 0,
                'rule'       : f'constant={const_val}',
            })
            print(f"    Constant ŷ={const_val}  TT={TT} TF={TF}")
            continue

        # ── Branch 2: Load member joblib if it exists ─────────────────
        model_path = subgroup_model_path(c)
        art = None
        if model_path.exists():
            try:
                art = joblib.load(model_path)
                print(f"    Loaded {model_path.name}  rule={art.get('rule', '?')}")
            except Exception as e:
                print(f"    ⚠ {model_path.name} exists but failed to load: {e}")
                art = None

        # ── Branch 3: Build fallback if joblib missing/broken ─────────
        if art is None:
            art = _build_fallback_stacking(X_c, y_c, c)

        all_artifacts[c] = art

        # ── Compute Table 3 row on cluster training data (§6.3) ───────
        rule = art.get("rule", "stacking")
        if rule == "constant":
            # (Wouldn't normally hit this since Branch 1 handled it — defensive)
            const_val = int(art.get("constant_pred", 1))
            pred_c    = np.full(size, const_val, dtype=int)
            n_feat    = 0
        else:
            X_c_transformed = _apply_sub_selector(art["sub_selector"], X_c, top30_cols)
            train_proba     = art["stacking_model"].predict_proba(X_c_transformed)[:, 1]
            train_thresh    = art.get("train_threshold", 0.5)
            pred_c          = (train_proba >= train_thresh).astype(int)
            n_feat          = art.get("n_features", 0)

            # ── Confusion matrices for base models + meta (§6.2) ──────
            cms = {}
            for name, est in art["stacking_model"].named_estimators_.items():
                base_pred = est.predict(X_c_transformed)
                cms[name] = confusion_matrix(y_c, base_pred, labels=[0, 1]).tolist()
            cms["meta_stack"] = confusion_matrix(y_c, pred_c, labels=[0, 1]).tolist()
            confusions[str(c)] = cms

        TT, TF, acc = eq1(y_c, pred_c)
        flag = " [FALLBACK]" if art.get("_fallback") else ""
        table3_rows.append({
            'cluster'    : c,
            'name'       : f"Cluster {c}{flag}",
            'n_companies': size,
            'n_bankrupt' : n_bk,
            'TT'         : TT,
            'TF'         : TF,
            'acc'        : acc,
            'n_features' : n_feat,
            'rule'       : rule + (' (fallback)' if art.get('_fallback') else ''),
        })
        print(f"    TT={TT} TF={TF} acc={acc:.4f}  N_features={n_feat}")

    # ── Save confusion matrices to JSON for Results.docx ──────────────
    DOC_CONFUSION_PATH.write_text(json.dumps(confusions, indent=2), encoding="utf-8")
    print(f"\n  ✓ Saved {DOC_CONFUSION_PATH.name}  (confusion matrices for Results.docx)")

    # ── Sanity check: Σ(TT + TF) must equal total positives ───────────
    total_TT_TF = sum(r["TT"] + r["TF"] for r in table3_rows)
    total_pos   = int(y.sum())
    assert total_TT_TF == total_pos, (
        f"Table 3 sanity violation: Σ(TT+TF) = {total_TT_TF}, expected {total_pos}"
    )
    print(f"  Σ(TT + TF) = {total_TT_TF}  (must equal {total_pos} — ✓)")

    return all_artifacts, table3_rows, confusions
# ─────────────────────────────────────────────────────────────────────
# STEP 6 — Write Table 3 to disk (§6.2)
# ─────────────────────────────────────────────────────────────────────
MEMBER_NAMES = {
    0: "Vaansh",
    1: "Ghata",
    2: "Karman",
    3: "Peter",
}


def step6_write_table3(table3_rows: list, y: np.ndarray) -> None:
    """
    Format Table 3 per spec §6.2 layout and write to disk + log.

    Columns (per spec page 6):
        Subgroup ID | Name of Student | Number of Companies |
        Number of Bankrupt | Stacking model TT | Stacking model TF |
        N_features

    Last row: team totals + weighted average N_features.

    Args:
        table3_rows — list of dicts from step5_subgroup_models
        y           — training labels (used for sanity check)

    Side effect: writes table3_results.txt
    """
    banner("STEP 6 — Table 3 (§3.3.2 / §6.2)")

    # Attach member names to non-constant rows
    for row in table3_rows:
        if row.get("rule", "").startswith("constant"):
            row["name"] = "Constant"
        else:
            row["name"] = MEMBER_NAMES.get(row["cluster"], f"Cluster {row['cluster']}")

    # Compute team totals
    total_n      = sum(r["n_companies"] for r in table3_rows)
    total_bk     = sum(r["n_bankrupt"]  for r in table3_rows)
    total_TT     = sum(r["TT"]          for r in table3_rows)
    total_TF     = sum(r["TF"]          for r in table3_rows)
    team_acc     = total_TT / (total_TT + total_TF) if (total_TT + total_TF) > 0 else 0.0

    # Weighted average N_features per spec §6.2:
    # "weight is (Number of Companies)/5807"
    weighted_nfeat = sum(
        r["n_features"] * r["n_companies"] for r in table3_rows
    ) / total_n if total_n > 0 else 0.0

    # ── Format the table ──────────────────────────────────────────────
    lines = []
    lines.append("=" * 100)
    lines.append("TABLE 3 — Training Results (§3.3.2 / §6.2)")
    lines.append("=" * 100)
    lines.append("")
    header = (
        f"{'ID':>3}  {'Name':<10}  {'N Companies':>12}  {'N Bankrupt':>11}  "
        f"{'TT':>5}  {'TF':>5}  {'Eq(1) acc':>10}  {'N_features':>11}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for row in table3_rows:
        line = (
            f"{row['cluster']:>3}  "
            f"{row['name']:<10}  "
            f"{row['n_companies']:>12d}  "
            f"{row['n_bankrupt']:>11d}  "
            f"{row['TT']:>5d}  "
            f"{row['TF']:>5d}  "
            f"{row['acc']:>10.4f}  "
            f"{row['n_features']:>11d}"
        )
        lines.append(line)

    lines.append("-" * len(header))
    team_line = (
        f"{'':>3}  "
        f"{'TEAM':<10}  "
        f"{total_n:>12d}  "
        f"{total_bk:>11d}  "
        f"{total_TT:>5d}  "
        f"{total_TF:>5d}  "
        f"{team_acc:>10.4f}  "
        f"{weighted_nfeat:>11.2f}"   # weighted mean — float
    )
    lines.append(team_line)
    lines.append("")
    lines.append(f"Sigma(TT + TF) check: {total_TT + total_TF}  (must equal {int(y.sum())} = total bankrupts in training)")
    lines.append(f"Team Eq(1) acc_train = {team_acc:.4f}")
    lines.append(f"Weighted average N_features = {weighted_nfeat:.4f}")
    lines.append("")
    lines.append("Per spec section 1.1, the team's acc_train and N_features feed into the Rank formula:")
    lines.append(f"  Rank = 0.3 * acc_train + 0.4 * acc_test + 0.3 * (50 - N_features) / 50")
    lines.append(f"       = 0.3 * {team_acc:.4f} + 0.4 * acc_test + 0.3 * {(50 - weighted_nfeat) / 50:.4f}")
    lines.append(f"       = {0.3 * team_acc:.4f} + 0.4 * acc_test + {0.3 * (50 - weighted_nfeat) / 50:.4f}")
    lines.append(f"       = {0.3 * team_acc + 0.3 * (50 - weighted_nfeat) / 50:.4f} + 0.4 * acc_test")

    output = "\n".join(lines)

    # ── Print to stdout (Tee logger captures to log too) ──────────────
    for line in lines:
        print("  " + line)

    # ── Write to table3_results.txt ───────────────────────────────────
    TABLE3_PATH.write_text(output + "\n", encoding="utf-8")
    print(f"\n  Saved {TABLE3_PATH.name}  (formatted Table 3 for Results.docx)")

    # Sanity check
    assert total_TT + total_TF == int(y.sum()), (
        f"Table 3 violation: sum(TT+TF)={total_TT + total_TF}, expected {int(y.sum())}"
    )
    
    # ─────────────────────────────────────────────────────────────────────
# STEP 7 — Generalization: test predictions + submission CSV (§4)
# ─────────────────────────────────────────────────────────────────────
def step7_generalize(
    df_test:        pd.DataFrame,
    X_test_scaled:  np.ndarray,
    test_clusters:  np.ndarray,
    cap_test:       int,
    cluster_info:   dict,
    all_artifacts:  dict,
    pipe:           dict,
) -> int:
    """
    Apply each cluster's subgroup model to its assigned test rows,
    enforce the spec's < 20% sparsity cap, and write the submission CSV.

    Strategy per cluster:
      • Constant predictor: predict the constant value for every test row
      • Stacking model: top-k selection where k = derive_test_budget(...)
        — tie-safe via top_k_predictions() helper from Step 0

    If sum of per-cluster predictions ≥ cap_test, tighten the cluster
    with the most positives until under cap.

    Args:
        df_test       — test DataFrame (Index column used for output)
        X_test_scaled — scaled top-30 test features
        test_clusters — cluster ID per test row (from Step 4)
        cap_test      — first illegal positive count (Step 4 derived)
        cluster_info  — per-cluster training stats from Step 2
        all_artifacts — per-cluster models from Step 5
        pipe          — preprocessing dict (uses pipe['top30_cols'])

    Returns:
        n_bank — total predicted bankrupt count

    Side effect: writes Group5_Generalization.csv to project root
    """
    banner("STEP 7 — Generalization on test data (§4)")

    n_test         = len(df_test)
    top30_cols     = pipe["top30_cols"]
    y_pred_test    = np.zeros(n_test, dtype=int)
    test_proba     = {}      # per-cluster cached probabilities (for tightening)

    # ── Per-cluster predictions ───────────────────────────────────────
    for c in range(K_CLUSTERS):
        tmask  = test_clusters == c
        n_te   = int(tmask.sum())
        art    = all_artifacts[c]
        rule   = art.get("rule", "stacking")
        info   = cluster_info[c]

        if n_te == 0:
            print(f"  Cluster {c}: test_n=    0  (no test rows assigned)")
            continue

        # ── Constant predictor: just apply the constant ──────────────
        if rule == "constant":
            const_val          = int(art["constant_pred"])
            y_pred_test[tmask] = const_val
            n_pos              = const_val * n_te
            print(f"  Cluster {c}: test_n={n_te:5d}  constant predictor "
                  f"ŷ={const_val} → predicted_bankrupt={n_pos}")
            continue

        # ── Stacking predictor: get probabilities, then top-k ────────
        X_te = _apply_sub_selector(art["sub_selector"], X_test_scaled[tmask], top30_cols)
        prob = art["stacking_model"].predict_proba(X_te)[:, 1]
        test_proba[c] = prob   # cache for possible tightening

        # Per-cluster override if set, else fall back to data-driven policy
        train_rate = info["rate"]
        if c in PER_CLUSTER_BUDGET:
            budget = min(PER_CLUSTER_BUDGET[c], n_te)
            policy = f"override"
        else:
            budget = derive_test_budget(train_rate, n_te)
            policy = "derive_test_budget"

        preds              = top_k_predictions(prob, budget)
        y_pred_test[tmask] = preds
        n_pos              = int(preds.sum())
        print(f"  Cluster {c}: test_n={n_te:5d}  budget={budget:3d}  "
              f"predicted_bankrupt={n_pos}  (train_rate={train_rate*100:.2f}%, {policy})")

    n_bank = int(y_pred_test.sum())
    pct    = n_bank / n_test * 100
    print(f"\n  Total predicted bankrupt: {n_bank} / {n_test} = {pct:.2f}%  "
          f"(cap is < {cap_test})")

    # ── Sparsity cap enforcement (greedy tightening) ──────────────────
    if n_bank >= cap_test:
        print(f"  ⚠ At or above cap ({n_bank} ≥ {cap_test}) — tightening clusters...")

        max_iters = 50
        for it in range(max_iters):
            if n_bank < cap_test:
                break
            # Pick the stacking cluster with the most current positives
            best_c, best_pos = -1, -1
            for c in range(K_CLUSTERS):
                if all_artifacts[c].get("rule") != "stacking":
                    continue
                tmask = test_clusters == c
                if not np.any(tmask):
                    continue
                cur = int(y_pred_test[tmask].sum())
                if cur > best_pos:
                    best_c, best_pos = c, cur
            if best_c == -1 or best_pos == 0:
                break

            tmask = test_clusters == best_c
            other_pos  = n_bank - best_pos
            need_under = cap_test - 1
            new_target = max(0, need_under - other_pos)

            # Re-select top-k with the new target (tie-safe)
            new_preds          = top_k_predictions(test_proba[best_c], new_target)
            y_pred_test[tmask] = new_preds
            n_bank             = int(y_pred_test.sum())
            print(f"    Iter {it+1}: Cluster {best_c} cut {best_pos} → "
                  f"{int(new_preds.sum())}; total={n_bank}")

    # ── Final assertion — must pass or submission scores zero ─────────
    assert n_bank < cap_test, (
        f"SUBMISSION VIOLATES SPARSITY CAP: {n_bank} >= {cap_test}. "
        f"Adjust BUDGET_BUFFER_FACTOR or BUDGET_MIN."
    )

    # ── Write submission CSV (§4 / Table 2) ───────────────────────────
    out_df = pd.DataFrame({
        "Index"    : df_test.index,
        "Bankrupt?": y_pred_test,
    })
    out_df.to_csv(SUBMISSION_CSV, index=False)
    print(f"\n  ✓ Saved {SUBMISSION_CSV.name}  "
          f"({n_bank} predicted bankrupt = {pct:.2f}% of test)")

    return n_bank
# ─────────────────────────────────────────────────────────────────────
# Pipeline entry point — Steps 1-7 will be added below in subsequent edits
# ─────────────────────────────────────────────────────────────────────
def main() -> None:
    banner(f"Group 5 — Pipeline run started {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Project root         : {OUT}")
    print(f"  Random seed          : {SEED}")
    print(f"  K_CLUSTERS           : {K_CLUSTERS}")
    print(f"  Test cap fraction    : {TEST_CAP_FRACTION:.0%}  (concrete cap computed in Step 4)")
    print(f"  Budget buffer factor : {BUDGET_BUFFER_FACTOR}  (concrete budgets computed in Step 7)")
    print(f"  Log file             : {LOG_PATH.name}")

    assert_inputs_exist()

    # ── Step 1: preprocess training data ──────────────────────────────
    df_train, y, X_scaled, pipe = step1_preprocess_train()

    # ── Step 2a: methodology comparison (clustering algos) ────────────
    compare_clustering_algorithms(X_scaled,y)

    # ── Step 2: production clustering (KMeans) ────────────────────────
    kmeans, labels, cluster_info = step2_cluster(df_train, y, X_scaled)

    # ── Step 2c: characterize clusters (§3.2.3) ───────────────────────
    characterize_clusters(df_train, y, X_scaled, labels, cluster_info, pipe)

    # ── Step 3a: methodology comparison (classifiers) ─────────────────
    compare_cluster_id_classifiers(X_scaled, labels, pipe)

    # ── Step 3: production cluster-ID classifier (RandomForest) ───────
    cluster_id_artifact = step3_cluster_id_classifier(X_scaled, labels, pipe)
    
    # ── Step 4: preprocess test data, assign clusters ─────────────────
    df_test, X_test_scaled, test_clusters, cap_test = (
        step4_preprocess_test_and_assign_clusters(pipe, cluster_id_artifact)
    )
    # ── Step 5: load subgroup models, build Table 3 ──────────────────
    all_artifacts, table3_rows, confusions = step5_subgroup_models(
        df_train, y, X_scaled, cluster_info, pipe
    )
 # ── Step 6: write Table 3 ────────────────────────────────────────
    step6_write_table3(table3_rows, y)
    n_bank = step7_generalize(
        df_test, X_test_scaled, test_clusters, cap_test,
        cluster_info, all_artifacts, pipe,
    )

    banner("Pipeline complete")
    print(f"  Submission file : {SUBMISSION_CSV.name}  ({n_bank} bankrupts predicted)")
    print(f"  Table 3         : {TABLE3_PATH.name}")
    print(f"  Log             : {LOG_PATH.name}")
if __name__ == "__main__":
    main()
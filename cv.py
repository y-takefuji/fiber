import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.mixture import GaussianMixture
from xgboost import XGBClassifier

RANDOM_STATE = 42
N_FOLDS = 5
TOP_K1 = 8
TOP_K2 = 7

# ------------------------------------------------------------
# 1. Load data, show shape and target distribution
# ------------------------------------------------------------
df = pd.read_csv("glass_data.csv")
df = df.select_dtypes(include=[np.number]).dropna()

X_full = df.drop(columns=["Type"])
y_orig = df["Type"].astype(int).values

print("Dataset shape (rows, columns):", df.shape)
print("Feature matrix shape:", X_full.shape)
print("\nTarget distribution:")
print(pd.Series(y_orig).value_counts().sort_index())
print("\nTarget distribution (proportion):")
print(pd.Series(y_orig).value_counts(normalize=True).sort_index().round(3))

# Class labels (e.g. 1,2,3,5,6,7) are remapped to consecutive
# integers 0..K-1 only because XGBoost requires labels starting at 0.
# Feature values are not changed.
classes = np.unique(y_orig)
label_map = {c: i for i, c in enumerate(classes)}
y = np.array([label_map[c] for c in y_orig])


# ------------------------------------------------------------
# 2. Feature selection methods (raw values, default settings)
# ------------------------------------------------------------
def rank_rf(X, y, k):
    model = RandomForestClassifier(random_state=RANDOM_STATE)
    model.fit(X, y)
    imp = pd.Series(model.feature_importances_, index=X.columns)
    return list(imp.sort_values(ascending=False).index[:k])


def rank_xgb(X, y, k):
    model = XGBClassifier(random_state=RANDOM_STATE)
    model.fit(X, y)
    imp = pd.Series(model.feature_importances_, index=X.columns)
    return list(imp.sort_values(ascending=False).index[:k])


def rank_mlp(X, y, k):
    # Importance proxy: mean absolute first-layer weight per feature
    model = MLPClassifier(random_state=RANDOM_STATE)
    model.fit(X, y)
    w = np.abs(model.coefs_[0]).mean(axis=1)
    imp = pd.Series(w, index=X.columns)
    return list(imp.sort_values(ascending=False).index[:k])


def rank_hvgs(X, y, k):
    # Highly variable genes: normalized dispersion (variance / mean)
    disp = X.var() / (X.mean().abs() + 1e-9)
    return list(disp.sort_values(ascending=False).index[:k])


def rank_gmm(X, y, k):
    # Unsupervised: BIC improvement of a 2-component GMM per feature
    scores = {}
    for col in X.columns:
        v = X[[col]].values
        g1 = GaussianMixture(n_components=1, random_state=RANDOM_STATE).fit(v)
        g2 = GaussianMixture(n_components=2, random_state=RANDOM_STATE).fit(v)
        scores[col] = g1.bic(v) - g2.bic(v)
    s = pd.Series(scores)
    return list(s.sort_values(ascending=False).index[:k])


def rank_spearman(X, y, k):
    corr = {c: abs(stats.spearmanr(X[c], y).correlation) for c in X.columns}
    s = pd.Series(corr)
    return list(s.sort_values(ascending=False).index[:k])


def rank_dea(X, y, k):
    # One-vs-rest per class on raw values: Welch t-test per feature,
    # ranked by -log10(p) * |mean difference|, best class score kept
    X_vals = X.values.astype(float)
    best_score = np.zeros(X_vals.shape[1])
    for c in np.unique(y):
        in_c = y == c
        a, b = X_vals[in_c], X_vals[~in_c]
        mean_diff = a.mean(axis=0) - b.mean(axis=0)
        _, p_val = stats.ttest_ind(a, b, axis=0, equal_var=False)
        p_val = np.nan_to_num(p_val, nan=1.0)
        score = -np.log10(np.clip(p_val, 1e-300, 1.0)) * np.abs(mean_diff)
        best_score = np.maximum(best_score, score)
    s = pd.Series(best_score, index=X.columns)
    return list(s.sort_values(ascending=False).index[:k])


SELECTORS = {
    "RF": rank_rf,
    "XGB": rank_xgb,
    "MLP": rank_mlp,
    "HVGS": rank_hvgs,
    "GMM": rank_gmm,
    "Spearman": rank_spearman,
    "DEA": rank_dea,
}

# Prediction models: supervised methods use their own model;
# unsupervised (HVGS, GMM) and non-target (Spearman, DEA) use RF.
CV_MODELS = {
    "RF": lambda: RandomForestClassifier(random_state=RANDOM_STATE),
    "XGB": lambda: XGBClassifier(random_state=RANDOM_STATE),
    "MLP": lambda: MLPClassifier(random_state=RANDOM_STATE),
    "HVGS": lambda: RandomForestClassifier(random_state=RANDOM_STATE),
    "GMM": lambda: RandomForestClassifier(random_state=RANDOM_STATE),
    "Spearman": lambda: RandomForestClassifier(random_state=RANDOM_STATE),
    "DEA": lambda: RandomForestClassifier(random_state=RANDOM_STATE),
}


# ------------------------------------------------------------
# 3. Per-algorithm set1 / set2 pipeline (fully independent)
# ------------------------------------------------------------
def build_sets(method, X, y):
    # Set1: top 8 from the full dataset, for this method only
    set1 = SELECTORS[method](X, y, TOP_K1)

    # Remove the highest feature of the full set (this method's set1 top)
    # to create the reduced dataset
    X_reduced = X.drop(columns=[set1[0]])

    # Set2: re-fit and reselect top 7 from the reduced dataset
    set2 = SELECTORS[method](X_reduced, y, TOP_K2)
    return set1, set2


# ------------------------------------------------------------
# 4. Leakage-free CV: selection happens inside each training fold
# ------------------------------------------------------------
def cv_with_selection(method, X_df, y_arr):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_scores = []
    for tr_idx, te_idx in skf.split(X_df, y_arr):
        X_tr, X_te = X_df.iloc[tr_idx], X_df.iloc[te_idx]
        y_tr, y_te = y_arr[tr_idx], y_arr[te_idx]
        feats = SELECTORS[method](X_tr, y_tr, TOP_K1)
        model = CV_MODELS[method]()
        model.fit(X_tr[feats], y_tr)
        fold_scores.append((model.predict(X_te[feats]) == y_te).mean())
    return np.array(fold_scores)


def mean_ci95(scores):
    n = len(scores)
    m = scores.mean()
    se = scores.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, df=n - 1)
    return m, m - t * se, m + t * se


def fmt_ci(m, lo, hi):
    return f"{m:.3f} [{lo:.3f},{hi:.3f}]"


# ------------------------------------------------------------
# 5. Run each algorithm independently and build summary table
# ------------------------------------------------------------
rows = []
for method in SELECTORS:
    set1, set2 = build_sets(method, X_full, y)

    scores = cv_with_selection(method, X_full, y)
    m, lo, hi = mean_ci95(scores)

    # Exact position rate: bottom 7 of top 8 (set1) vs top 7 (set2)
    bottom7_set1 = set1[1:]
    exact = sum(1 for i in range(min(len(bottom7_set1), len(set2)))
                if bottom7_set1[i] == set2[i])
    exact_rate = exact / TOP_K2

    rows.append({
        "method": method,
        "95%CI mean [lower,upper]": fmt_ci(m, lo, hi),
        "top8 features": ";".join(set1),
        "top7 features": ";".join(set2),
        "exact position rate": f"{exact_rate:.3f}",
    })

result = pd.DataFrame(rows)
result.to_csv("result.csv", index=False)
print("\nSummary table:")
print(result.to_string(index=False))
print("\nSaved to result.csv")
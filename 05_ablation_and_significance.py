"""
Step 5: Ablation study (4 feature configurations) and paired significance
test between the classical-only baseline and the combined feature set.

Input:  landslide_final_modeling_dataset_CORRECTED.csv
"""

import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from scipy import stats

RANDOM_STATE = 42
N_ESTIMATORS = 200

df = pd.read_csv("landslide_final_modeling_dataset_CORRECTED.csv").dropna()
y = df["label"]
print(f"Dataset: {len(df)} rows, {df['label'].sum()} positive, {(df['label']==0).sum()} negative")

classical_cols = ["mean_rainfall_mm", "std_rainfall_mm", "max_rainfall_mm"]
threshold_cols = [c for c in df.columns if c.startswith("threshold_")]
diffsign_cols = [c for c in df.columns if c.startswith("diffsign_")]
combined_cols = classical_cols + threshold_cols + diffsign_cols

# ---------------------------------------------------------------
# 4-configuration ablation (single 5-fold CV)
# ---------------------------------------------------------------
configurations = {
    "Baseline (classical only)": classical_cols,
    "Threshold-CA only": threshold_cols,
    "Diffsign-CA only": diffsign_cols,
    "Combined (classical + both CA channels)": combined_cols,
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results = []

for config_name, feature_cols in tqdm(configurations.items(), total=len(configurations)):
    X = df[feature_cols]
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=["accuracy", "f1", "roc_auc"], return_train_score=False)
    results.append({
        "configuration": config_name, "n_features": len(feature_cols),
        "accuracy_mean": scores["test_accuracy"].mean(),
        "f1_mean": scores["test_f1"].mean(),
        "roc_auc_mean": scores["test_roc_auc"].mean(),
    })

results_df = pd.DataFrame(results)
print("\n=== Ablation results ===")
print(results_df.to_string(index=False))
results_df.to_csv("ablation_results_CORRECTED.csv", index=False)

# ---------------------------------------------------------------
# Paired significance test (repeated 10x5-fold CV, 50 paired folds)
# ---------------------------------------------------------------
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
splits = list(rcv.split(df, y))

baseline_scores, combined_scores = [], []
for train_idx, test_idx in tqdm(splits, total=len(splits)):
    pipe_a = Pipeline([("scaler", StandardScaler()),
                        ("model", RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1))])
    pipe_a.fit(df.iloc[train_idx][classical_cols], y.iloc[train_idx])
    baseline_scores.append(roc_auc_score(y.iloc[test_idx], pipe_a.predict_proba(df.iloc[test_idx][classical_cols])[:, 1]))

    pipe_b = Pipeline([("scaler", StandardScaler()),
                        ("model", RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1))])
    pipe_b.fit(df.iloc[train_idx][combined_cols], y.iloc[train_idx])
    combined_scores.append(roc_auc_score(y.iloc[test_idx], pipe_b.predict_proba(df.iloc[test_idx][combined_cols])[:, 1]))

baseline_scores, combined_scores = np.array(baseline_scores), np.array(combined_scores)
t_stat, p_value = stats.ttest_rel(combined_scores, baseline_scores)

print("\n=== Significance test ===")
print(f"Baseline mean ROC-AUC: {baseline_scores.mean():.4f} (+/- {baseline_scores.std():.4f})")
print(f"Combined mean ROC-AUC: {combined_scores.mean():.4f} (+/- {combined_scores.std():.4f})")
print(f"Paired t-test (n={len(baseline_scores)} folds): t={t_stat:.3f}, p={p_value:.4f}")

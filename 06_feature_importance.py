"""
Step 6: Feature importance from the combined-feature Random Forest.

Input:  landslide_final_modeling_dataset_CORRECTED.csv
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

RANDOM_STATE = 42
N_ESTIMATORS = 200

df = pd.read_csv("landslide_final_modeling_dataset_CORRECTED.csv").dropna()
y = df["label"]

classical_cols = ["mean_rainfall_mm", "std_rainfall_mm", "max_rainfall_mm"]
threshold_cols = [c for c in df.columns if c.startswith("threshold_")]
diffsign_cols = [c for c in df.columns if c.startswith("diffsign_")]
combined_cols = classical_cols + threshold_cols + diffsign_cols

final_model = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1)
final_model.fit(df[combined_cols], y)

importance_df = pd.DataFrame({
    "feature": combined_cols,
    "importance": final_model.feature_importances_,
}).sort_values("importance", ascending=False)

print("Top 15 most important features:")
print(importance_df.head(15).to_string(index=False))
importance_df.to_csv("feature_importance_CORRECTED.csv", index=False)

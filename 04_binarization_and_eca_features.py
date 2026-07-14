"""
Step 4: Truncate to a leakage-free 30-day window, binarize, and extract
elementary cellular automata (ECA) features.

IMPORTANT: the raw fetched windows (from steps 2-3) span 30 days before
through 2 days after each event/control date. This script keeps ONLY
days 0-29 (the 30 days strictly BEFORE the event), deliberately excluding
the event day itself and the 2 days after, so that the triggering rainfall
cannot leak into the predictive features.

Input:  landslide_rainfall_full.csv, landslide_rainfall_full_negatives.csv
Output: landslide_final_modeling_dataset_CORRECTED.csv
"""

import pandas as pd
import numpy as np
from tqdm import tqdm

GENERATIONS = 20
RULES = {
    "rule_32_classI": 32,
    "rule_90_classII": 90,
    "rule_30_classIII": 30,
    "rule_110_classIV": 110,
}


# ---------------------------------------------------------------
# Binarization
# ---------------------------------------------------------------
def binarize_event(event_df):
    event_df = event_df.sort_values("day").reset_index(drop=True)
    rainfall = event_df["rainfall_mm"].values

    median_val = np.median(rainfall)
    threshold_binary = (rainfall > median_val).astype(int)

    diffsign_binary = np.full(len(rainfall), np.nan)
    diffsign_binary[1:] = (np.diff(rainfall) > 0).astype(int)

    return pd.Series({
        "n_days": len(rainfall),
        "mean_rainfall_mm": np.mean(rainfall),
        "std_rainfall_mm": np.std(rainfall),
        "max_rainfall_mm": np.max(rainfall),
        "threshold_binary": "".join(threshold_binary.astype(str)),
        "diffsign_binary": "".join("-" if np.isnan(x) else str(int(x)) for x in diffsign_binary),
    })


# ---------------------------------------------------------------
# Elementary cellular automata
# ---------------------------------------------------------------
def run_eca(initial_row, rule_number, generations):
    width = len(initial_row)
    rule_bits = [(rule_number >> i) & 1 for i in range(8)]
    grid = np.zeros((generations, width), dtype=int)
    grid[0] = initial_row
    for t in range(1, generations):
        prev = grid[t - 1]
        for i in range(width):
            l = prev[(i - 1) % width]
            c = prev[i]
            r = prev[(i + 1) % width]
            idx = (l << 2) | (c << 1) | r
            grid[t, i] = rule_bits[idx]
    return grid


def shannon_entropy(binary_array):
    p1 = np.mean(binary_array)
    if p1 == 0 or p1 == 1:
        return 0.0
    p0 = 1 - p1
    return -(p1 * np.log2(p1) + p0 * np.log2(p0))


def extract_features(grid):
    density = np.mean(grid)
    entropy = shannon_entropy(grid.flatten())
    row_diffs = np.abs(np.diff(grid, axis=0))
    change_rate = np.mean(row_diffs) if len(grid) > 1 else 0.0
    return density, entropy, change_rate


def divergence_score(initial_row, rule_number, generations):
    perturbed_row = initial_row.copy()
    perturbed_row[len(perturbed_row) // 2] ^= 1
    grid_a = run_eca(initial_row, rule_number, generations)
    grid_b = run_eca(perturbed_row, rule_number, generations)
    return np.mean(grid_a != grid_b)


def string_to_array(binary_string):
    return np.array([int(ch) for ch in str(binary_string).replace("-", "")])


def extract_all_eca_features(binarized_df, label):
    rows = []
    for _, row in tqdm(binarized_df.iterrows(), total=len(binarized_df), desc=f"label={label}"):
        result = {
            "event_id": row["event_id"], "label": label,
            "mean_rainfall_mm": row["mean_rainfall_mm"],
            "std_rainfall_mm": row["std_rainfall_mm"],
            "max_rainfall_mm": row["max_rainfall_mm"],
        }
        for channel_name, col in [("threshold", "threshold_binary"), ("diffsign", "diffsign_binary")]:
            initial_row = string_to_array(row[col])
            for rule_name, rule_number in RULES.items():
                grid = run_eca(initial_row, rule_number, GENERATIONS)
                density, entropy, change_rate = extract_features(grid)
                divergence = divergence_score(initial_row, rule_number, GENERATIONS)
                prefix = f"{channel_name}_{rule_name}"
                result[f"{prefix}_density"] = density
                result[f"{prefix}_entropy"] = entropy
                result[f"{prefix}_change_rate"] = change_rate
                result[f"{prefix}_divergence"] = divergence
        rows.append(result)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pos_rainfall_full = pd.read_csv("landslide_rainfall_full.csv")
    neg_rainfall_full = pd.read_csv("landslide_rainfall_full_negatives.csv")

    pos_rainfall_full["day"] = pos_rainfall_full.groupby("event_id").cumcount()
    neg_rainfall_full["day"] = neg_rainfall_full.groupby("event_id").cumcount()

    # Keep ONLY days 0-29: the 30 days strictly before the event/control date.
    # Day 30 = the event date itself. Days 31-32 = the two days after. Both excluded.
    pos_rainfall = pos_rainfall_full[pos_rainfall_full["day"] <= 29].copy()
    neg_rainfall = neg_rainfall_full[neg_rainfall_full["day"] <= 29].copy()

    print("Positive days/event:", pos_rainfall.groupby("event_id").size().value_counts().to_dict())
    print("Negative days/event:", neg_rainfall.groupby("event_id").size().value_counts().to_dict())

    pos_binarized = pos_rainfall.groupby("event_id").apply(binarize_event, include_groups=False).reset_index()
    neg_binarized = neg_rainfall.groupby("event_id").apply(binarize_event, include_groups=False).reset_index()

    pos_features = extract_all_eca_features(pos_binarized, label=1)
    neg_features = extract_all_eca_features(neg_binarized, label=0)

    final_dataset = pd.concat([pos_features, neg_features], ignore_index=True)
    final_dataset.to_csv("landslide_final_modeling_dataset_CORRECTED.csv", index=False)

    print(f"Final dataset: {len(final_dataset)} rows "
          f"({len(pos_features)} positive, {len(neg_features)} negative)")

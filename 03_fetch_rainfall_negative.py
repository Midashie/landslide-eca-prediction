"""
Step 3: Build the negative (non-landslide) class.

For each landslide location, pulls a rainfall window from one year later
(or one year earlier as fallback) at the same location: same season,
different year, no recorded landslide. Checks a 10km/45-day buffer against
the full unfiltered catalog to avoid selecting a date near another event.

Input:  landslides_cleaned.csv, Global_Landslide_Catalog_Export_rows.csv (raw)
Output: landslide_rainfall_full_negatives.csv, negative_error_log.csv
"""

import pandas as pd
import requests
import time
from datetime import timedelta
from tqdm import tqdm

from importlib import import_module
fetch_module = import_module("02_fetch_rainfall_positive")
get_rainfall_window = fetch_module.get_rainfall_window

NEG_OUTPUT_FILE = "landslide_rainfall_full_negatives.csv"


def is_safe_negative(all_landslides_unfiltered, lat, lon, candidate_date, buffer_km=10, buffer_days=45):
    lat_buffer = buffer_km / 111.0
    nearby = all_landslides_unfiltered[
        (all_landslides_unfiltered["latitude"].between(lat - lat_buffer, lat + lat_buffer)) &
        (all_landslides_unfiltered["longitude"].between(lon - lat_buffer, lon + lat_buffer)) &
        (all_landslides_unfiltered["event_date_parsed"].between(
            candidate_date - timedelta(days=buffer_days),
            candidate_date + timedelta(days=buffer_days)
        ))
    ]
    return len(nearby) == 0


if __name__ == "__main__":
    landslides = pd.read_csv("landslides_cleaned.csv")
    landslides["event_date_parsed"] = pd.to_datetime(landslides["event_date_parsed"])

    all_landslides_unfiltered = pd.read_csv("Global_Landslide_Catalog_Export_rows.csv")
    all_landslides_unfiltered["event_date_parsed"] = pd.to_datetime(
        all_landslides_unfiltered["event_date"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce"
    )
    all_landslides_unfiltered = all_landslides_unfiltered.dropna(
        subset=["latitude", "longitude", "event_date_parsed"]
    )

    positive_events = landslides.drop_duplicates(subset=["event_id"])[
        ["event_id", "latitude", "longitude", "event_date_parsed"]
    ].rename(columns={"event_date_parsed": "event_date"})

    negative_results = []
    skipped = []
    error_log = []

    for i, row in tqdm(positive_events.iterrows(), total=len(positive_events)):
        try:
            lat, lon, event_date = row["latitude"], row["longitude"], row["event_date"]

            candidate = event_date + timedelta(days=365)
            if not is_safe_negative(all_landslides_unfiltered, lat, lon, candidate):
                candidate = event_date - timedelta(days=365)
                if not is_safe_negative(all_landslides_unfiltered, lat, lon, candidate):
                    skipped.append(row["event_id"])
                    continue

            rainfall_df = get_rainfall_window(lat, lon, candidate)
            rainfall_df["event_id"] = f"neg_{row['event_id']}"
            rainfall_df["event_date"] = candidate
            rainfall_df["latitude"] = lat
            rainfall_df["longitude"] = lon
            rainfall_df["label"] = 0
            negative_results.append(rainfall_df)

            if len(negative_results) % 100 == 0:
                pd.concat(negative_results, ignore_index=True).to_csv(NEG_OUTPUT_FILE, index=False)

        except Exception as e:
            error_log.append({"event_id": row["event_id"], "index": i, "error": str(e)})

        time.sleep(0.2)

    if negative_results:
        pd.concat(negative_results, ignore_index=True).to_csv(NEG_OUTPUT_FILE, index=False)

    print(f"Built {len(negative_results)} negative samples")
    print(f"Skipped (safety check): {len(skipped)}")
    print(f"Errored: {len(error_log)}")

    pd.DataFrame(error_log).to_csv("negative_error_log.csv", index=False)

"""
Step 2: Fetch 30-day antecedent rainfall windows for landslide events (positive class).

Uses Open-Meteo's free Historical Weather API (ERA5 reanalysis, no API key
required). Includes retry-with-backoff for rate limiting and is resumable:
if interrupted, rerunning this script skips events already saved to disk.

Input:  landslides_cleaned.csv (from 01_data_cleaning.py)
Output: landslide_rainfall_full.csv
"""

import pandas as pd
import requests
import time
import os
from datetime import timedelta
from tqdm import tqdm

POS_OUTPUT_FILE = "landslide_rainfall_full.csv"
SAVE_EVERY = 200


def get_rainfall_window(lat, lon, event_date, days_before=30, days_after=2, max_retries=3):
    """
    Fetches a rainfall window from Open-Meteo. Note: this pulls 30 days
    before through 2 days after the event date. The 2 post-event days are
    NOT used in the final feature set (see 04_binarization_and_eca_features.py,
    which truncates to day <= 29, i.e. strictly the 30 days before the event)
    to avoid leaking the triggering rainfall into the predictive features.
    """
    start = (event_date - timedelta(days=days_before)).strftime("%Y-%m-%d")
    end = (event_date + timedelta(days=days_after)).strftime("%Y-%m-%d")

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start, "end_date": end,
        "daily": "precipitation_sum", "timezone": "UTC",
    }

    for attempt in range(max_retries):
        resp = requests.get(url, params=params, timeout=15)
        if resp.status_code == 429:
            if attempt < max_retries - 1:
                wait_time = 60 * (attempt + 1)
                print(f"Rate limited, waiting {wait_time}s before retry...")
                time.sleep(wait_time)
                continue
            else:
                raise Exception("Rate limit persists after retries (likely the daily cap)")
        resp.raise_for_status()
        data = resp.json()
        return pd.DataFrame({
            "date": data["daily"]["time"],
            "rainfall_mm": data["daily"]["precipitation_sum"],
        })


if __name__ == "__main__":
    landslides = pd.read_csv("landslides_cleaned.csv")
    landslides["event_date_parsed"] = pd.to_datetime(landslides["event_date_parsed"])

    remaining = landslides.copy()
    if os.path.exists(POS_OUTPUT_FILE):
        existing_pos = pd.read_csv(POS_OUTPUT_FILE)
        done_ids = set(existing_pos["event_id"].unique())
        remaining = remaining[~remaining["event_id"].isin(done_ids)]
        all_results = [existing_pos]
        print(f"Resuming: {len(done_ids)} events already done, {len(remaining)} remaining")
    else:
        all_results = []

    failed_events = []

    for i, row in tqdm(remaining.iterrows(), total=len(remaining)):
        try:
            rainfall_df = get_rainfall_window(
                lat=row["latitude"], lon=row["longitude"], event_date=row["event_date_parsed"]
            )
            rainfall_df["event_id"] = row["event_id"]
            rainfall_df["event_date"] = row["event_date_parsed"]
            rainfall_df["latitude"] = row["latitude"]
            rainfall_df["longitude"] = row["longitude"]
            rainfall_df["country_name"] = row["country_name"]
            all_results.append(rainfall_df)
        except Exception as e:
            failed_events.append({"event_id": row["event_id"], "error": str(e)})

        time.sleep(0.2)

        if len(all_results) % SAVE_EVERY == 0 and len(all_results) > 0:
            pd.concat(all_results, ignore_index=True).to_csv(POS_OUTPUT_FILE, index=False)

    final_pos = pd.concat(all_results, ignore_index=True)
    final_pos.to_csv(POS_OUTPUT_FILE, index=False)

    print(f"Done. {final_pos['event_id'].nunique()} events saved to {POS_OUTPUT_FILE}")
    print(f"Failed: {len(failed_events)}")
    if failed_events:
        pd.DataFrame(failed_events).to_csv("failed_events_positive.csv", index=False)

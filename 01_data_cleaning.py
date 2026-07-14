"""
Step 1: Load and clean the NASA Global Landslide Catalog (GLC).

Input:  Global_Landslide_Catalog_Export_rows.csv (raw GLC export)
Output: cleaned `landslides` DataFrame used by all downstream scripts.
"""

import pandas as pd

landslides = pd.read_csv("Global_Landslide_Catalog_Export_rows.csv")

landslides["event_date_parsed"] = pd.to_datetime(
    landslides["event_date"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce"
)

rain_triggers = ["rain", "downpour", "continuous_rain", "monsoon", "tropical_cyclone"]
landslides = landslides[landslides["landslide_trigger"].isin(rain_triggers)].copy()

landslides = landslides.dropna(subset=["latitude", "longitude", "event_date_parsed"])
landslides = landslides[landslides["location_accuracy"] != "unknown"]
landslides = landslides.drop_duplicates(subset=["latitude", "longitude", "event_date_parsed"])
landslides = landslides[
    landslides["latitude"].between(-90, 90) & landslides["longitude"].between(-180, 180)
]

print(f"Events remaining after cleaning: {len(landslides)}")
landslides.to_csv("landslides_cleaned.csv", index=False)

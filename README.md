# Elementary Cellular Automata Feature Engineering for Rainfall-Triggered Landslide Prediction

Code accompanying the manuscript "Binarized Rainfall Dynamics Through Wolfram's
Elementary Cellular Automata: A Novel Feature Engineering Approach to
Rainfall-Triggered Landslide Prediction," submitted to *Landslides* (Springer).

## Overview

This repository applies Wolfram's elementary cellular automata (ECA) as a
feature-engineering layer over binarized antecedent rainfall time series,
testing whether the resulting complexity descriptors improve landslide
classification beyond classical rainfall statistics alone.

## Data sources

- **Landslide events**: NASA's Global Landslide Catalog (GLC), publicly
  available at https://catalog.data.gov/dataset/global-landslide-catalog-export
- **Rainfall data**: ERA5 reanalysis, accessed via the Open-Meteo Historical
  Weather API (https://open-meteo.com/), free and requires no API key

## Pipeline

1. `01_data_cleaning.py` - filters the raw GLC export to rainfall-triggered
   events and removes missing/duplicate/low-accuracy records
2. `02_fetch_rainfall_positive.py` - fetches rainfall windows for landslide
   events (resumable, with retry-on-rate-limit)
3. `03_fetch_rainfall_negative.py` - builds temporally-shifted non-landslide
   control samples at the same locations
4. `04_binarization_and_eca_features.py` - truncates to a leakage-free 30-day
   pre-event window, binarizes (threshold and difference-sign channels), and
   extracts elementary CA features (density, entropy, change rate, divergence)
   across four rules, one per Wolfram behavioral class
5. `05_ablation_and_significance.py` - 4-configuration ablation study and
   paired repeated cross-validation significance test
6. `06_feature_importance.py` - Random Forest feature importance ranking
7. `figures/generate_figures.py` - generates the four manuscript figures

## A note on the antecedent window

Steps 2-3 fetch a 33-day window (30 days before through 2 days after each
date) for convenience. Step 4 explicitly truncates this to days 0-29 only
(the 30 days strictly before the event), deliberately excluding the event
day and the following two days so that the triggering rainfall itself
cannot leak into the predictive features. This truncation is essential;
skipping it will reproduce an earlier, leakage-affected version of this
analysis, not the results reported in the manuscript.

## Requirements

```
pip install -r requirements.txt
```

Python 3.10+ recommended.

## Reproducibility

All stochastic elements (train/test splits, Random Forest fitting) use a
fixed random seed (`random_state=42`) for exact reproducibility of reported
results.

## Citation

If you use this code, please cite the associated manuscript (details to be
added upon publication).

## License

MIT License, see `LICENSE`.

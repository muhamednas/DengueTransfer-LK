# DengueTransfer-LK — Data Pipeline

> Multi-district dengue outbreak forecasting with transfer learning  
> LB 3124 Data Visualisation and Storytelling — KDU  
> SDG 3 (Good Health) + SDG 10 (Reduced Inequalities)

---

## What this pipeline does

```
NASA POWER API  ──► fetch_climate.py      ──► data/interim/climate_panel_weekly.csv
                                                           │
GitHub dataset  ──► parse_github_dengue.py ──► data/interim/dengue_panel_weekly.csv
                                                           │
                              build_dataset.py ◄───────────┘
                                │
                    data/final/dengue_climate_panel.csv        (raw, for EDA)
                    data/final/dengue_climate_panel_normalised.csv
                    data/final/split_source.csv                (8 districts)
                    data/final/split_target.csv                (6 districts)
                    data/final/split_validation.csv            (11 districts)
                    data/final/normalisation_stats.csv
```

## District tiers

| Tier | Districts | Role |
|---|---|---|
| **source** | Colombo, Gampaha, Kalutara, Kandy, Galle, Kurunegala, Ratnapura, Kegalle | Train transfer model |
| **target** | Mullaitivu, Mannar, Kilinochchi, Vavuniya, Moneragala, Badulla | Few-shot fine-tuning |
| **validation** | Ampara, Trincomalee, Batticaloa, Anuradhapura, Polonnaruwa, Puttalam, Nuwara Eliya, Matale, Hambantota, Matara, Jaffna | Held-out evaluation |

## Setup

```bash
pip install pandas numpy requests beautifulsoup4 tqdm
```

## Step 1 — Climate data (automated)

```bash
python fetch_climate.py
# Fetches 2010–2024 from NASA POWER API for all 25 districts
# Takes ~5 minutes (rate-limited to respect API)

# To resume interrupted fetch:
python fetch_climate.py --resume

# Specific districts only:
python fetch_climate.py --districts Colombo Gampaha Kandy
```

## Step 2 — Dengue case data

**Primary script:** `parse_github_dengue.py` — parses any GitHub-hosted Sri Lanka dengue CSV
with flexible schema detection.

> **Note:** `fetch_dengue.py` was the original epid.gov.lk scraper. It has been superseded
> by `parse_github_dengue.py`, which handles the well-structured community datasets available
> on GitHub and is the recommended path. `fetch_dengue.py` is retained for reference but is
> no longer part of the active pipeline.

### Option A — Recommended: GitHub community dataset
Download the Sri Lanka weekly dengue dataset (e.g. Karasinghe et al. 2024 supplementary,
or any CSV with columns `year | week | district | cases`):

```bash
python parse_github_dengue.py --input path/to/dengue_data.csv
python parse_github_dengue.py --input path/to/dengue_data.csv --validate
```

The script auto-detects delimiters, normalises district name variants, and writes to
`data/interim/dengue_panel_weekly.csv`.

### Option B — Manual from WER PDFs
Collect data from `https://www.epid.gov.lk` and save as:
`data/raw/dengue_weekly_manual.csv`

Required columns:
```
district, year, week, cases
```
Example row: `Colombo, 2017, 28, 1972`

Then run:
```bash
python parse_github_dengue.py --input data/raw/dengue_weekly_manual.csv
```

## Step 3 — Build final dataset

```bash
python build_dataset.py

# With EDA stats export (use for paper tables):
python build_dataset.py --export-stats
```

## Features in the final dataset

| Feature group | Examples | Count |
|---|---|---|
| Climate (weekly) | rainfall_mm, temp_max_c, humidity_pct | 7 |
| Climate lags | rainfall_mm_lag4w, temp_mean_c_lag8w | 7 × 8 lags = 56 |
| Case lags (AR) | cases_lag1w, cases_lag4w, cases_lag12w | 8 |
| Rolling stats | cases_roll_mean_4w, cases_roll_std_8w | 6 |
| Temporal | week_sin, week_cos, month_sin, sw_monsoon | 8 |
| District static | log_pop_density, area_km2, district_lat | 3 |
| **Total** | | **~89 features** |

## Key design decisions (document in paper)

1. **Normalisation fitted on source tier only** — prevents data leakage into target districts
2. **Lag features based on literature** — 4–12 week lags match Aedes aegypti life cycle
3. **Outbreak label = district-specific 75th percentile** — avoids bias toward high-volume urban districts
4. **No random shuffling** — all splits are chronological (time-series integrity)

## AI tooling disclosure

Data collection scripts and pipeline code were developed with AI-assisted tooling (Claude, Anthropic).
All code was reviewed, validated, and executed by the authors.
Final dataset integrity was verified manually against source reports.

---

## Next steps (model training)

After running all three steps:
```
data/final/
  ├── dengue_climate_panel.csv            ← EDA, visualisation
  ├── dengue_climate_panel_normalised.csv ← model input
  ├── split_source.csv                    ← pretrain LSTM
  ├── split_target.csv                    ← fine-tune
  ├── split_validation.csv                ← evaluate
  └── normalisation_stats.csv             ← inverse transform predictions
```

Proceed to `notebooks/01_eda.ipynb` → `02_baseline.ipynb` → `03_transfer.ipynb`

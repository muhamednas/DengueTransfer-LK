"""
NASA POWER Climate Data Fetcher
================================
Downloads daily climate data for all Sri Lankan districts from NASA POWER API,
aggregates to weekly, and saves as CSV.

Usage:
    python fetch_climate.py
    python fetch_climate.py --districts Colombo Gampaha   # specific districts only
    python fetch_climate.py --resume                       # skip already-downloaded
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

# Add parent dir to path so config imports work
sys.path.insert(0, str(Path(__file__).parent))
from config import (
    DISTRICTS, END_YEAR, LAG_WEEKS, NASA_COMMUNITY, NASA_FORMAT,
    NASA_PARAMETERS, START_YEAR, DATA_RAW, DATA_INTERIM, LOGS_DIR,
)

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(LOGS_DIR, "fetch_climate.log")),
    ],
)
log = logging.getLogger(__name__)

# ─── NASA POWER constants ─────────────────────────────────────────────────────
BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAM_STR = ",".join(NASA_PARAMETERS)

# API rate limit: ~30 req/min. We sleep 2s between calls to be safe.
REQUEST_SLEEP = 2.0
MAX_RETRIES   = 4
RETRY_WAIT    = 10  # seconds


def build_url(lat: float, lon: float, start: str, end: str) -> str:
    """Build NASA POWER API URL for a single district and date window."""
    return (
        f"{BASE_URL}"
        f"?parameters={PARAM_STR}"
        f"&community={NASA_COMMUNITY}"
        f"&longitude={lon}"
        f"&latitude={lat}"
        f"&start={start}"
        f"&end={end}"
        f"&format={NASA_FORMAT}"
    )


def fetch_district_climate(district: str, lat: float, lon: float,
                            start_year: int, end_year: int) -> pd.DataFrame:
    """
    Fetch daily climate for one district across the full date range.
    Returns a DataFrame indexed by date with one column per parameter.
    """
    start_str = f"{start_year}0101"
    end_str   = f"{end_year}1231"

    url = build_url(lat, lon, start_str, end_str)
    log.info(f"  Fetching {district} ({lat:.4f}, {lon:.4f})  {start_year}–{end_year}")

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            break
        except (requests.RequestException, json.JSONDecodeError) as exc:
            log.warning(f"  Attempt {attempt}/{MAX_RETRIES} failed for {district}: {exc}")
            if attempt == MAX_RETRIES:
                log.error(f"  Giving up on {district}. Returning empty DataFrame.")
                return pd.DataFrame()
            time.sleep(RETRY_WAIT * attempt)

    # Parse NASA response structure
    # data["properties"]["parameter"] → {param_name: {date_str: value}}
    try:
        params_data = data["properties"]["parameter"]
    except (KeyError, TypeError) as exc:
        log.error(f"  Unexpected NASA response structure for {district}: {exc}")
        return pd.DataFrame()

    # Build daily DataFrame
    # NASA uses -999 for fill/missing — replace with NaN
    records = {}
    for param, date_vals in params_data.items():
        series = {}
        for date_str, val in date_vals.items():
            dt = pd.to_datetime(date_str, format="%Y%m%d")
            series[dt] = float(val) if float(val) != -999.0 else float("nan")
        records[param] = pd.Series(series)

    df = pd.DataFrame(records)
    df.index.name = "date"
    df = df.sort_index()

    # Rename columns to human-readable names
    rename_map = {
        "PRECTOTCORR":        "rainfall_mm",
        "T2M_MAX":            "temp_max_c",
        "T2M_MIN":            "temp_min_c",
        "T2M":                "temp_mean_c",
        "RH2M":               "humidity_pct",
        "WS2M":               "wind_speed_ms",
        "ALLSKY_SFC_SW_DWN":  "solar_kwh_m2",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    log.info(f"  {district}: {len(df)} daily records, "
             f"{df.isna().sum().sum()} NaN values across all parameters")
    return df


def daily_to_weekly(df_daily: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate daily climate to ISO week (Monday-anchored).
    Rainfall: sum. Temperature/humidity/wind/solar: mean.
    """
    if df_daily.empty:
        return df_daily

    df = df_daily.copy()
    # ISO week label = Monday of the week
    df["week_start"] = df.index.to_series().apply(
        lambda d: d - timedelta(days=d.weekday())
    )

    agg_rules = {}
    for col in df.columns:
        if col == "week_start":
            continue
        if "rainfall" in col:
            agg_rules[col] = "sum"
        else:
            agg_rules[col] = "mean"

    weekly = df.groupby("week_start").agg(agg_rules)
    weekly.index.name = "week_start"
    return weekly


def add_lag_features(df: pd.DataFrame, lags: list[int]) -> pd.DataFrame:
    """
    Add lagged versions of climate features.
    Lags are in weeks. Named rainfall_mm_lag4 etc.
    """
    lag_frames = [df]
    for lag in lags:
        lagged = df.shift(lag)
        lagged.columns = [f"{c}_lag{lag}w" for c in lagged.columns]
        lag_frames.append(lagged)
    return pd.concat(lag_frames, axis=1)


def process_all_districts(resume: bool = False,
                           target_districts: list[str] | None = None):
    """
    Main loop: fetch, aggregate, add lags, save per district.
    Also assembles the combined panel dataset.
    """
    districts_to_process = target_districts or list(DISTRICTS.keys())
    all_weekly = []

    for district in tqdm(districts_to_process, desc="Districts", unit="district"):
        info = DISTRICTS.get(district)
        if info is None:
            log.warning(f"District '{district}' not found in config. Skipping.")
            continue

        # ── Check resume ──────────────────────────────────────────────────
        raw_path     = os.path.join(DATA_RAW, f"climate_daily_{district.replace(' ', '_')}.csv")
        interim_path = os.path.join(DATA_INTERIM, f"climate_weekly_{district.replace(' ', '_')}.csv")

        if resume and os.path.exists(interim_path):
            log.info(f"  Skipping {district} (already processed, --resume active)")
            weekly = pd.read_csv(interim_path, index_col="week_start", parse_dates=True)
            weekly["district"] = district
            weekly["province"] = info["province"]
            weekly["tier"]     = info["tier"]
            all_weekly.append(weekly)
            continue

        # ── Fetch daily data ───────────────────────────────────────────────
        daily = fetch_district_climate(
            district, info["lat"], info["lon"], START_YEAR, END_YEAR
        )

        if daily.empty:
            log.warning(f"  No data for {district}. Skipping.")
            continue

        # Save raw daily
        daily.to_csv(raw_path)
        log.info(f"  Saved raw daily → {raw_path}")

        # ── Aggregate to weekly ────────────────────────────────────────────
        weekly = daily_to_weekly(daily)

        # ── Add lag features ──────────────────────────────────────────────
        weekly = add_lag_features(weekly, LAG_WEEKS)

        # ── Add district metadata ─────────────────────────────────────────
        weekly["district"] = district
        weekly["province"] = info["province"]
        weekly["tier"]     = info["tier"]

        # Save interim weekly
        weekly.to_csv(interim_path)
        log.info(f"  Saved weekly → {interim_path}")

        all_weekly.append(weekly)
        time.sleep(REQUEST_SLEEP)   # respect API rate limit

    # ── Assemble full panel ────────────────────────────────────────────────
    if not all_weekly:
        log.error("No district data collected. Check logs for errors.")
        return

    panel = pd.concat(all_weekly, axis=0).reset_index()
    panel = panel.rename(columns={"week_start": "week_start"})
    panel = panel.sort_values(["district", "week_start"]).reset_index(drop=True)

    # Fill any remaining NaN using linear interpolation within each district
    climate_cols = [c for c in panel.columns
                    if c not in ("district", "province", "tier", "week_start")]
    panel[climate_cols] = (
        panel.groupby("district")[climate_cols]
        .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
    )

    out_path = os.path.join(DATA_INTERIM, "climate_panel_weekly.csv")
    panel.to_csv(out_path, index=False)
    log.info(f"\nPanel saved → {out_path}")
    log.info(f"Shape: {panel.shape}  |  Districts: {panel['district'].nunique()}")
    log.info(f"Date range: {panel['week_start'].min()} → {panel['week_start'].max()}")

    # Quick data quality report
    missing = panel[climate_cols].isna().sum()
    if missing.sum() > 0:
        log.warning(f"Remaining NaN after interpolation:\n{missing[missing > 0]}")
    else:
        log.info("No remaining NaN values after interpolation.")

    return panel


def generate_sample_data(districts: list[str] | None = None) -> pd.DataFrame:
    """
    Generate realistic synthetic climate data for pipeline testing.
    Uses actual Sri Lanka climate statistics so the distributions are plausible.
    Call with: python fetch_climate.py --sample
    """
    import numpy as np
    np.random.seed(42)

    districts_to_use = districts or list(DISTRICTS.keys())
    all_weekly = []

    date_range = pd.date_range(
        start=f"{START_YEAR}-01-01",
        end=f"{END_YEAR}-12-31",
        freq="W-MON",  # Monday-anchored weekly
    )

    for district in districts_to_use:
        info = DISTRICTS[district]
        n = len(date_range)

        # Seasonal patterns (based on actual Sri Lanka climate)
        week_idx  = np.arange(n)
        phase_adj = 0 if info["province"] in ("Western", "Southern") else np.pi / 4

        # Rainfall: bimodal (SW + NE monsoon), higher in wet zone
        base_rain = 60 if info["province"] in ("Western", "Southern", "Sabaragamuwa") else 30
        rainfall  = np.clip(
            base_rain
            + 40 * np.sin(2 * np.pi * week_idx / 52 + phase_adj)
            + 20 * np.sin(4 * np.pi * week_idx / 52)
            + np.random.exponential(15, n),
            0, None
        )

        # Temperature: ~26–30°C mean, slight seasonal variation, cooler in central
        temp_base = 22 if info["province"] == "Central" else 27
        temp_mean = temp_base + 2 * np.sin(2 * np.pi * week_idx / 52) + np.random.normal(0, 0.5, n)

        weekly = pd.DataFrame({
            "week_start":    date_range,
            "rainfall_mm":   rainfall.round(2),
            "temp_max_c":    (temp_mean + 4 + np.random.normal(0, 0.3, n)).round(2),
            "temp_min_c":    (temp_mean - 4 + np.random.normal(0, 0.3, n)).round(2),
            "temp_mean_c":   temp_mean.round(2),
            "humidity_pct":  np.clip(75 + 10 * np.sin(2 * np.pi * week_idx / 52) + np.random.normal(0, 3, n), 50, 98).round(1),
            "wind_speed_ms": np.clip(2.5 + np.random.exponential(1, n), 0.5, 10).round(2),
            "solar_kwh_m2":  np.clip(5.5 - 1.5 * np.sin(2 * np.pi * week_idx / 52) + np.random.normal(0, 0.3, n), 3, 8).round(2),
        }).set_index("week_start")

        weekly = add_lag_features(weekly, LAG_WEEKS)
        weekly["district"] = district
        weekly["province"] = info["province"]
        weekly["tier"]     = info["tier"]

        interim_path = os.path.join(DATA_INTERIM, f"climate_weekly_{district.replace(' ', '_')}.csv")
        weekly.to_csv(interim_path)
        all_weekly.append(weekly.reset_index())

    panel = pd.concat(all_weekly, ignore_index=True)
    out_path = os.path.join(DATA_INTERIM, "climate_panel_weekly.csv")
    panel.to_csv(out_path, index=False)
    log.info(f"Sample data generated → {out_path}  {panel.shape}")
    log.warning("SAMPLE DATA — replace with real NASA POWER data before final analysis")
    return panel


def main():
    parser = argparse.ArgumentParser(description="Fetch NASA POWER climate data for Sri Lanka dengue study")
    parser.add_argument("--districts", nargs="+", metavar="DISTRICT",
                        help="Specific districts to fetch (default: all)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip districts that already have interim files")
    parser.add_argument("--sample", action="store_true",
                        help="Generate synthetic sample data for pipeline testing (no API needed)")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("DengueTransfer-LK  |  Climate Data Fetcher")
    log.info(f"Date range:   {START_YEAR}–{END_YEAR}")
    log.info(f"Districts:    {len(DISTRICTS)} configured")
    log.info(f"Parameters:   {', '.join(NASA_PARAMETERS)}")
    log.info(f"Lag windows:  {LAG_WEEKS} weeks")
    log.info("=" * 60)

    if args.sample:
        log.info("SAMPLE MODE — generating synthetic data for pipeline testing")
        generate_sample_data(args.districts)
    else:
        process_all_districts(
            resume=args.resume,
            target_districts=args.districts,
        )


if __name__ == "__main__":
    main()

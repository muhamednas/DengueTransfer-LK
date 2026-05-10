"""
Dataset Merger & Feature Engineering
======================================
Merges climate panel + dengue cases panel into the final research dataset.
Adds all engineered features needed for transfer learning experiments.

Usage:
    python build_dataset.py
    python build_dataset.py --no-lags      # skip lag features (faster)
    python build_dataset.py --export-stats # export EDA statistics tables
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    DISTRICTS, LAG_WEEKS, OUTBREAK_PERCENTILE,
    DATA_INTERIM, DATA_FINAL, LOGS_DIR,
)

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(LOGS_DIR, "build_dataset.log")),
    ],
)
log = logging.getLogger(__name__)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_climate(path: str) -> pd.DataFrame:
    """Load the weekly climate panel CSV and parse week_start as datetime."""
    df = pd.read_csv(path, parse_dates=["week_start"])
    df["week_start"] = pd.to_datetime(df["week_start"])
    log.info(f"Climate panel loaded: {df.shape}  |  Districts: {df['district'].nunique()}")
    return df


def load_dengue(path: str) -> pd.DataFrame:
    """Load the weekly dengue panel CSV, coerce cases to int, and snap week_start to Monday."""
    df = pd.read_csv(path, parse_dates=["week_start"])
    df["week_start"] = pd.to_datetime(df["week_start"])
    df["cases"] = pd.to_numeric(df["cases"], errors="coerce").fillna(0).astype(int)
    # Snap week_start to Monday so it aligns with the Monday-based climate panel.
    # Dengue data anchors weeks to Saturday; climate data to Monday.
    offsets = (7 - df["week_start"].dt.dayofweek) % 7
    df["week_start"] = df["week_start"] + pd.to_timedelta(offsets, unit="D")
    log.info(f"Dengue panel loaded: {df.shape}  |  Districts: {df['district'].nunique()}")
    return df


def merge_panels(climate: pd.DataFrame, dengue: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join dengue onto climate (climate drives the time grid).
    """
    # Keep only the metadata columns we need from climate (not duplicates)
    climate_cols = [c for c in climate.columns
                    if c not in ("province", "tier")]  # these come from dengue side

    merged = pd.merge(
        dengue[["district", "week_start", "cases", "is_outbreak"]],
        climate[climate_cols],
        on=["district", "week_start"],
        how="inner",
    )

    # Re-attach district metadata
    meta = pd.DataFrame([
        {"district": d, "province": v["province"], "tier": v["tier"]}
        for d, v in DISTRICTS.items()
    ])
    merged = merged.merge(meta, on="district", how="left")

    log.info(f"Merged dataset: {merged.shape}")
    log.info(f"Date range: {merged['week_start'].min().date()} → {merged['week_start'].max().date()}")
    return merged


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add calendar-based features that capture monsoon seasonality.
    """
    df = df.copy()
    df["year"]         = df["week_start"].dt.year
    df["week_of_year"] = df["week_start"].dt.isocalendar().week.astype(int)
    df["month"]        = df["week_start"].dt.month

    # Cyclical encoding so the model sees week 1 and week 52 as adjacent
    df["week_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["week_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 52)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Monsoon flags (Sri Lanka seasons)
    # Southwest monsoon: May–September
    # Northeast monsoon: December–February
    df["sw_monsoon"] = df["month"].isin([5, 6, 7, 8, 9]).astype(int)
    df["ne_monsoon"] = df["month"].isin([12, 1, 2]).astype(int)
    df["inter_monsoon"] = (~df["sw_monsoon"].astype(bool) &
                           ~df["ne_monsoon"].astype(bool)).astype(int)

    log.info("Added temporal features: year, week_of_year, cyclical encoding, monsoon flags")
    return df


def add_case_lag_features(df: pd.DataFrame, lags: list[int]) -> pd.DataFrame:
    """
    Add lagged case counts as autoregressive features.
    These are the most important features for the forecasting head.
    """
    df = df.copy().sort_values(["district", "week_start"])
    for lag in lags:
        col_name = f"cases_lag{lag}w"
        df[col_name] = df.groupby("district")["cases"].shift(lag)

    # Rolling statistics (capture trend and volatility)
    for window in [4, 8, 12]:
        df[f"cases_roll_mean_{window}w"] = (
            df.groupby("district")["cases"]
            .transform(lambda s: s.shift(1).rolling(window=window, min_periods=1).mean())
        )
        df[f"cases_roll_std_{window}w"] = (
            df.groupby("district")["cases"]
            .transform(lambda s: s.shift(1).rolling(window=window, min_periods=1).std().fillna(0))
        )

    log.info(f"Added case lag features: {lags} weeks + rolling stats")
    return df


def add_district_static_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add district-level static covariates.
    Population density and geographic features help the transfer learning model
    understand which districts are 'similar'.
    """
    # Population density (persons/km²) — 2012 Census Sri Lanka
    # Source: Department of Census and Statistics, Sri Lanka
    pop_density = {
        "Colombo":      3397, "Gampaha":      1650, "Kalutara":      586,
        "Kandy":         715, "Matale":        272, "Nuwara Eliya":  346,
        "Galle":         694, "Hambantota":    133, "Matara":        626,
        "Jaffna":        494, "Kilinochchi":    58, "Mannar":         52,
        "Vavuniya":       73, "Mullaitivu":     40, "Batticaloa":    183,
        "Ampara":        175, "Trincomalee":   158, "Kurunegala":    337,
        "Puttalam":      167, "Anuradhapura":   99, "Polonnaruwa":   113,
        "Badulla":       287, "Moneragala":     80, "Ratnapura":     337,
        "Kegalle":       634,
    }

    # District area (km²)
    area_km2 = {
        "Colombo":      676, "Gampaha":     1387, "Kalutara":     1598,
        "Kandy":       1940, "Matale":      1993, "Nuwara Eliya": 1741,
        "Galle":       1634, "Hambantota":  2593, "Matara":       1270,
        "Jaffna":      1025, "Kilinochchi": 1205, "Mannar":       1996,
        "Vavuniya":    1967, "Mullaitivu":  2617, "Batticaloa":   2854,
        "Ampara":      4415, "Trincomalee": 2727, "Kurunegala":   4812,
        "Puttalam":    3072, "Anuradhapura":7179, "Polonnaruwa":  3403,
        "Badulla":     2861, "Moneragala":  5639, "Ratnapura":    3275,
        "Kegalle":     1693,
    }

    # District latitude (proxy for climate zone — north/south gradient)
    district_lat = {d: v["lat"] for d, v in DISTRICTS.items()}

    df = df.copy()
    df["pop_density"]   = df["district"].map(pop_density)
    df["area_km2"]      = df["district"].map(area_km2)
    df["district_lat"]  = df["district"].map(district_lat)

    # Log-transform population density (highly skewed)
    df["log_pop_density"] = np.log1p(df["pop_density"])

    log.info("Added static district features: population density, area, latitude")
    return df


def normalise_features(df: pd.DataFrame,
                        fit_on_tier: str = "source") -> tuple[pd.DataFrame, dict]:
    """
    Z-score normalise all numeric feature columns.
    CRITICAL for transfer learning: fit normalisation stats on SOURCE districts only,
    then apply the same stats to target districts.
    This prevents data leakage and correctly simulates the deployment scenario.

    Returns: normalised DataFrame + dict of {col: (mean, std)} for inverse transform.
    """
    # Columns we never normalise
    exclude = {
        "district", "province", "tier", "week_start",
        "year", "month", "week_of_year",
        "is_outbreak",           # binary label
        "sw_monsoon", "ne_monsoon", "inter_monsoon",  # binary flags
    }

    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in exclude
    ]

    # Compute stats on source tier only
    source_df = df[df["tier"] == fit_on_tier]
    stats = {}
    for col in numeric_cols:
        mean = source_df[col].mean()
        std  = source_df[col].std()
        if std == 0 or np.isnan(std):
            std = 1.0  # avoid division by zero for near-constant columns
        stats[col] = (mean, std)

    df_norm = df.copy()
    for col, (mean, std) in stats.items():
        df_norm[col] = (df_norm[col] - mean) / std

    log.info(f"Normalised {len(stats)} features using stats from '{fit_on_tier}' tier")
    return df_norm, stats


def export_eda_stats(df: pd.DataFrame, out_dir: str):
    """Export summary statistics tables for use in the paper."""
    os.makedirs(out_dir, exist_ok=True)

    # 1. Overall summary
    summary = df.groupby(["district", "tier"])["cases"].agg(
        ["mean", "std", "min", "max", "count"]
    ).round(2)
    summary.to_csv(os.path.join(out_dir, "cases_summary_by_district.csv"))
    log.info(f"EDA: cases summary → {out_dir}/cases_summary_by_district.csv")

    # 2. Annual totals by district
    annual = (
        df.groupby(["district", "tier", "year"])["cases"]
        .sum()
        .reset_index()
        .pivot(index="year", columns="district", values="cases")
    )
    annual.to_csv(os.path.join(out_dir, "annual_cases_by_district.csv"))
    log.info(f"EDA: annual totals → {out_dir}/annual_cases_by_district.csv")

    # 3. Outbreak rate by district
    outbreak_rate = (
        df.groupby(["district", "tier"])["is_outbreak"]
        .mean()
        .reset_index()
        .rename(columns={"is_outbreak": "outbreak_rate"})
        .sort_values("outbreak_rate", ascending=False)
    )
    outbreak_rate["outbreak_rate"] = outbreak_rate["outbreak_rate"].map("{:.1%}".format)
    outbreak_rate.to_csv(os.path.join(out_dir, "outbreak_rates.csv"), index=False)
    log.info(f"EDA: outbreak rates → {out_dir}/outbreak_rates.csv")

    # 4. Missing data report
    missing = df.isnull().sum().reset_index()
    missing.columns = ["column", "missing_count"]
    missing["missing_pct"] = (missing["missing_count"] / len(df) * 100).round(2)
    missing = missing[missing["missing_count"] > 0].sort_values("missing_count", ascending=False)
    missing.to_csv(os.path.join(out_dir, "missing_data_report.csv"), index=False)
    log.info(f"EDA: missing data → {out_dir}/missing_data_report.csv")

    log.info(f"All EDA stats exported to {out_dir}")


def split_by_tier(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into source / target / validation sets.
    Maintains chronological order within each split — NO random shuffling.
    """
    source     = df[df["tier"] == "source"].copy()
    target     = df[df["tier"] == "target"].copy()
    validation = df[df["tier"] == "validation"].copy()

    log.info(f"Split → source: {len(source):,} rows  |  "
             f"target: {len(target):,} rows  |  "
             f"validation: {len(validation):,} rows")
    return source, target, validation


def main():
    parser = argparse.ArgumentParser(description="Build final DengueTransfer-LK dataset")
    parser.add_argument("--no-lags",       action="store_true", help="Skip lag features")
    parser.add_argument("--export-stats",  action="store_true", help="Export EDA statistics")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("DengueTransfer-LK  |  Dataset Builder")
    log.info("=" * 60)

    # ── Load panels ───────────────────────────────────────────────────────
    climate_path = os.path.join(DATA_INTERIM, "climate_panel_weekly.csv")
    dengue_path  = os.path.join(DATA_INTERIM, "dengue_panel_weekly.csv")

    if not os.path.exists(climate_path):
        log.error(f"Climate panel not found: {climate_path}")
        log.error("Run: python fetch_climate.py")
        return

    if not os.path.exists(dengue_path):
        log.error(f"Dengue panel not found: {dengue_path}")
        log.error("Run: python fetch_dengue.py  (or supply dengue_weekly_manual.csv)")
        return

    climate = load_climate(climate_path)
    dengue  = load_dengue(dengue_path)

    # ── Merge ─────────────────────────────────────────────────────────────
    df = merge_panels(climate, dengue)

    # ── Feature engineering ───────────────────────────────────────────────
    df = add_temporal_features(df)
    df = add_district_static_features(df)

    if not args.no_lags:
        df = add_case_lag_features(df, LAG_WEEKS)

    # ── Drop rows with NaN in key columns ─────────────────────────────────
    # (early rows will have NaN from lags — expected)
    key_cols = ["cases", "rainfall_mm", "temp_mean_c"]
    before = len(df)
    df = df.dropna(subset=key_cols)
    log.info(f"Dropped {before - len(df)} rows with NaN in key columns")

    # ── Normalise ─────────────────────────────────────────────────────────
    df_norm, norm_stats = normalise_features(df, fit_on_tier="source")

    # Save normalisation stats for inference/inverse transform
    norm_df = pd.DataFrame(
        [(col, mean, std) for col, (mean, std) in norm_stats.items()],
        columns=["feature", "mean", "std"],
    )
    norm_df.to_csv(os.path.join(DATA_FINAL, "normalisation_stats.csv"), index=False)

    # ── Save outputs ──────────────────────────────────────────────────────
    # Raw (unnormalised) — for EDA and visualisation
    df.to_csv(os.path.join(DATA_FINAL, "dengue_climate_panel.csv"), index=False)
    log.info(f"Saved raw panel → {DATA_FINAL}/dengue_climate_panel.csv  {df.shape}")

    # Normalised — for model training
    df_norm.to_csv(os.path.join(DATA_FINAL, "dengue_climate_panel_normalised.csv"), index=False)
    log.info(f"Saved normalised → {DATA_FINAL}/dengue_climate_panel_normalised.csv")

    # Split files
    source, target, validation = split_by_tier(df_norm)
    source.to_csv(os.path.join(DATA_FINAL, "split_source.csv"),     index=False)
    target.to_csv(os.path.join(DATA_FINAL, "split_target.csv"),     index=False)
    validation.to_csv(os.path.join(DATA_FINAL, "split_validation.csv"), index=False)
    log.info("Saved tier splits → split_source/target/validation.csv")

    # ── EDA stats export ──────────────────────────────────────────────────
    if args.export_stats:
        export_eda_stats(df, os.path.join(DATA_FINAL, "eda_stats"))

    # ── Final summary ─────────────────────────────────────────────────────
    log.info("\n" + "═" * 60)
    log.info("DATASET BUILD COMPLETE")
    log.info("═" * 60)
    log.info(f"Final shape:          {df.shape}")
    log.info(f"Features:             {len(df.columns)} columns")
    log.info(f"Source districts:     {df[df['tier']=='source']['district'].nunique()}")
    log.info(f"Target districts:     {df[df['tier']=='target']['district'].nunique()}")
    log.info(f"Validation districts: {df[df['tier']=='validation']['district'].nunique()}")
    log.info(f"Overall outbreak rate:{df['is_outbreak'].mean():.1%}")
    log.info("═" * 60)


if __name__ == "__main__":
    main()

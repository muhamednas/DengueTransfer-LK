"""
GitHub Dengue Dataset Parser
==============================
Parses the Sri Lanka dengue dataset found on GitHub with schema:
    year | week | start.date | end.date | district | cases

Usage:
    python parse_github_dengue.py --input path/to/dengue_data.csv
    python parse_github_dengue.py --input path/to/dengue_data.csv --validate
    python parse_github_dengue.py --input path/to/dengue_data.csv --show-schema
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    DISTRICTS, START_YEAR, END_YEAR, OUTBREAK_PERCENTILE,
    DATA_RAW, DATA_INTERIM, LOGS_DIR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(LOGS_DIR, "parse_github_dengue.log"),
                            encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

DISTRICT_NAME_MAP = {
    "Colombo": "Colombo", "Gampaha": "Gampaha", "Kalutara": "Kalutara",
    "Kandy": "Kandy", "Matale": "Matale", "Galle": "Galle",
    "Hambantota": "Hambantota", "Matara": "Matara", "Jaffna": "Jaffna",
    "Kilinochchi": "Kilinochchi", "Mannar": "Mannar", "Vavuniya": "Vavuniya",
    "Mullaitivu": "Mullaitivu", "Batticaloa": "Batticaloa", "Ampara": "Ampara",
    "Trincomalee": "Trincomalee", "Kurunegala": "Kurunegala", "Puttalam": "Puttalam",
    "Anuradhapura": "Anuradhapura", "Polonnaruwa": "Polonnaruwa", "Badulla": "Badulla",
    "Moneragala": "Moneragala", "Ratnapura": "Ratnapura", "Kegalle": "Kegalle",
    # Spelling variants
    "NuwaraEliya": "Nuwara Eliya", "Nuwara Eliya": "Nuwara Eliya",
    "NuwaraEli": "Nuwara Eliya", "Nuwara-Eliya": "Nuwara Eliya",
    "Nuwara_Eliya": "Nuwara Eliya", "Nuwaraeliya": "Nuwara Eliya",
    "Monaragala": "Moneragala", "Hambanthota": "Hambantota",
    "Hambantho": "Hambantota", "Trinco": "Trincomalee",
    "Trincomale": "Trincomalee", "Mulativu": "Mullaitivu",
    "Mullativu": "Mullaitivu", "Amparai": "Ampara",
    "Anuradhap": "Anuradhapura", "Polonnaruw": "Polonnaruwa",
    "Batticaloa ": "Batticaloa",
    # Kalmune is Kalmunai — a town in Ampara district
    "Kalmune": "Ampara", "Kalmunai": "Ampara", "Kalmunei": "Ampara",
}

KNOWN_DISTRICTS = set(DISTRICTS.keys())


def detect_separator(filepath):
    """Detect the column separator (comma, tab, or semicolon) from the first line."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline()
    if "\t" in first_line:
        return "\t"
    if ";" in first_line:
        return ";"
    return ","


def load_raw(filepath):
    """Load the raw CSV into a DataFrame with whitespace-stripped, lowercased column names."""
    sep = detect_separator(filepath)
    log.info(f"Detected separator: {repr(sep)}")
    df = pd.read_csv(
        filepath, sep=sep, encoding="utf-8-sig", dtype=str,
        na_values=["", "NA", "N/A", "null", "NULL", "-", "--"],
    )
    df.columns = [c.strip().lower().replace(".", "_") for c in df.columns]
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip()
    log.info(f"Raw file loaded: {df.shape}  columns: {list(df.columns)}")
    return df


def normalise_columns(df):
    """Rename aliased column names to the standard schema: year, week, district, cases."""
    col_aliases = {
        "year":       ["year", "yr"],
        "week":       ["week", "wk", "epiweek", "epi_week", "iso_week"],
        "start_date": ["start_date", "start_date", "startdate", "week_start"],
        "end_date":   ["end_date", "end_date", "enddate", "week_end"],
        "district":   ["district", "dist", "area", "region", "location", "name"],
        "cases":      ["cases", "count", "dengue_cases", "patient_count", "reported"],
    }
    rename_map = {}
    for standard, aliases in col_aliases.items():
        for alias in aliases:
            if alias in df.columns:
                rename_map[alias] = standard
                break
    df = df.rename(columns=rename_map)
    missing = [c for c in ["year", "week", "district", "cases"] if c not in df.columns]
    if missing:
        log.error(f"Missing required columns: {missing}")
        log.error(f"Available columns: {list(df.columns)}")
        raise ValueError(f"Missing required columns: {missing}")
    return df


def normalise_districts(df):
    """Map district name variants to canonical names and merge sub-district rows by summing cases."""
    original = df["district"].unique()
    log.info(f"Unique districts in raw data ({len(original)}): {sorted(original)}")

    def map_district(name):
        if name in DISTRICT_NAME_MAP:
            return DISTRICT_NAME_MAP[name]
        if name.title() in DISTRICT_NAME_MAP:
            return DISTRICT_NAME_MAP[name.title()]
        return name

    df["district"] = df["district"].apply(map_district)
    unmapped = set(df["district"].unique()) - KNOWN_DISTRICTS
    if unmapped:
        log.warning(f"Unmapped districts: {unmapped}")

    group_cols = ["year", "week", "district"]
    if "start_date" in df.columns:
        group_cols.append("start_date")
    if "end_date" in df.columns:
        group_cols.append("end_date")

    before = len(df)
    df = df.groupby(group_cols, as_index=False)["cases"].sum()
    if len(df) != before:
        log.info(f"Merged Kalmune into Ampara: {before} -> {len(df)} rows")
    return df


def parse_dates(df):
    """Parse start_date to week_start datetime, falling back to ISO year/week computation."""
    if "start_date" in df.columns:
        for fmt in ["%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"]:
            try:
                df["week_start"] = pd.to_datetime(df["start_date"], format=fmt)
                log.info(f"Parsed start_date with format: {fmt}")
                break
            except (ValueError, TypeError):
                continue
        else:
            log.warning("Could not parse start_date, computing from year/week")
            df["week_start"] = df.apply(
                lambda r: _iso_week_to_monday(int(r["year"]), int(r["week"])), axis=1
            )
    else:
        df["week_start"] = df.apply(
            lambda r: _iso_week_to_monday(int(r["year"]), int(r["week"])), axis=1
        )
    return df


def _iso_week_to_monday(year, week):
    """Return the Monday date for the given ISO calendar year and week number."""
    from datetime import date, timedelta
    jan4 = date(year, 1, 4)
    week1_monday = jan4 - timedelta(days=jan4.weekday())
    return pd.Timestamp(week1_monday + timedelta(weeks=week - 1))


def clean_cases(df):
    """Coerce cases to int, clamping negative values to zero and filling NaN with 0."""
    df["cases"] = pd.to_numeric(df["cases"], errors="coerce")
    neg = df["cases"] < 0
    if neg.sum() > 0:
        log.warning(f"Found {neg.sum()} negative values, setting to 0")
        df.loc[neg, "cases"] = 0
    df["cases"] = df["cases"].fillna(0).astype(int)
    return df


def add_outbreak_labels(df):
    """Add is_outbreak flag: 1 where cases exceed the district's OUTBREAK_PERCENTILE threshold."""
    thresholds = (
        df.groupby("district")["cases"]
        .quantile(OUTBREAK_PERCENTILE / 100)
        .rename("threshold")
    )
    df = df.merge(thresholds, on="district", how="left")
    df["is_outbreak"] = (df["cases"] > df["threshold"]).astype(int)
    df = df.drop(columns=["threshold"])
    log.info(f"Outbreak labels added. Overall rate: {df['is_outbreak'].mean():.1%}")
    return df


def filter_date_range(df):
    """Drop rows outside the configured START_YEAR–END_YEAR window."""
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    before = len(df)
    df = df[(df["year"] >= START_YEAR) & (df["year"] <= END_YEAR)].copy()
    if len(df) != before:
        log.info(f"Filtered to {START_YEAR}-{END_YEAR}: dropped {before - len(df)} rows")
    return df


def validate_and_report(df):
    """Print a data quality report to stdout; called by the --validate flag."""
    print("\n" + "="*60)
    print("DATA QUALITY REPORT")
    print("="*60)
    print(f"Total records:   {len(df):,}")
    print(f"Districts:       {df['district'].nunique()}")
    print(f"Date range:      {df['week_start'].min().date()} to {df['week_start'].max().date()}")
    print(f"Years:           {int(df['year'].min())} to {int(df['year'].max())}")
    print(f"Zero-case weeks: {(df['cases'] == 0).sum():,} ({(df['cases'] == 0).mean():.1%})")
    print(f"Outbreak weeks:  {df['is_outbreak'].sum():,} ({df['is_outbreak'].mean():.1%})")

    print("\nTop 5 districts by total cases:")
    top5 = df.groupby("district")["cases"].sum().sort_values(ascending=False).head(5)
    for d, c in top5.items():
        print(f"  {d:20s}: {c:,}")

    print("\nPeak years nationally:")
    annual = df.groupby("year")["cases"].sum().sort_values(ascending=False)
    for yr, c in annual.head(5).items():
        print(f"  {int(yr)}: {c:,}")

    missing = KNOWN_DISTRICTS - set(df["district"].unique())
    if missing:
        print(f"\nWARNING - Missing districts: {missing}")
    else:
        print("\nAll 25 districts present.")

    print("\nCompleteness per district:")
    expected = (END_YEAR - START_YEAR + 1) * 52
    comp = df.groupby("district")["week"].count() / expected * 100
    for d, pct in comp.sort_values().items():
        tier = DISTRICTS.get(d, {}).get("tier", "?")
        flag = " <-- CHECK" if pct < 80 else ""
        print(f"  {d:20s} [{tier:10s}]: {pct:5.1f}%{flag}")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Parse GitHub dengue dataset")
    parser.add_argument("--input",       required=True, help="Path to CSV file")
    parser.add_argument("--validate",    action="store_true", help="Run validation report")
    parser.add_argument("--show-schema", action="store_true", help="Show schema and exit")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        log.error(f"File not found: {args.input}")
        sys.exit(1)

    log.info("=" * 60)
    log.info("DengueTransfer-LK  |  GitHub Dataset Parser")
    log.info(f"Input: {args.input}")
    log.info("=" * 60)

    df = load_raw(args.input)

    if args.show_schema:
        print(f"\nColumns: {list(df.columns)}")
        print(f"\nFirst 5 rows:\n{df.head(5).to_string()}")
        if "district" in df.columns:
            print(f"\nDistricts: {sorted(df['district'].unique())}")
        return

    df = normalise_columns(df)
    df = normalise_districts(df)
    df = parse_dates(df)
    df = clean_cases(df)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype(int)
    df["week"] = pd.to_numeric(df["week"], errors="coerce").astype(int)
    df = filter_date_range(df)
    df = add_outbreak_labels(df)
    df = df.sort_values(["district", "year", "week"]).reset_index(drop=True)

    final_cols = ["district", "year", "week", "week_start", "cases", "is_outbreak"]
    if "end_date" in df.columns:
        final_cols.insert(4, "end_date")
    df = df[[c for c in final_cols if c in df.columns]]

    out_path = os.path.join(DATA_INTERIM, "dengue_panel_weekly.csv")
    df.to_csv(out_path, index=False)
    df.to_csv(os.path.join(DATA_RAW, "dengue_weekly_manual.csv"), index=False)

    print(f"\nSaved to: {out_path}")
    print(f"Shape: {df.shape}")
    print(f"Districts: {df['district'].nunique()} | Total cases: {df['cases'].sum():,}")

    if args.validate:
        validate_and_report(df)


if __name__ == "__main__":
    main()
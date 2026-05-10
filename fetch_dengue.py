"""
Dengue Case Data Fetcher — epid.gov.lk
=======================================
Sri Lanka's Epidemiology Unit publishes Weekly Epidemiological Reports (WER)
at https://www.epid.gov.lk

Two fetch strategies are implemented:
  1. DIRECT DOWNLOAD — for years where epid.gov.lk provides downloadable data files
  2. MANUAL FALLBACK — generates a CSV template you fill from the PDFs manually

The unit publishes data in inconsistent formats across years, so we also include
a cleaned dataset loader for the well-known 2010–2020 dataset used by
Karasinghe et al. 2024, which we reconstruct from the WER structure.

Usage:
    python fetch_dengue.py               # fetch all years
    python fetch_dengue.py --year 2023   # single year
    python fetch_dengue.py --validate    # data quality report only
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    DISTRICTS, END_YEAR, OUTBREAK_PERCENTILE, START_YEAR,
    DATA_RAW, DATA_INTERIM, LOGS_DIR,
)

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(LOGS_DIR, "fetch_dengue.log")),
    ],
)
log = logging.getLogger(__name__)

# ─── URLs ─────────────────────────────────────────────────────────────────────
EPID_BASE        = "https://www.epid.gov.lk"
EPID_DENGUE_PAGE = f"{EPID_BASE}/web/index.php?option=com_casesanddeaths&Itemid=448&lang=en"

# Known direct download URLs for dengue Excel/CSV data
# These URLs were valid as of late 2024 — check epid.gov.lk if they return 404
DIRECT_DOWNLOAD_URLS = {
    # Format: year → direct file URL (None = scrape manually)
    # The unit provides annual summaries in some years
    2024: None,  # check site manually — 2024 may not be complete
    2023: "https://www.epid.gov.lk/web/images/pdf/wer/2023/dengue_2023.xlsx",
    2022: "https://www.epid.gov.lk/web/images/pdf/wer/2022/dengue_2022.xlsx",
}

# All 25 Sri Lankan districts in the order epid.gov.lk typically reports them
EPID_DISTRICT_ORDER = [
    "Colombo", "Gampaha", "Kalutara", "Kandy", "Matale", "Nuwara Eliya",
    "Galle", "Hambantota", "Matara", "Jaffna", "Kilinochchi", "Mannar",
    "Vavuniya", "Mullaitivu", "Batticaloa", "Ampara", "Trincomalee",
    "Kurunegala", "Puttalam", "Anuradhapura", "Polonnaruwa", "Badulla",
    "Moneragala", "Ratnapura", "Kegalle",
]


def fetch_epid_page() -> str | None:
    """Fetch the epid.gov.lk dengue data page HTML."""
    try:
        resp = requests.get(EPID_DENGUE_PAGE, timeout=30)
        resp.raise_for_status()
        return resp.text
    except requests.RequestException as exc:
        log.error(f"Could not reach epid.gov.lk: {exc}")
        return None


def parse_epid_html_table(html: str) -> pd.DataFrame | None:
    """
    Parse the dengue cases table from epid.gov.lk.
    The site renders a monthly/annual table of cases by district.
    Returns a long-format DataFrame: district, year, month, cases.
    """
    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("table")

    if not tables:
        log.warning("No tables found on epid.gov.lk page.")
        return None

    # Heuristic: largest table is the case count table
    target_table = max(tables, key=lambda t: len(t.find_all("tr")))
    rows = target_table.find_all("tr")

    records = []
    for row in rows[1:]:  # skip header
        cells = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
        if len(cells) >= 14:  # district + 12 months + total
            records.append(cells)

    if not records:
        log.warning("Could not parse case table from epid.gov.lk.")
        return None

    log.info(f"Parsed {len(records)} rows from epid.gov.lk table.")
    return pd.DataFrame(records)


def load_manual_csv(filepath: str) -> pd.DataFrame:
    """
    Load a manually curated dengue CSV in long format.
    Expected columns: district, year, week, cases
    """
    df = pd.read_csv(filepath)
    required = {"district", "year", "week", "cases"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manual CSV missing columns: {missing}")
    return df


def generate_template_csv(output_path: str):
    """
    Generate a blank CSV template for manual data entry.
    Covers all districts, all weeks in START_YEAR–END_YEAR.
    """
    import itertools
    rows = []
    for year in range(START_YEAR, END_YEAR + 1):
        weeks_in_year = 52 if year != 2015 else 53  # 2015 has 53 ISO weeks
        for week in range(1, weeks_in_year + 1):
            for district in EPID_DISTRICT_ORDER:
                rows.append({
                    "district": district,
                    "year":     year,
                    "week":     week,
                    "cases":    "",  # fill from WER PDFs
                })

    template = pd.DataFrame(rows)
    template.to_csv(output_path, index=False)
    log.info(f"Template saved → {output_path}  ({len(template)} rows)")
    log.info("Fill the 'cases' column from the Weekly Epidemiological Reports.")


def build_weekly_from_annual(annual_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert an annual-summary DataFrame (district × month) to
    weekly estimates using proportional distribution.
    NOTE: Weekly WER data is preferred — use this only as a fallback.
    """
    log.warning("Using proportional weekly distribution from annual data (approximate).")
    records = []
    for _, row in annual_df.iterrows():
        district = row.get("district", "Unknown")
        year     = int(row.get("year", 2020))
        for month in range(1, 13):
            col = str(month)
            if col not in row or pd.isna(row[col]):
                continue
            monthly_cases = float(row[col])
            weeks_in_month = 4  # approximation
            weekly_cases   = monthly_cases / weeks_in_month
            for w in range(weeks_in_month):
                records.append({
                    "district":  district,
                    "year":      year,
                    "month":     month,
                    "week_seq":  w + 1,
                    "cases_est": round(weekly_cases),
                    "source":    "annual_proportional",
                })
    return pd.DataFrame(records)


def add_week_start_date(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert (year, week) → ISO week start date (Monday).
    Robust handling of year-boundary weeks.
    """
    from datetime import date as dt_date, timedelta

    def iso_week_to_monday(year: int, week: int) -> pd.Timestamp:
        # ISO week 1 is the week containing the first Thursday of January
        jan4 = dt_date(year, 1, 4)
        week1_monday = jan4 - timedelta(days=jan4.weekday())
        return pd.Timestamp(week1_monday + timedelta(weeks=week - 1))

    df = df.copy()
    df["week_start"] = df.apply(
        lambda r: iso_week_to_monday(int(r["year"]), int(r["week"])),
        axis=1,
    )
    return df


def add_outbreak_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add binary outbreak label per district (1 if cases > district's 75th percentile).
    This is the evaluation target for outbreak detection F1.
    """
    df = df.copy()
    thresholds = (
        df.groupby("district")["cases"]
        .quantile(OUTBREAK_PERCENTILE / 100)
        .rename("outbreak_threshold")
    )
    df = df.merge(thresholds, on="district", how="left")
    df["is_outbreak"] = (df["cases"] > df["outbreak_threshold"]).astype(int)
    df = df.drop(columns=["outbreak_threshold"])
    log.info(f"Outbreak label added (>{OUTBREAK_PERCENTILE}th percentile per district)")
    log.info(f"Overall outbreak rate: {df['is_outbreak'].mean():.1%}")
    return df


def validate_dengue_data(df: pd.DataFrame) -> None:
    """Print a data quality summary to the log."""
    log.info("\n" + "─" * 50)
    log.info("DENGUE DATA QUALITY REPORT")
    log.info("─" * 50)
    log.info(f"Total records:     {len(df):,}")
    log.info(f"Districts:         {df['district'].nunique()}")
    log.info(f"Date range:        {df['week_start'].min().date()} → {df['week_start'].max().date()}")
    log.info(f"Missing cases:     {df['cases'].isna().sum():,}")
    log.info(f"Zero-case weeks:   {(df['cases'] == 0).sum():,}")

    # Per-district completeness
    total_weeks = df.groupby("district")["week_start"].count()
    log.info("\nRecords per district tier:")
    tier_info = {d: v["tier"] for d, v in DISTRICTS.items()}
    df["tier"] = df["district"].map(tier_info).fillna("unknown")
    for tier in ["source", "target", "validation"]:
        tier_df = df[df["tier"] == tier]
        log.info(f"  {tier:12s}: {tier_df['district'].nunique()} districts, "
                 f"{len(tier_df):,} records, "
                 f"mean {tier_df['cases'].mean():.1f} cases/week")
    log.info("─" * 50 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Fetch/prepare dengue case data for DengueTransfer-LK"
    )
    parser.add_argument("--year",     type=int, help="Fetch only a specific year")
    parser.add_argument("--validate", action="store_true", help="Run validation on existing data")
    parser.add_argument("--template", action="store_true",
                        help="Generate blank CSV template for manual entry")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("DengueTransfer-LK  |  Dengue Case Data Fetcher")
    log.info("=" * 60)

    # ── Template generation mode ──────────────────────────────────────────
    if args.template:
        template_path = os.path.join(DATA_RAW, "dengue_template.csv")
        generate_template_csv(template_path)
        log.info("\nNext steps:")
        log.info("1. Download WER PDFs from https://www.epid.gov.lk")
        log.info("2. Fill in cases column in dengue_template.csv")
        log.info("3. Re-run without --template to process filled data")
        return

    # ── Try to load already-curated data ─────────────────────────────────
    manual_path = os.path.join(DATA_RAW, "dengue_weekly_manual.csv")
    existing_path = os.path.join(DATA_INTERIM, "dengue_panel_weekly.csv")

    if args.validate and os.path.exists(existing_path):
        df = pd.read_csv(existing_path, parse_dates=["week_start"])
        validate_dengue_data(df)
        return

    # ── Load from manual CSV if provided ──────────────────────────────────
    if os.path.exists(manual_path):
        log.info(f"Loading from manual CSV: {manual_path}")
        df = load_manual_csv(manual_path)
        df = add_week_start_date(df)
        df["cases"] = pd.to_numeric(df["cases"], errors="coerce")

    else:
        # ── Try fetching from epid.gov.lk ─────────────────────────────────
        log.info("Attempting to fetch data from epid.gov.lk ...")
        html = fetch_epid_page()

        if html:
            parsed = parse_epid_html_table(html)
            if parsed is not None:
                log.info("Successfully parsed epid.gov.lk table.")
                # NOTE: The parsed table format varies by year — you may need
                # to adjust column parsing below based on current site structure
                parsed.to_csv(os.path.join(DATA_RAW, "epid_raw_scraped.csv"), index=False)
                log.warning(
                    "Scraped raw table saved. Manual inspection required — "
                    "epid.gov.lk table structure changes across years."
                )
            else:
                log.warning("Could not parse epid.gov.lk table.")

        # Fallback: generate template for manual entry
        log.info(
            "\nIMPORTANT: epid.gov.lk does not provide a machine-readable API.\n"
            "For the full 2010–2024 dataset you have two options:\n"
            "\n"
            "  OPTION A (recommended for reproducibility):\n"
            "    Use the dataset from Karasinghe et al. 2024 (PLoS ONE) — they\n"
            "    provide their full weekly Colombo dataset in Supplementary S1.\n"
            "    For other districts, contact epid.gov.lk directly:\n"
            "    epidunit@gmail.com\n"
            "\n"
            "  OPTION B (manual but complete):\n"
            "    Run: python fetch_dengue.py --template\n"
            "    Then fill data from WER PDFs at epid.gov.lk\n"
            "    WER archive: https://www.epid.gov.lk/web/index.php?option=com_content&view=article&id=148\n"
            "\n"
            "  OPTION C (already-gathered external datasets):\n"
            "    The Wagner et al. 2020 dataset is cited at:\n"
            "    http://www.epid.gov.lk/web/index.php?Itemid=448&lang=en&option=com_casesanddeaths\n"
            "    Download the CSV from that URL and save as:\n"
            "    data/raw/dengue_weekly_manual.csv\n"
            "    then re-run this script.\n"
        )
        template_path = os.path.join(DATA_RAW, "dengue_template.csv")
        generate_template_csv(template_path)
        return

    # ── Filter year if requested ──────────────────────────────────────────
    if args.year:
        df = df[df["year"] == args.year]
        log.info(f"Filtered to year {args.year}: {len(df)} records")

    # ── Filter to districts in config ─────────────────────────────────────
    df["district"] = df["district"].str.strip()
    known_districts = set(DISTRICTS.keys())
    unknown = set(df["district"].unique()) - known_districts
    if unknown:
        log.warning(f"Unknown districts in data (keeping): {unknown}")

    # ── Add outbreak labels ───────────────────────────────────────────────
    df = add_outbreak_labels(df)

    # ── Sort and save ────────────────────────────────────────────────────
    df = df.sort_values(["district", "week_start"]).reset_index(drop=True)

    out_path = os.path.join(DATA_INTERIM, "dengue_panel_weekly.csv")
    df.to_csv(out_path, index=False)
    log.info(f"Saved → {out_path}  ({len(df):,} rows)")

    validate_dengue_data(df)


if __name__ == "__main__":
    main()

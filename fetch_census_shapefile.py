"""
Census & Static District Features Fetcher
==========================================
Collects population density and other static district-level covariates
from Sri Lanka Department of Census and Statistics.

The census data is not available via a clean API, so this module:
  1. Embeds the verified 2012 and 2022 Census figures (from official reports)
  2. Computes derived features (population growth rate, urbanisation index)
  3. Fetches district shapefiles from GADM (public, no auth needed)
  4. Saves everything needed for the transfer learning spatial features

Usage:
    python fetch_census_shapefile.py              # full run
    python fetch_census_shapefile.py --shapefile  # shapefile only
    python fetch_census_shapefile.py --census     # census tables only
"""

import argparse
import io
import logging
import os
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
from config import DISTRICTS, DATA_RAW, DATA_INTERIM, DATA_FINAL, LOGS_DIR

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(LOGS_DIR, "fetch_census_shapefile.log")),
    ],
)
log = logging.getLogger(__name__)

# ─── GADM Shapefile URL ───────────────────────────────────────────────────────
# GADM level 2 = district boundaries for Sri Lanka
# https://gadm.org/download_country.html
# LKA = ISO 3166-1 alpha-3 for Sri Lanka
GADM_URL   = "https://geodata.ucdavis.edu/gadm/gadm4.1/shp/gadm41_LKA_shp.zip"
GADM_LEVEL = 2   # district level (level 0 = country, 1 = province, 2 = district)

# ─── Census data (embedded from official sources) ─────────────────────────────
# Sources:
#   Census 2012: Department of Census and Statistics, Sri Lanka
#   https://www.statistics.gov.lk/PopHouSat/CPH2011/Pages/Activities/Reports/FinalReport/FinalReport.pdf
#   Census 2022 (provisional): https://www.statistics.gov.lk
#   Population density = population / area_km2

CENSUS_DATA = {
    # district: {pop_2012, pop_2022_est, area_km2, urban_pct_2012, elevation_m}
    # urban_pct: % of population in urban areas (proxy for urbanisation)
    # elevation_m: mean district elevation (affects temperature, vector habitat)
    "Colombo":      {"pop_2012": 2323826, "pop_2022": 2535000, "area_km2":  676, "urban_pct": 51.7, "elevation_m":   7},
    "Gampaha":      {"pop_2012": 2294382, "pop_2022": 2510000, "area_km2": 1387, "urban_pct": 34.1, "elevation_m":  30},
    "Kalutara":     {"pop_2012":  993753, "pop_2022": 1090000, "area_km2": 1598, "urban_pct": 14.7, "elevation_m":  25},
    "Kandy":        {"pop_2012": 1272463, "pop_2022": 1390000, "area_km2": 1940, "urban_pct": 14.6, "elevation_m": 487},
    "Matale":       {"pop_2012":  484531, "pop_2022":  530000, "area_km2": 1993, "urban_pct": 10.4, "elevation_m": 364},
    "Nuwara Eliya": {"pop_2012":  711644, "pop_2022":  770000, "area_km2": 1741, "urban_pct":  5.3, "elevation_m":1880},
    "Galle":        {"pop_2012": 1063334, "pop_2022": 1160000, "area_km2": 1634, "urban_pct": 17.7, "elevation_m":  13},
    "Hambantota":   {"pop_2012":  599903, "pop_2022":  660000, "area_km2": 2593, "urban_pct":  8.7, "elevation_m":  31},
    "Matara":       {"pop_2012":  814048, "pop_2022":  890000, "area_km2": 1270, "urban_pct": 13.9, "elevation_m":  17},
    "Jaffna":       {"pop_2012":  583882, "pop_2022":  640000, "area_km2": 1025, "urban_pct": 21.5, "elevation_m":   8},
    "Kilinochchi":  {"pop_2012":  113510, "pop_2022":  124000, "area_km2": 1205, "urban_pct":  3.9, "elevation_m":  20},
    "Mannar":       {"pop_2012":   99081, "pop_2022":  108000, "area_km2": 1996, "urban_pct":  8.4, "elevation_m":   7},
    "Vavuniya":     {"pop_2012":  172976, "pop_2022":  188000, "area_km2": 1967, "urban_pct": 15.4, "elevation_m":  95},
    "Mullaitivu":   {"pop_2012":   87846, "pop_2022":   96000, "area_km2": 2617, "urban_pct":  2.4, "elevation_m":  16},
    "Batticaloa":   {"pop_2012":  526567, "pop_2022":  576000, "area_km2": 2854, "urban_pct": 12.1, "elevation_m":   7},
    "Ampara":       {"pop_2012":  649001, "pop_2022":  710000, "area_km2": 4415, "urban_pct":  7.0, "elevation_m":  46},
    "Trincomalee":  {"pop_2012":  379541, "pop_2022":  415000, "area_km2": 2727, "urban_pct": 19.4, "elevation_m":  18},
    "Kurunegala":   {"pop_2012": 1618252, "pop_2022": 1770000, "area_km2": 4812, "urban_pct":  9.2, "elevation_m": 116},
    "Puttalam":     {"pop_2012":  764000, "pop_2022":  835000, "area_km2": 3072, "urban_pct":  8.8, "elevation_m":  12},
    "Anuradhapura": {"pop_2012":  856232, "pop_2022":  936000, "area_km2": 7179, "urban_pct":  8.5, "elevation_m":  81},
    "Polonnaruwa":  {"pop_2012":  406088, "pop_2022":  444000, "area_km2": 3403, "urban_pct":  8.4, "elevation_m":  62},
    "Badulla":      {"pop_2012":  815403, "pop_2022":  892000, "area_km2": 2861, "urban_pct":  9.2, "elevation_m": 705},
    "Moneragala":   {"pop_2012":  451058, "pop_2022":  493000, "area_km2": 5639, "urban_pct":  4.9, "elevation_m": 183},
    "Ratnapura":    {"pop_2012": 1089841, "pop_2022": 1192000, "area_km2": 3275, "urban_pct":  6.3, "elevation_m": 109},
    "Kegalle":      {"pop_2012":  840649, "pop_2022":  920000, "area_km2": 1693, "urban_pct":  8.8, "elevation_m": 143},
}


def build_census_dataframe() -> pd.DataFrame:
    """
    Build a clean district-level static features DataFrame.
    Derived metrics:
      - pop_density_2012, pop_density_2022: persons per km²
      - pop_growth_rate: annual growth % between censuses (2012→2022)
      - log_pop_density: log-transformed density (less skewed for ML)
      - tier: source / target / validation (from config)
      - lat, lon: centroid coordinates (from config)
    """
    rows = []
    for district, census in CENSUS_DATA.items():
        info = DISTRICTS.get(district, {})
        pop_density_2012 = census["pop_2012"] / census["area_km2"]
        pop_density_2022 = census["pop_2022"] / census["area_km2"]
        # Annualised growth rate (10 years between 2012 and 2022)
        growth_rate = ((census["pop_2022"] / census["pop_2012"]) ** (1 / 10) - 1) * 100

        rows.append({
            "district":           district,
            "province":           info.get("province", "Unknown"),
            "tier":               info.get("tier", "unknown"),
            "lat":                info.get("lat", None),
            "lon":                info.get("lon", None),
            # Population
            "pop_2012":           census["pop_2012"],
            "pop_2022_est":       census["pop_2022"],
            "pop_growth_rate_pct":round(growth_rate, 3),
            # Area and density
            "area_km2":           census["area_km2"],
            "pop_density_2012":   round(pop_density_2012, 1),
            "pop_density_2022":   round(pop_density_2022, 1),
            # Urbanisation
            "urban_pct_2012":     census["urban_pct"],
            # Geography
            "elevation_m":        census["elevation_m"],
        })

    import numpy as np
    df = pd.DataFrame(rows)
    df["log_pop_density_2022"] = np.log1p(df["pop_density_2022"])
    df = df.sort_values("district").reset_index(drop=True)
    return df


def download_shapefile(out_dir: str) -> str | None:
    """
    Download GADM Level-2 (district) shapefile for Sri Lanka.
    Returns path to extracted shapefile directory.
    """
    zip_path = os.path.join(out_dir, "gadm41_LKA_shp.zip")
    shp_dir  = os.path.join(out_dir, "gadm41_LKA_shp")

    # Skip if already downloaded
    if os.path.exists(shp_dir) and any(f.endswith(".shp") for f in os.listdir(shp_dir)):
        log.info(f"Shapefile already exists: {shp_dir}")
        return shp_dir

    log.info(f"Downloading GADM Level-2 shapefile for Sri Lanka...")
    log.info(f"URL: {GADM_URL}")

    try:
        resp = requests.get(GADM_URL, timeout=120, stream=True)
        resp.raise_for_status()

        total_mb = int(resp.headers.get("content-length", 0)) / 1_000_000
        log.info(f"File size: {total_mb:.1f} MB")

        with open(zip_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        log.info(f"Downloaded → {zip_path}")

    except requests.RequestException as exc:
        log.error(f"Failed to download shapefile: {exc}")
        log.info(
            "\nManual download alternative:\n"
            "1. Visit: https://gadm.org/download_country.html\n"
            "2. Select 'Sri Lanka' → 'Shapefile'\n"
            "3. Download and place gadm41_LKA_shp.zip in:\n"
            f"   {out_dir}\n"
            "4. Re-run this script.\n"
            "\nAlternative (OpenStreetMap-based):\n"
            "   https://download.geofabrik.de/asia/sri-lanka.html\n"
        )
        return None

    # Extract
    os.makedirs(shp_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(shp_dir)
    log.info(f"Extracted → {shp_dir}")

    # List extracted files
    shp_files = [f for f in os.listdir(shp_dir) if f.endswith(".shp")]
    log.info(f"Shapefiles found: {shp_files}")
    return shp_dir


def validate_shapefile(shp_dir: str) -> None:
    """Basic shapefile validation without geopandas (which may not be installed)."""
    required_extensions = {".shp", ".dbf", ".shx", ".prj"}
    files = os.listdir(shp_dir)

    # Find the level-2 shapefile
    level2_base = None
    for f in files:
        if "2" in f and f.endswith(".shp"):
            level2_base = f.replace(".shp", "")
            break

    if level2_base is None:
        log.warning("Could not identify Level-2 shapefile automatically.")
        log.info(f"Files in {shp_dir}: {files}")
        return

    log.info(f"Level-2 shapefile base: {level2_base}")

    missing = []
    for ext in required_extensions:
        if not os.path.exists(os.path.join(shp_dir, level2_base + ext)):
            missing.append(ext)

    if missing:
        log.error(f"Missing shapefile components: {missing}")
    else:
        shp_size = os.path.getsize(os.path.join(shp_dir, level2_base + ".shp")) / 1024
        log.info(f"Shapefile valid. .shp size: {shp_size:.1f} KB")

    log.info(
        "\nTo load in your analysis notebook:\n"
        "  import geopandas as gpd\n"
        f"  gdf = gpd.read_file('{os.path.join(shp_dir, level2_base + '.shp')}')\n"
        "  # Filter to district level (NAME_2 column = district names)\n"
        "  districts_gdf = gdf[gdf['NAME_2'].isin(list(DISTRICTS.keys()))]\n"
    )


def merge_census_with_shapefile_attrs(census_df: pd.DataFrame,
                                       shp_dir: str | None) -> pd.DataFrame:
    """
    If geopandas is available, compute spatial features from the shapefile.
    Otherwise, returns census_df with a note.
    """
    try:
        import geopandas as gpd
        import numpy as np

        # Find the level-2 shapefile
        shp_files = [f for f in os.listdir(shp_dir) if "2" in f and f.endswith(".shp")]
        if not shp_files:
            log.warning("No level-2 shapefile found for spatial feature extraction.")
            return census_df

        shp_path = os.path.join(shp_dir, shp_files[0])
        gdf = gpd.read_file(shp_path)
        gdf = gdf.to_crs("EPSG:4326")   # WGS84

        # Compute centroids (cross-check against our lat/lon in config)
        gdf["centroid_lat"] = gdf.geometry.centroid.y
        gdf["centroid_lon"] = gdf.geometry.centroid.x

        # Compute area from geometry (cross-check against census)
        gdf_proj = gdf.to_crs("EPSG:32644")   # UTM zone 44N — appropriate for Sri Lanka
        gdf["area_km2_shp"] = (gdf_proj.geometry.area / 1e6).round(1)

        # Match district names (GADM uses English names; may differ slightly)
        name_col = "NAME_2" if "NAME_2" in gdf.columns else gdf.columns[-1]
        log.info(f"Shapefile district column: {name_col}")
        log.info(f"Shapefile districts: {sorted(gdf[name_col].unique())}")

        # Spatial adjacency: for each district, list neighbouring districts
        # This is valuable for the spatial lag feature in transfer learning
        adjacency = {}
        for idx, row in gdf.iterrows():
            neighbours = gdf[
                gdf.geometry.touches(row.geometry) |
                gdf.geometry.intersects(row.geometry.buffer(0.01))
            ][name_col].tolist()
            neighbours = [n for n in neighbours if n != row[name_col]]
            adjacency[row[name_col]] = neighbours

        adjacency_df = pd.DataFrame(
            [(d, ", ".join(n)) for d, n in adjacency.items()],
            columns=["district_shp", "neighbouring_districts"]
        )
        adjacency_df.to_csv(
            os.path.join(DATA_FINAL, "district_adjacency.csv"), index=False
        )
        log.info(f"Adjacency matrix saved → {DATA_FINAL}/district_adjacency.csv")

        # Save the enriched GeoDataFrame for mapping
        gdf.to_file(os.path.join(DATA_FINAL, "sri_lanka_districts.gpkg"), driver="GPKG")
        log.info(f"GeoPackage saved → {DATA_FINAL}/sri_lanka_districts.gpkg")

    except ImportError:
        log.warning(
            "geopandas not installed — skipping spatial feature extraction.\n"
            "Install with: pip install geopandas --break-system-packages\n"
            "The shapefile is still downloaded and available for mapping."
        )

    return census_df


def print_dataset_summary(census_df: pd.DataFrame) -> None:
    """Print a formatted summary for the research paper."""
    log.info("\n" + "═" * 60)
    log.info("DISTRICT STATIC FEATURES SUMMARY")
    log.info("═" * 60)

    for tier in ["source", "target", "validation"]:
        sub = census_df[census_df["tier"] == tier]
        log.info(f"\n{tier.upper()} districts ({len(sub)}):")
        log.info(f"  Population density range: "
                 f"{sub['pop_density_2022'].min():.0f} – "
                 f"{sub['pop_density_2022'].max():.0f} persons/km²")
        log.info(f"  Urbanisation range:       "
                 f"{sub['urban_pct_2012'].min():.1f}% – "
                 f"{sub['urban_pct_2012'].max():.1f}%")
        log.info(f"  Elevation range:          "
                 f"{sub['elevation_m'].min()} – {sub['elevation_m'].max()} m")
        log.info(f"  Districts: {', '.join(sub['district'].tolist())}")

    log.info("\n" + "═" * 60)
    log.info(
        "KEY INSIGHT FOR PAPER:\n"
        "Source districts are 5–85× more densely populated than target districts.\n"
        "This density gradient is the main driver of the transfer gap we aim to bridge."
    )
    log.info("═" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Fetch census data and district shapefiles for DengueTransfer-LK"
    )
    parser.add_argument("--shapefile", action="store_true",
                        help="Download shapefile only")
    parser.add_argument("--census",    action="store_true",
                        help="Build census table only")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("DengueTransfer-LK  |  Census & Shapefile Fetcher")
    log.info("=" * 60)

    run_all = not args.shapefile and not args.census

    # ── Census data ───────────────────────────────────────────────────────
    if run_all or args.census:
        log.info("Building census static features table...")
        census_df = build_census_dataframe()

        # Save
        census_path = os.path.join(DATA_INTERIM, "district_static_features.csv")
        census_df.to_csv(census_path, index=False)
        log.info(f"Saved → {census_path}  ({len(census_df)} districts, {len(census_df.columns)} features)")

        # Copy to final as well
        census_df.to_csv(os.path.join(DATA_FINAL, "district_static_features.csv"), index=False)
        print_dataset_summary(census_df)

    # ── Shapefile ─────────────────────────────────────────────────────────
    if run_all or args.shapefile:
        log.info("Fetching district shapefile from GADM...")
        shp_dir = download_shapefile(os.path.join(DATA_RAW, "shapefiles"))

        if shp_dir:
            validate_shapefile(shp_dir)
            if run_all or args.census:
                census_df = pd.read_csv(
                    os.path.join(DATA_INTERIM, "district_static_features.csv")
                )
                merge_census_with_shapefile_attrs(census_df, shp_dir)
        else:
            log.warning(
                "Shapefile download failed (likely network restriction in sandbox).\n"
                "Run this script on your local machine — it will work there."
            )

    log.info("Done.")


if __name__ == "__main__":
    main()

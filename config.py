"""
DengueTransfer-LK Pipeline Configuration
=========================================
Dengue outbreak forecasting with transfer learning across Sri Lankan districts.
Research project for LB 3124 Data Visualisation and Storytelling.
"""

# ─── Date range ───────────────────────────────────────────────────────────────
START_YEAR = 2006
END_YEAR   = 2025   # inclusive; script fetches up to last complete week

# ─── Sri Lanka districts ──────────────────────────────────────────────────────
# Centroid lat/lon used for NASA POWER API queries (district level)
# Source: Department of Census and Statistics, Sri Lanka
DISTRICTS = {
    # --- DATA-RICH (source) districts ---
    "Colombo":       {"lat":  6.9271, "lon":  79.8612, "province": "Western",       "tier": "source"},
    "Gampaha":       {"lat":  7.0916, "lon":  80.0089, "province": "Western",       "tier": "source"},
    "Kalutara":      {"lat":  6.5854, "lon":  79.9607, "province": "Western",       "tier": "source"},
    "Kandy":         {"lat":  7.2906, "lon":  80.6337, "province": "Central",       "tier": "source"},
    "Galle":         {"lat":  6.0535, "lon":  80.2210, "province": "Southern",      "tier": "source"},
    "Kurunegala":    {"lat":  7.4867, "lon":  80.3647, "province": "North Western", "tier": "source"},
    "Ratnapura":     {"lat":  6.6828, "lon":  80.4125, "province": "Sabaragamuwa",  "tier": "source"},
    "Kegalle":       {"lat":  7.2513, "lon":  80.3464, "province": "Sabaragamuwa",  "tier": "source"},
    # --- DATA-SCARCE (target) districts ---
    "Mullaitivu":    {"lat":  9.2672, "lon":  80.8142, "province": "Northern",      "tier": "target"},
    "Mannar":        {"lat":  8.9764, "lon":  79.9024, "province": "Northern",      "tier": "target"},
    "Kilinochchi":   {"lat":  9.3803, "lon":  80.3770, "province": "Northern",      "tier": "target"},
    "Vavuniya":      {"lat":  8.7514, "lon":  80.4964, "province": "Northern",      "tier": "target"},
    "Moneragala":    {"lat":  6.8728, "lon":  81.3464, "province": "Uva",           "tier": "target"},
    "Badulla":       {"lat":  6.9934, "lon":  81.0550, "province": "Uva",           "tier": "target"},
    # --- MIXED (held-out validation) ---
    "Ampara":        {"lat":  7.2992, "lon":  81.6747, "province": "Eastern",       "tier": "validation"},
    "Trincomalee":   {"lat":  8.5874, "lon":  81.2152, "province": "Eastern",       "tier": "validation"},
    "Batticaloa":    {"lat":  7.7170, "lon":  81.6924, "province": "Eastern",       "tier": "validation"},
    "Anuradhapura":  {"lat":  8.3114, "lon":  80.4037, "province": "North Central", "tier": "validation"},
    "Polonnaruwa":   {"lat":  7.9403, "lon":  81.0188, "province": "North Central", "tier": "validation"},
    "Puttalam":      {"lat":  8.0362, "lon":  79.8283, "province": "North Western", "tier": "validation"},
    "Nuwara Eliya":  {"lat":  6.9497, "lon":  80.7891, "province": "Central",       "tier": "validation"},
    "Matale":        {"lat":  7.4675, "lon":  80.6234, "province": "Central",       "tier": "validation"},
    "Hambantota":    {"lat":  6.1241, "lon":  81.1185, "province": "Southern",      "tier": "validation"},
    "Matara":        {"lat":  5.9549, "lon":  80.5550, "province": "Southern",      "tier": "validation"},
    "Jaffna":        {"lat":  9.6615, "lon":  80.0255, "province": "Northern",      "tier": "validation"},
}

# ─── NASA POWER API parameters ────────────────────────────────────────────────
# https://power.larc.nasa.gov/api/temporal/daily/point
NASA_PARAMETERS = [
    "PRECTOTCORR",   # precipitation (mm/day)
    "T2M_MAX",       # max temperature 2m (°C)
    "T2M_MIN",       # min temperature 2m (°C)
    "T2M",           # mean temperature 2m (°C)
    "RH2M",          # relative humidity 2m (%)
    "WS2M",          # wind speed 2m (m/s)
    "ALLSKY_SFC_SW_DWN",  # solar irradiance (UV proxy)
]
NASA_COMMUNITY   = "AG"    # Agroclimatology — matches Nandani & Bandara 2025
NASA_FORMAT      = "JSON"

# ─── Lag configuration ────────────────────────────────────────────────────────
# Aedes aegypti life cycle: ~10d egg→adult + dengue incubation ~7d + reporting ~7d
# Cross-correlation peaks in literature: 4–12 weeks for rainfall
LAG_WEEKS = [1, 2, 3, 4, 6, 8, 10, 12]   # lags to engineer as features

# ─── Outbreak threshold ───────────────────────────────────────────────────────
# Binary label for outbreak detection evaluation
# Defined as: cases > 75th percentile of district's own history (district-specific)
OUTBREAK_PERCENTILE = 75

# ─── Paths ────────────────────────────────────────────────────────────────────
import os
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_RAW      = os.path.join(BASE_DIR, "data", "raw")
DATA_INTERIM  = os.path.join(BASE_DIR, "data", "interim")
DATA_FINAL    = os.path.join(BASE_DIR, "data", "final")
LOGS_DIR      = os.path.join(BASE_DIR, "logs")

for d in [DATA_RAW, DATA_INTERIM, DATA_FINAL, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

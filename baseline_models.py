"""
DengueTransfer-LK — Baseline Models
=====================================
Implements three baseline tiers for the research paper:

  Tier A1 — Per-district SARIMAX       (traditional epidemiological benchmark)
  Tier A2 — Per-district XGBoost        (ML benchmark with climate features)
  Tier B  — Naive Transfer              (train Colombo, test Mullaitivu — shows the gap)

Evaluation metrics:
  - RMSE at 1, 4, 8, 12 week lead times
  - Outbreak Detection F1 (precision, recall, F1)
  - MAE, MAPE

All results saved to:  outputs/baseline/
All figures saved to:  outputs/figures/baseline_*.png
Summary table saved:   outputs/baseline/baseline_results_summary.csv

Usage:
    python baseline_models.py
    python baseline_models.py --tiers A1 A2 B   # run specific tiers
    python baseline_models.py --fast             # quick mode (fewer districts)
"""

import os
import sys
import warnings
import argparse
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mtick
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s")
log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_FINAL = os.path.join(BASE_DIR, "data", "final")
OUT_DIR    = os.path.join(BASE_DIR, "outputs", "baseline")
FIG_DIR    = os.path.join(BASE_DIR, "outputs", "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# ── Colours ───────────────────────────────────────────────────────────────────
TIER_COLORS = {"source": "#E63946", "target": "#2A9D8F", "validation": "#F4A261"}
MODEL_COLORS = {
    "SARIMAX":        "#1D3557",
    "XGBoost":        "#E63946",
    "NaiveTransfer":  "#F4A261",
    "Persistence":    "#888888",
}

# ── Config ─────────────────────────────────────────────────────────────────────
LEAD_TIMES   = [1, 4, 8, 12]   # forecast horizons (weeks)
TRAIN_CUTOFF = 2022             # train on 2009-2022, test on 2023-2025
OUTBREAK_PCT = 75               # outbreak threshold percentile

# XGBoost feature columns
FEATURE_COLS = [
    "cases_lag1w", "cases_lag2w", "cases_lag3w", "cases_lag4w",
    "cases_lag6w", "cases_lag8w", "cases_lag12w",
    "cases_roll_mean_4w", "cases_roll_mean_8w", "cases_roll_std_4w",
    "rainfall_mm", "rainfall_mm_lag2w", "rainfall_mm_lag4w",
    "rainfall_mm_lag6w", "rainfall_mm_lag8w",
    "temp_mean_c", "humidity_pct", "wind_speed_ms",
    "week_sin", "week_cos", "month_sin", "month_cos",
    "sw_monsoon", "ne_monsoon", "inter_monsoon",
    "pop_density",
]


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════
def load_data():
    """Load the final panel CSV and attach per-district outbreak thresholds computed on training data."""
    log.info("Loading dataset...")
    df = pd.read_csv(
        os.path.join(DATA_FINAL, "dengue_climate_panel.csv"),
        parse_dates=["week_start"]
    )
    df["year"] = df["week_start"].dt.year
    df = df.sort_values(["district", "week_start"]).reset_index(drop=True)

    # Compute per-district outbreak threshold on training data
    thresholds = {}
    for dist in df["district"].unique():
        train_cases = df[
            (df["district"] == dist) & (df["year"] <= TRAIN_CUTOFF)
        ]["cases"]
        thresholds[dist] = np.percentile(train_cases, OUTBREAK_PCT)
    df["outbreak_threshold"] = df["district"].map(thresholds)
    df["is_outbreak_true"]   = (df["cases"] > df["outbreak_threshold"]).astype(int)

    log.info(f"Loaded: {df.shape} | Districts: {df['district'].nunique()} | "
             f"Train years: 2009-{TRAIN_CUTOFF} | Test years: {TRAIN_CUTOFF+1}-2025")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════════
def compute_metrics(y_true, y_pred, threshold, model_name, district, tier, lead):
    """Compute RMSE, MAE, MAPE and outbreak detection F1."""
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    y_pred = np.maximum(y_pred, 0)  # cases cannot be negative

    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    mae  = np.mean(np.abs(y_pred - y_true))

    # MAPE — avoid div/0 on zero-case weeks
    nonzero = y_true > 0
    mape = np.mean(np.abs((y_pred[nonzero] - y_true[nonzero]) / y_true[nonzero])) * 100 \
           if nonzero.sum() > 0 else np.nan

    # Outbreak detection
    pred_outbreak = (y_pred > threshold).astype(int)
    true_outbreak = (y_true > threshold).astype(int)

    if true_outbreak.sum() > 0:
        f1   = f1_score(true_outbreak, pred_outbreak, zero_division=0)
        prec = precision_score(true_outbreak, pred_outbreak, zero_division=0)
        rec  = recall_score(true_outbreak, pred_outbreak, zero_division=0)
    else:
        f1 = prec = rec = np.nan

    return {
        "model":    model_name,
        "district": district,
        "tier":     tier,
        "lead_w":   lead,
        "n_test":   len(y_true),
        "rmse":     round(rmse, 2),
        "mae":      round(mae,  2),
        "mape":     round(mape, 2) if not np.isnan(mape) else np.nan,
        "f1":       round(f1,   3) if not np.isnan(f1)   else np.nan,
        "precision":round(prec, 3) if not np.isnan(prec) else np.nan,
        "recall":   round(rec,  3) if not np.isnan(rec)  else np.nan,
        "threshold":round(threshold, 1),
    }


# ══════════════════════════════════════════════════════════════════════════════
# PERSISTENCE BASELINE (always predict last week's value)
# ══════════════════════════════════════════════════════════════════════════════
def run_persistence(df):
    """Naive baseline: forecast = last known value. Sets the floor."""
    log.info("Running Persistence baseline...")
    records = []

    for dist in df["district"].unique():
        ddf   = df[df["district"] == dist].sort_values("week_start")
        tier  = ddf["tier"].iloc[0]
        thresh = ddf["outbreak_threshold"].iloc[0]
        test  = ddf[ddf["year"] > TRAIN_CUTOFF].copy()
        if len(test) < 10:
            continue

        for lead in LEAD_TIMES:
            # Persistence: shift by lead weeks
            y_true = test["cases"].values[lead:]
            y_pred = test["cases"].values[:-lead] if lead > 0 else test["cases"].values
            if len(y_true) < 5:
                continue
            records.append(compute_metrics(
                y_true, y_pred, thresh, "Persistence", dist, tier, lead))

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
# TIER A1 — SARIMAX
# ══════════════════════════════════════════════════════════════════════════════
def run_sarimax(df, districts=None):
    """
    Per-district SARIMAX(2,1,2)(1,1,1,52).
    Seasonal period = 52 weeks (annual).
    Exogenous = rainfall_mm (most important climate feature).
    Multi-step forecasting via iterative one-step-ahead.
    """
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except ImportError:
        log.error("statsmodels not installed. Run: pip install statsmodels")
        return pd.DataFrame()

    if districts is None:
        districts = df["district"].unique()

    log.info(f"Running SARIMAX on {len(districts)} districts...")
    records = []

    for i, dist in enumerate(districts):
        ddf  = df[df["district"] == dist].sort_values("week_start")
        tier = ddf["tier"].iloc[0]
        thresh = ddf["outbreak_threshold"].iloc[0]

        train = ddf[ddf["year"] <= TRAIN_CUTOFF].copy()
        test  = ddf[ddf["year"] >  TRAIN_CUTOFF].copy()

        if len(train) < 100 or len(test) < 10:
            log.warning(f"  {dist}: insufficient data (train={len(train)}, test={len(test)})")
            continue

        log.info(f"  [{i+1}/{len(districts)}] SARIMAX fitting {dist} "
                 f"(train={len(train)}, test={len(test)})...")

        try:
            # Fit SARIMAX
            exog_train = train[["rainfall_mm"]].fillna(0).values
            exog_test  = test[["rainfall_mm"]].fillna(0).values

            model = SARIMAX(
                train["cases"].values,
                exog=exog_train,
                order=(2, 1, 2),
                seasonal_order=(1, 1, 1, 52),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            result = model.fit(disp=False, maxiter=100)

            # Multi-step forecasting — rolling one-step-ahead
            history_endog = list(train["cases"].values)
            history_exog  = list(exog_train)

            forecasts = {lead: [] for lead in LEAD_TIMES}
            test_vals = test["cases"].values

            for step in range(len(test)):
                for lead in LEAD_TIMES:
                    # Only record when we have enough test data ahead
                    if step + lead <= len(test):
                        # Refit on expanding window for each lead
                        # (simplified: use fitted model to forecast `lead` steps ahead)
                        try:
                            fc = result.forecast(
                                steps=lead,
                                exog=exog_test[step:step+lead]
                            )
                            forecasts[lead].append(
                                (test_vals[step + lead - 1], max(fc.values[-1], 0))
                            )
                        except Exception:
                            pass

            for lead in LEAD_TIMES:
                if len(forecasts[lead]) < 5:
                    continue
                y_true = [x[0] for x in forecasts[lead]]
                y_pred = [x[1] for x in forecasts[lead]]
                records.append(compute_metrics(
                    y_true, y_pred, thresh, "SARIMAX", dist, tier, lead))

        except Exception as e:
            log.warning(f"  {dist}: SARIMAX failed — {e}")
            continue

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
# TIER A2 — XGBoost (per-district)
# ══════════════════════════════════════════════════════════════════════════════
def run_xgboost_per_district(df, districts=None):
    """
    Per-district XGBoost with climate + autoregressive features.
    Multi-step: separate model per lead time using pre-computed lag features.
    """
    if districts is None:
        districts = df["district"].unique()

    log.info(f"Running XGBoost (per-district) on {len(districts)} districts...")
    records = []

    # Use only available feature columns
    feat_cols = [c for c in FEATURE_COLS if c in df.columns]

    for i, dist in enumerate(districts):
        ddf  = df[df["district"] == dist].sort_values("week_start").copy()
        tier = ddf["tier"].iloc[0]
        thresh = ddf["outbreak_threshold"].iloc[0]

        train = ddf[ddf["year"] <= TRAIN_CUTOFF].dropna(subset=feat_cols)
        test  = ddf[ddf["year"] >  TRAIN_CUTOFF].dropna(subset=feat_cols)

        if len(train) < 50 or len(test) < 10:
            continue

        log.info(f"  [{i+1}/{len(districts)}] XGBoost per-district: {dist}")

        X_train = train[feat_cols].values
        X_test  = test[feat_cols].values

        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        for lead in LEAD_TIMES:
            # Target: cases `lead` weeks ahead
            y_train = train["cases"].shift(-lead).dropna().values
            X_tr    = X_train[:len(y_train)]

            y_test  = test["cases"].shift(-lead).dropna().values
            X_te    = X_test[:len(y_test)]

            if len(y_train) < 30 or len(y_test) < 5:
                continue

            model = xgb.XGBRegressor(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                verbosity=0,
            )
            model.fit(X_tr, y_train,
                      eval_set=[(X_te, y_test)],
                      verbose=False)

            y_pred = np.maximum(model.predict(X_te), 0)
            records.append(compute_metrics(
                y_test, y_pred, thresh, "XGBoost", dist, tier, lead))

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
# TIER B — NAIVE TRANSFER
# ══════════════════════════════════════════════════════════════════════════════
def run_naive_transfer(df):
    """
    Train ONE XGBoost on ALL source districts combined.
    Apply directly to ALL target districts — no fine-tuning at all.
    This is the 'naive transfer' that shows how bad the domain gap is.
    Also test on validation districts for context.
    """
    log.info("Running Naive Transfer (source → target, no adaptation)...")
    records = []

    feat_cols = [c for c in FEATURE_COLS if c in df.columns]

    # Train on all source data
    source_df = df[df["tier"] == "source"].dropna(subset=feat_cols)
    train_src = source_df[source_df["year"] <= TRAIN_CUTOFF]

    X_src = train_src[feat_cols].values
    y_src = train_src["cases"].values

    scaler = StandardScaler()
    X_src  = scaler.fit_transform(X_src)

    # One model per lead time
    models = {}
    for lead in LEAD_TIMES:
        y_lead = train_src["cases"].shift(-lead).dropna().values
        X_lead = X_src[:len(y_lead)]
        if len(y_lead) < 50:
            continue
        m = xgb.XGBRegressor(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, verbosity=0,
        )
        m.fit(X_lead, y_lead, verbose=False)
        models[lead] = m

    log.info(f"  Naive transfer models trained on {len(train_src):,} source rows")

    # Apply to target + validation districts
    for tier in ["target", "validation"]:
        tier_df = df[df["tier"] == tier]
        for dist in tier_df["district"].unique():
            ddf   = tier_df[tier_df["district"] == dist].sort_values("week_start")
            thresh = ddf["outbreak_threshold"].iloc[0]
            test  = ddf[ddf["year"] > TRAIN_CUTOFF].dropna(subset=feat_cols)
            if len(test) < 5:
                continue

            X_test = scaler.transform(test[feat_cols].values)

            for lead in LEAD_TIMES:
                if lead not in models:
                    continue
                y_true = test["cases"].shift(-lead).dropna().values
                X_te   = X_test[:len(y_true)]
                if len(y_true) < 5:
                    continue
                y_pred = np.maximum(models[lead].predict(X_te), 0)
                records.append(compute_metrics(
                    y_true, y_pred, thresh, "NaiveTransfer", dist, tier, lead))

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE IMPORTANCE (XGBoost global)
# ══════════════════════════════════════════════════════════════════════════════
def get_feature_importance(df):
    """Train one XGBoost on all source data and extract feature importances."""
    feat_cols = [c for c in FEATURE_COLS if c in df.columns]
    source_df = df[df["tier"] == "source"].dropna(subset=feat_cols)
    train_src = source_df[source_df["year"] <= TRAIN_CUTOFF]

    X = StandardScaler().fit_transform(train_src[feat_cols].values)
    y = train_src["cases"].values

    model = xgb.XGBRegressor(n_estimators=300, max_depth=4,
                              random_state=42, verbosity=0)
    model.fit(X, y)

    imp = pd.Series(model.feature_importances_, index=feat_cols)
    return imp.sort_values(ascending=False)


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def summarise_results(all_results):
    """Aggregate metrics by model, tier, lead time."""
    if all_results.empty:
        return pd.DataFrame()

    summary = (
        all_results
        .groupby(["model", "tier", "lead_w"])
        .agg(
            n_districts=("district", "nunique"),
            mean_rmse=("rmse",  "mean"),
            std_rmse=("rmse",   "std"),
            mean_mae=("mae",    "mean"),
            mean_mape=("mape",  "mean"),
            mean_f1=("f1",      "mean"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall",       "mean"),
        )
        .round(3)
        .reset_index()
    )
    return summary


# ══════════════════════════════════════════════════════════════════════════════
# VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════
def plot_rmse_by_lead(summary, title_suffix=""):
    """RMSE vs lead time for each model, faceted by tier."""
    tiers = [t for t in ["source", "target", "validation"] if t in summary["tier"].values]
    models = summary["model"].unique()

    fig, axes = plt.subplots(1, len(tiers), figsize=(5*len(tiers), 5), sharey=False)
    if len(tiers) == 1:
        axes = [axes]

    for ax, tier in zip(axes, tiers):
        for model in models:
            sub = summary[(summary["tier"] == tier) & (summary["model"] == model)]
            if sub.empty:
                continue
            sub = sub.sort_values("lead_w")
            ax.plot(sub["lead_w"], sub["mean_rmse"],
                    marker="o", lw=2, ms=6,
                    color=MODEL_COLORS.get(model, "gray"),
                    label=model)
            # Shaded std band
            if "std_rmse" in sub.columns and sub["std_rmse"].notna().any():
                ax.fill_between(
                    sub["lead_w"],
                    sub["mean_rmse"] - sub["std_rmse"].fillna(0),
                    sub["mean_rmse"] + sub["std_rmse"].fillna(0),
                    alpha=0.1,
                    color=MODEL_COLORS.get(model, "gray"),
                )

        ax.set_title(f"{tier.capitalize()} Districts",
                     fontweight="bold", color=TIER_COLORS.get(tier, "black"))
        ax.set_xlabel("Forecast Lead Time (weeks)")
        ax.set_ylabel("Mean RMSE" if tier == tiers[0] else "")
        ax.set_xticks(LEAD_TIMES)
        ax.legend(fontsize=8)

    fig.suptitle(f"RMSE vs Forecast Lead Time by Model{title_suffix}",
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "baseline_rmse_by_lead.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  Saved: {path}")


def plot_f1_comparison(summary):
    """Outbreak detection F1 by model and tier (1-week lead only)."""
    sub = summary[summary["lead_w"] == 1].copy()
    if sub.empty:
        return

    models = sorted(sub["model"].unique())
    tiers  = [t for t in ["source", "target", "validation"] if t in sub["tier"].values]
    x = np.arange(len(tiers))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, model in enumerate(models):
        vals = []
        for tier in tiers:
            row = sub[(sub["model"] == model) & (sub["tier"] == tier)]
            vals.append(row["mean_f1"].values[0] if not row.empty else 0)
        bars = ax.bar(x + i*width, vals, width=width*0.9,
                      color=MODEL_COLORS.get(model, "gray"),
                      label=model, alpha=0.85, edgecolor="white")
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.01,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width*(len(models)-1)/2)
    ax.set_xticklabels([t.capitalize() for t in tiers])
    ax.set_ylabel("Outbreak Detection F1 Score")
    ax.set_title("Outbreak Detection F1 by Model and Tier (1-week lead)",
                 fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.axhline(0.5, color="gray", lw=0.8, ls="--", alpha=0.5, label="F1=0.5 baseline")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "baseline_f1_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  Saved: {path}")


def plot_district_rmse_heatmap(all_results, lead=1):
    """Heatmap: district × model, colour = RMSE (1-week lead)."""
    sub = all_results[all_results["lead_w"] == lead].copy()
    if sub.empty:
        return

    pivot = sub.pivot_table(index="district", columns="model", values="rmse")
    # Normalise per-district (0=best, 1=worst) for visual clarity
    pivot_norm = pivot.div(pivot.max(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns)*2), len(pivot)*0.4+2))
    import seaborn as sns
    sns.heatmap(pivot_norm, ax=ax, cmap="RdYlGn_r",
                annot=pivot.round(0), fmt=".0f",
                annot_kws={"size": 7},
                linewidths=0.3, linecolor="#EEEEEE",
                cbar_kws={"label": "Relative RMSE (0=best, 1=worst)"})
    ax.set_title(f"RMSE Heatmap by District and Model (lead={lead}w)\n"
                 f"Numbers = raw RMSE, colour = relative (per-district normalised)",
                 fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.tight_layout()
    path = os.path.join(FIG_DIR, f"baseline_rmse_heatmap_lead{lead}w.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  Saved: {path}")


def plot_predictions_sample(df, all_results):
    """
    Plot actual vs predicted cases for 4 sample districts
    (2 source, 2 target) at 1-week lead using best-available model.
    """
    feat_cols = [c for c in FEATURE_COLS if c in df.columns]
    scaler    = StandardScaler()

    # Refit XGBoost on source for plotting
    source_train = df[(df["tier"]=="source") & (df["year"]<=TRAIN_CUTOFF)].dropna(subset=feat_cols)
    X_src = scaler.fit_transform(source_train[feat_cols].values)
    y_src = source_train["cases"].shift(-1).dropna().values
    X_src_fit = X_src[:len(y_src)]

    global_model = xgb.XGBRegressor(n_estimators=300, max_depth=4,
                                     random_state=42, verbosity=0)
    global_model.fit(X_src_fit, y_src)

    sample_districts = [
        ("Colombo",    "source"),
        ("Gampaha",    "source"),
        ("Mullaitivu", "target"),
        ("Moneragala", "target"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), sharex=False)
    axes = axes.flatten()

    for ax, (dist, tier) in zip(axes, sample_districts):
        ddf  = df[df["district"] == dist].sort_values("week_start")
        test = ddf[ddf["year"] > TRAIN_CUTOFF].dropna(subset=feat_cols)
        if len(test) < 10:
            continue

        X_test = scaler.transform(test[feat_cols].values)

        # Per-district XGBoost
        train = ddf[ddf["year"] <= TRAIN_CUTOFF].dropna(subset=feat_cols)
        sc_d  = StandardScaler()
        X_tr  = sc_d.fit_transform(train[feat_cols].values)
        y_tr  = train["cases"].shift(-1).dropna().values
        m_d   = xgb.XGBRegressor(n_estimators=300, max_depth=4,
                                   random_state=42, verbosity=0)
        m_d.fit(X_tr[:len(y_tr)], y_tr)
        y_pred_local  = np.maximum(m_d.predict(sc_d.transform(test[feat_cols].values)), 0)

        # Naive transfer (global model)
        y_pred_global = np.maximum(global_model.predict(X_test), 0)

        dates  = test["week_start"].values
        y_true = test["cases"].values

        ax.plot(dates, y_true, lw=1.5, color="black", label="Actual", zorder=5)
        ax.plot(dates, y_pred_local,  lw=1.2, color=MODEL_COLORS["XGBoost"],
                label="XGBoost (per-district)", ls="-", alpha=0.8)
        ax.plot(dates, y_pred_global, lw=1.2, color=MODEL_COLORS["NaiveTransfer"],
                label="Naive Transfer", ls="--", alpha=0.8)

        # Outbreak threshold line
        thresh = ddf["outbreak_threshold"].iloc[0]
        ax.axhline(thresh, color="red", lw=0.8, ls=":", alpha=0.6,
                   label=f"Outbreak threshold ({thresh:.0f})")

        ax.set_title(f"{dist} ({tier.capitalize()})", fontweight="bold",
                     color=TIER_COLORS[tier])
        ax.set_ylabel("Weekly Cases")
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.legend(fontsize=7)

    fig.suptitle("Actual vs Predicted Cases (2023-2025, 1-week lead)\n"
                 "XGBoost per-district vs Naive Transfer",
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "baseline_predictions_sample.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  Saved: {path}")


def plot_feature_importance(imp):
    """Bar chart of top 20 feature importances."""
    top20 = imp.head(20)
    colors = []
    for feat in top20.index:
        if "cases_lag" in feat or "cases_roll" in feat:
            colors.append("#1D3557")
        elif "rainfall" in feat:
            colors.append("#4361EE")
        elif any(x in feat for x in ["temp", "humidity", "wind", "solar"]):
            colors.append("#7209B7")
        elif any(x in feat for x in ["sin", "cos", "monsoon", "week", "month"]):
            colors.append("#F4A261")
        else:
            colors.append("#888888")

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(top20)), top20.values,
                   color=colors, edgecolor="white", alpha=0.85)
    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels(top20.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Feature Importance (XGBoost gain)")
    ax.set_title("Top 20 Feature Importances (XGBoost trained on all source districts)",
                 fontweight="bold")

    # Legend
    legend_items = [
        mpatches.Patch(color="#1D3557", label="Autoregressive (case lags)"),
        mpatches.Patch(color="#4361EE", label="Rainfall lags"),
        mpatches.Patch(color="#7209B7", label="Other climate"),
        mpatches.Patch(color="#F4A261", label="Temporal / seasonal"),
        mpatches.Patch(color="#888888", label="Static (pop density)"),
    ]
    ax.legend(handles=legend_items, loc="lower right", fontsize=8)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "baseline_feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  Saved: {path}")


def plot_naive_transfer_gap(summary):
    """
    Highlight the naive transfer gap:
    XGBoost per-district vs NaiveTransfer on target districts.
    """
    sub = summary[summary["tier"] == "target"].copy()
    if sub.empty or "NaiveTransfer" not in sub["model"].values:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metric in zip(axes, ["mean_rmse", "mean_f1"]):
        label = "RMSE" if metric == "mean_rmse" else "Outbreak F1"
        for model in ["XGBoost", "NaiveTransfer", "Persistence"]:
            m_sub = sub[sub["model"] == model].sort_values("lead_w")
            if m_sub.empty:
                continue
            ax.plot(m_sub["lead_w"], m_sub[metric],
                    marker="o", lw=2, ms=7,
                    color=MODEL_COLORS.get(model, "gray"),
                    label=model)

        ax.set_title(f"Target Districts — {label}", fontweight="bold", color=TIER_COLORS["target"])
        ax.set_xlabel("Forecast Lead Time (weeks)")
        ax.set_ylabel(label)
        ax.set_xticks(LEAD_TIMES)
        ax.legend()

    fig.suptitle("Naive Transfer vs Per-District Model on TARGET Districts\n"
                 "Gap = what transfer learning needs to close",
                 fontweight="bold", y=1.03)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "baseline_naive_transfer_gap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# PAPER TABLE PRINTER
# ══════════════════════════════════════════════════════════════════════════════
def print_paper_table(summary):
    """Print the results table formatted for direct use in the IEEE paper."""
    print("\n" + "="*80)
    print("BASELINE RESULTS — TABLE FOR IEEE PAPER")
    print("="*80)
    print(f"{'Model':<16} {'Tier':<12} {'Lead':<6} {'RMSE':>8} {'MAE':>8} "
          f"{'MAPE%':>7} {'F1':>6} {'Prec':>6} {'Rec':>6}")
    print("-"*80)

    for _, row in summary.sort_values(["tier","model","lead_w"]).iterrows():
        f1   = f"{row['mean_f1']:.3f}"   if pd.notna(row.get("mean_f1"))   else "  N/A"
        prec = f"{row['mean_precision']:.3f}" if pd.notna(row.get("mean_precision")) else "  N/A"
        rec  = f"{row['mean_recall']:.3f}"    if pd.notna(row.get("mean_recall"))    else "  N/A"
        mape = f"{row['mean_mape']:.1f}"      if pd.notna(row.get("mean_mape"))      else "  N/A"
        print(f"{row['model']:<16} {row['tier']:<12} {int(row['lead_w']):<6}w "
              f"{row['mean_rmse']:>8.2f} {row['mean_mae']:>8.2f} "
              f"{mape:>7} {f1:>6} {prec:>6} {rec:>6}")

    print("="*80)

    # Key gap numbers
    xgb_tgt = summary[(summary["model"]=="XGBoost") &
                       (summary["tier"]=="target") &
                       (summary["lead_w"]==1)]
    nt_tgt  = summary[(summary["model"]=="NaiveTransfer") &
                       (summary["tier"]=="target") &
                       (summary["lead_w"]==1)]

    if not xgb_tgt.empty and not nt_tgt.empty:
        rmse_xgb = xgb_tgt["mean_rmse"].values[0]
        rmse_nt  = nt_tgt["mean_rmse"].values[0]
        print(f"\nNaive Transfer vs Per-District XGBoost on TARGET (1w lead):")
        print(f"  XGBoost per-district RMSE : {rmse_xgb:.2f}")
        print(f"  Naive Transfer RMSE       : {rmse_nt:.2f}")
        print(f"  Degradation               : {(rmse_nt/rmse_xgb - 1)*100:+.1f}%")
        print(f"  --> This gap is what the transfer learning model (Tier C) must close")
    print("="*80)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    """Parse arguments and run the selected baseline model tiers, saving results and figures."""
    parser = argparse.ArgumentParser(description="DengueTransfer-LK Baseline Models")
    parser.add_argument("--tiers", nargs="+", default=["A1", "A2", "B", "P"],
                        choices=["A1", "A2", "B", "P"],
                        help="Which tiers to run (A1=SARIMAX, A2=XGBoost, B=NaiveTransfer, P=Persistence)")
    parser.add_argument("--fast", action="store_true",
                        help="Fast mode: source + target only, skip validation")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("DengueTransfer-LK  |  Baseline Models")
    log.info(f"Tiers: {args.tiers} | Fast: {args.fast}")
    log.info("=" * 60)

    df = load_data()

    if args.fast:
        keep = df["tier"].isin(["source", "target"])
        df   = df[keep].copy()
        log.info(f"Fast mode: {df['district'].nunique()} districts")

    all_results = []

    # ── Persistence ───────────────────────────────────────────────────────────
    if "P" in args.tiers:
        log.info("\n[Persistence Baseline]")
        res = run_persistence(df)
        if not res.empty:
            all_results.append(res)
            res.to_csv(os.path.join(OUT_DIR, "results_persistence.csv"), index=False)
            log.info(f"  Persistence: {len(res)} result rows")

    # ── Tier A1: SARIMAX ──────────────────────────────────────────────────────
    if "A1" in args.tiers:
        log.info("\n[Tier A1 — SARIMAX]")
        # SARIMAX is slow — run on source + target only
        sarimax_districts = df[df["tier"].isin(["source","target"])]["district"].unique()
        res = run_sarimax(df, districts=sarimax_districts)
        if not res.empty:
            all_results.append(res)
            res.to_csv(os.path.join(OUT_DIR, "results_sarimax.csv"), index=False)
            log.info(f"  SARIMAX: {len(res)} result rows")

    # ── Tier A2: XGBoost per-district ─────────────────────────────────────────
    if "A2" in args.tiers:
        log.info("\n[Tier A2 — XGBoost per-district]")
        res = run_xgboost_per_district(df)
        if not res.empty:
            all_results.append(res)
            res.to_csv(os.path.join(OUT_DIR, "results_xgboost_perdistrict.csv"), index=False)
            log.info(f"  XGBoost per-district: {len(res)} result rows")

    # ── Tier B: Naive Transfer ────────────────────────────────────────────────
    if "B" in args.tiers:
        log.info("\n[Tier B — Naive Transfer]")
        res = run_naive_transfer(df)
        if not res.empty:
            all_results.append(res)
            res.to_csv(os.path.join(OUT_DIR, "results_naive_transfer.csv"), index=False)
            log.info(f"  Naive Transfer: {len(res)} result rows")

    if not all_results:
        log.error("No results generated. Check that tiers ran successfully.")
        return

    # ── Combine & summarise ───────────────────────────────────────────────────
    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(os.path.join(OUT_DIR, "baseline_all_results.csv"), index=False)

    summary = summarise_results(combined)
    summary.to_csv(os.path.join(OUT_DIR, "baseline_results_summary.csv"), index=False)

    log.info("\n[Generating figures...]")
    plot_rmse_by_lead(summary)
    plot_f1_comparison(summary)
    plot_district_rmse_heatmap(combined, lead=1)
    plot_naive_transfer_gap(summary)
    plot_predictions_sample(df, combined)

    log.info("[Feature importance...]")
    imp = get_feature_importance(df)
    imp.to_csv(os.path.join(OUT_DIR, "feature_importance.csv"))
    plot_feature_importance(imp)

    # ── Print paper table ─────────────────────────────────────────────────────
    print_paper_table(summary)

    log.info("\n" + "="*60)
    log.info("BASELINE COMPLETE")
    log.info(f"  Results: {OUT_DIR}")
    log.info(f"  Figures: {FIG_DIR}/baseline_*.png")
    log.info("="*60)

    # Quick summary to screen
    print("\nKey numbers for paper (1-week lead):")
    for model in summary["model"].unique():
        for tier in ["source", "target"]:
            row = summary[(summary["model"]==model) &
                          (summary["tier"]==tier) &
                          (summary["lead_w"]==1)]
            if not row.empty:
                r = row.iloc[0]
                print(f"  {model:16s} | {tier:10s} | RMSE={r['mean_rmse']:.2f} | F1={r['mean_f1']:.3f}")


if __name__ == "__main__":
    main()

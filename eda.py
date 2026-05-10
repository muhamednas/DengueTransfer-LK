# DengueTransfer-LK: Exploratory Data Analysis
# ================================================
# Run this notebook cell by cell in Jupyter or VS Code.
# All figures are saved to: outputs/figures/
# All tables are saved to:  outputs/tables/
#
# Required: pip install pandas numpy matplotlib seaborn scipy

# ── Cell 1: Setup ─────────────────────────────────────────────────────────────
import logging
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.signal import correlate

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
DATA_FINAL  = os.path.join(BASE_DIR, "data", "final")
FIG_DIR     = os.path.join(BASE_DIR, "outputs", "figures")
TAB_DIR     = os.path.join(BASE_DIR, "outputs", "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

# ── Colour palette (consistent across all figures) ────────────────────────────
TIER_COLORS = {
    "source":     "#E63946",   # red
    "target":     "#2A9D8F",   # teal
    "validation": "#F4A261",   # amber
}
MONSOON_COLORS = {
    "SW Monsoon (May-Sep)": "#4361EE",
    "NE Monsoon (Dec-Feb)": "#7209B7",
    "Inter-monsoon":        "#4CC9F0",
}

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi":        150,
    "figure.facecolor":  "white",
    "axes.facecolor":    "#FAFAFA",
    "axes.grid":         True,
    "grid.alpha":        0.35,
    "grid.linestyle":    "--",
    "font.family":       "DejaVu Sans",
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

def save_fig(name, tight=True):
    """Save the current matplotlib figure as PNG to FIG_DIR and close it."""
    path = os.path.join(FIG_DIR, f"{name}.png")
    if tight:
        plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info(f"  Saved: {path}")

log.info("Setup complete.")

# ── Cell 2: Load data ──────────────────────────────────────────────────────────
log.info("Loading data...")
df = pd.read_csv(
    os.path.join(DATA_FINAL, "dengue_climate_panel.csv"),
    parse_dates=["week_start"]
)
df["year"] = df["week_start"].dt.year
static = pd.read_csv(os.path.join(DATA_FINAL, "district_static_features.csv"))

# Merge static features
df = df.merge(static[["district", "pop_density_2022", "urban_pct_2012", "elevation_m"]],
              on="district", how="left", suffixes=("", "_static"))

log.info(f"Panel shape:  {df.shape}")
log.info(f"Date range:   {df['week_start'].min().date()} to {df['week_start'].max().date()}")
log.info(f"Districts:    {df['district'].nunique()}")
log.info(f"Tier counts:  {df.groupby('tier')['district'].nunique().to_dict()}")
log.info(f"Total cases:  {df['cases'].sum():,}")

# ── Cell 3: Figure 1 — National dengue trend 2009-2025 ────────────────────────
log.info("[Fig 1] National dengue trend...")

national = df.groupby("week_start")["cases"].sum().reset_index()
national["rolling_52w"] = national["cases"].rolling(52, center=True).mean()

fig, ax = plt.subplots(figsize=(14, 5))

ax.fill_between(national["week_start"], national["cases"],
                alpha=0.25, color="#E63946", label="Weekly cases")
ax.plot(national["week_start"], national["cases"],
        lw=0.5, color="#E63946", alpha=0.6)
ax.plot(national["week_start"], national["rolling_52w"],
        lw=2.5, color="#1D3557", label="52-week rolling mean", zorder=5)

# Annotate epidemic peaks
peaks = {
    2017: ("2017 Epidemic\n186,101 cases\n(largest ever)", "#E63946"),
    2019: ("2019 Outbreak\n105,049 cases", "#F4A261"),
}
for yr, (label, col) in peaks.items():
    peak_date = national[national["week_start"].dt.year == yr]["cases"].idxmax()
    peak_row  = national.loc[peak_date]
    ax.annotate(label,
                xy=(peak_row["week_start"], peak_row["cases"]),
                xytext=(0, 30), textcoords="offset points",
                arrowprops=dict(arrowstyle="->", color=col, lw=1.5),
                fontsize=8, color=col, ha="center",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor=col, alpha=0.9))

# Shade SW monsoon periods (May-Sep each year)
for yr in range(2009, 2026):
    ax.axvspan(pd.Timestamp(yr, 5, 1), pd.Timestamp(yr, 9, 30),
               alpha=0.06, color="#4361EE", zorder=0)

ax.set_title("Sri Lanka National Weekly Dengue Cases (2009–2025)", fontweight="bold", pad=12)
ax.set_xlabel("Year")
ax.set_ylabel("Reported Cases")
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.legend(loc="upper left")

# Add monsoon legend
sw_patch = mpatches.Patch(color="#4361EE", alpha=0.15, label="SW Monsoon (May-Sep)")
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles + [sw_patch], labels + ["SW Monsoon (May-Sep)"], loc="upper left")

save_fig("fig01_national_trend")

# ── Cell 4: Figure 2 — Annual cases by year (bar) ─────────────────────────────
log.info("[Fig 2] Annual totals bar chart...")

annual = df.groupby("year")["cases"].sum().reset_index()
colors_bar = ["#E63946" if y in [2017, 2019] else "#457B9D" for y in annual["year"]]

fig, ax = plt.subplots(figsize=(13, 5))
bars = ax.bar(annual["year"], annual["cases"], color=colors_bar, width=0.7,
              edgecolor="white", linewidth=0.5)

for bar, val in zip(bars, annual["cases"]):
    if val > 100000:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5000,
                f"{val/1000:.0f}K", ha="center", va="bottom", fontsize=7.5,
                fontweight="bold", color="#E63946")

ax.set_title("Annual Reported Dengue Cases — Sri Lanka (2009–2025)", fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("Total Cases")
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x/1000:.0f}K"))
ax.set_xticks(annual["year"])
ax.set_xticklabels(annual["year"], rotation=45, ha="right")

epic_patch  = mpatches.Patch(color="#E63946", label="Major epidemic year")
other_patch = mpatches.Patch(color="#457B9D", label="Endemic year")
ax.legend(handles=[epic_patch, other_patch])

save_fig("fig02_annual_totals")

# ── Cell 5: Figure 3 — District-tier case distribution ────────────────────────
log.info("[Fig 3] District tier comparison...")

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)

for i, tier in enumerate(["source", "target", "validation"]):
    ax = axes[i]
    tier_df = df[df["tier"] == tier]
    district_means = tier_df.groupby("district")["cases"].mean().sort_values(ascending=False)

    bars = ax.bar(range(len(district_means)), district_means.values,
                  color=TIER_COLORS[tier], edgecolor="white", linewidth=0.5, alpha=0.85)
    ax.set_xticks(range(len(district_means)))
    ax.set_xticklabels(district_means.index, rotation=45, ha="right", fontsize=8)
    ax.set_title(f"{tier.capitalize()} Districts\n(n={len(district_means)})",
                 fontweight="bold", color=TIER_COLORS[tier])
    ax.set_ylabel("Mean Weekly Cases" if i == 0 else "")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    # Annotate mean
    overall_mean = district_means.mean()
    ax.axhline(overall_mean, color="black", lw=1.2, ls="--", alpha=0.6)
    ax.text(len(district_means)-0.5, overall_mean * 1.05,
            f"Mean: {overall_mean:.0f}", ha="right", fontsize=8, color="black")

fig.suptitle("Mean Weekly Dengue Cases by District and Transfer Learning Tier",
             fontweight="bold", y=1.02)
save_fig("fig03_tier_comparison")

# ── Cell 6: Figure 4 — Heatmap cases by district × year ───────────────────────
log.info("[Fig 4] District x year heatmap...")

pivot = df.pivot_table(index="district", columns="year",
                       values="cases", aggfunc="sum")

# Sort districts by tier then by mean cases
tier_order = df.groupby("district")["tier"].first()
mean_cases = df.groupby("district")["cases"].mean()
district_order = (
    pd.DataFrame({"tier": tier_order, "mean": mean_cases})
    .sort_values(["tier", "mean"], ascending=[True, False])
    .index.tolist()
)
pivot = pivot.loc[district_order]

# Log-scale for better contrast
pivot_log = np.log1p(pivot)

fig, ax = plt.subplots(figsize=(16, 10))
sns.heatmap(pivot_log, ax=ax, cmap="YlOrRd",
            linewidths=0.3, linecolor="#EEEEEE",
            cbar_kws={"label": "log(1 + Annual Cases)", "shrink": 0.6})

# Add tier labels on y-axis
tier_colors_map = {d: TIER_COLORS[t] for d, t in tier_order.items()}
for label in ax.get_yticklabels():
    d = label.get_text()
    if d in tier_colors_map:
        label.set_color(tier_colors_map[d])
        label.set_fontweight("bold")

# Vertical line at 2017
years = list(pivot.columns)
if 2017 in years:
    ax.axvline(years.index(2017) + 0.5, color="#E63946", lw=2, ls="--", alpha=0.8)
    ax.text(years.index(2017) + 0.55, -0.5, "2017\nEpidemic",
            color="#E63946", fontsize=8, va="top")

ax.set_title("Annual Dengue Cases by District (2009–2025)\n"
             "Red = Source | Teal = Target | Amber = Validation",
             fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("")

# Add tier legend
patches = [mpatches.Patch(color=v, label=k.capitalize())
           for k, v in TIER_COLORS.items()]
ax.legend(handles=patches, loc="lower right", bbox_to_anchor=(1.15, 0),
          title="Tier", title_fontsize=9)

save_fig("fig04_district_year_heatmap")

# ── Cell 7: Figure 5 — Seasonal pattern (weekly average) ──────────────────────
log.info("[Fig 5] Seasonal pattern by tier...")

fig, ax = plt.subplots(figsize=(13, 5))

for tier in ["source", "target", "validation"]:
    tier_df = df[df["tier"] == tier].copy()
    seasonal = tier_df.groupby("week_of_year")["cases"].mean()

    # Normalise so tiers are on same scale (0-1)
    seasonal_norm = (seasonal - seasonal.min()) / (seasonal.max() - seasonal.min())
    ax.plot(seasonal_norm.index, seasonal_norm.values,
            lw=2.5, color=TIER_COLORS[tier],
            label=f"{tier.capitalize()} districts")
    ax.fill_between(seasonal_norm.index, seasonal_norm.values,
                    alpha=0.1, color=TIER_COLORS[tier])

# Shade monsoon seasons
ax.axvspan(18, 39, alpha=0.08, color="#4361EE", label="SW Monsoon (wk 18-39)")
ax.axvspan(1,  8,  alpha=0.08, color="#7209B7", label="NE Monsoon (wk 1-8)")
ax.axvspan(48, 52, alpha=0.08, color="#7209B7")

ax.set_title("Normalised Seasonal Dengue Pattern by Tier (Average Week of Year)",
             fontweight="bold")
ax.set_xlabel("ISO Week Number")
ax.set_ylabel("Normalised Mean Cases (0 = min, 1 = max)")
ax.set_xlim(1, 52)
ax.legend(loc="upper right")
ax.set_xticks([1, 9, 18, 27, 35, 44, 52])
ax.set_xticklabels(["Jan", "Mar", "May", "Jul", "Sep", "Nov", "Dec"])

save_fig("fig05_seasonal_pattern")

# ── Cell 8: Figure 6 — Rainfall-dengue cross-correlation ──────────────────────
log.info("[Fig 6] Rainfall-dengue cross-correlation...")

MAX_LAG = 20  # weeks
focus_districts = {
    "source":     ["Colombo", "Gampaha", "Kandy"],
    "target":     ["Mullaitivu", "Moneragala", "Mannar"],
    "validation": ["Ampara", "Jaffna"],
}

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

for col_idx, (tier, districts) in enumerate(focus_districts.items()):
    ax = axes[col_idx]
    for dist in districts:
        d_df = df[df["district"] == dist].sort_values("week_start")
        if len(d_df) < 100:
            continue
        cases_z    = stats.zscore(d_df["cases"].fillna(0))
        rainfall_z = stats.zscore(d_df["rainfall_mm"].fillna(0))

        # Cross-correlation
        full_cc = correlate(cases_z, rainfall_z, mode="full")
        n       = len(cases_z)
        lags    = np.arange(-(n-1), n)
        mask    = (lags >= 0) & (lags <= MAX_LAG)
        cc_vals = full_cc[mask] / n
        lag_vals = lags[mask]

        ax.plot(lag_vals, cc_vals, lw=1.8,
                label=dist, color=TIER_COLORS[tier], alpha=0.75)

    ax.axhline(0, color="black", lw=0.8, ls="--", alpha=0.5)
    # Significance threshold (approx 95% CI)
    n_approx = df[df["tier"] == tier]["week_start"].nunique()
    ci = 1.96 / np.sqrt(n_approx)
    ax.axhline(ci,  color="gray", lw=0.8, ls=":", alpha=0.6)
    ax.axhline(-ci, color="gray", lw=0.8, ls=":", alpha=0.6)

    ax.set_title(f"{tier.capitalize()} Districts",
                 fontweight="bold", color=TIER_COLORS[tier])
    ax.set_xlabel("Lag (weeks): rainfall leads dengue →")
    if col_idx == 0:
        ax.set_ylabel("Cross-correlation")
    ax.legend(fontsize=8)
    ax.set_xlim(0, MAX_LAG)

fig.suptitle("Cross-Correlation: Rainfall → Dengue Cases\n"
             "(Positive lag = rainfall precedes dengue outbreak)",
             fontweight="bold", y=1.03)
save_fig("fig06_rainfall_dengue_xcorr")

# ── Cell 9: Figure 7 — Climate feature distributions by tier ──────────────────
log.info("[Fig 7] Climate distributions by tier...")

climate_vars = {
    "rainfall_mm":   "Weekly Rainfall (mm)",
    "temp_mean_c":   "Mean Temperature (°C)",
    "humidity_pct":  "Relative Humidity (%)",
    "wind_speed_ms": "Wind Speed (m/s)",
}

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
axes = axes.flatten()

for i, (col, label) in enumerate(climate_vars.items()):
    ax = axes[i]
    for tier in ["source", "target", "validation"]:
        tier_df = df[df["tier"] == tier][col].dropna()
        # KDE plot
        kde_x = np.linspace(tier_df.min(), tier_df.max(), 300)
        kde   = stats.gaussian_kde(tier_df)
        ax.plot(kde_x, kde(kde_x), lw=2.2,
                color=TIER_COLORS[tier], label=tier.capitalize())
        ax.fill_between(kde_x, kde(kde_x), alpha=0.08, color=TIER_COLORS[tier])

    ax.set_title(label, fontweight="bold")
    ax.set_ylabel("Density")
    ax.legend()

fig.suptitle("Climate Feature Distributions by Transfer Learning Tier",
             fontweight="bold", y=1.02)
save_fig("fig07_climate_distributions")

# ── Cell 10: Figure 8 — Transfer gap visualisation ────────────────────────────
log.info("[Fig 8] Transfer gap (population density vs mean cases)...")

dist_stats = df.groupby(["district", "tier"]).agg(
    mean_cases=("cases", "mean"),
    std_cases=("cases", "std"),
).reset_index()
dist_stats = dist_stats.merge(
    static[["district", "pop_density_2022", "urban_pct_2012", "elevation_m"]],
    on="district", how="left"
)

fig, ax = plt.subplots(figsize=(11, 7))

for tier in ["source", "target", "validation"]:
    sub = dist_stats[dist_stats["tier"] == tier]
    ax.scatter(sub["pop_density_2022"], sub["mean_cases"],
               s=sub["std_cases"] / 10 + 40,
               color=TIER_COLORS[tier], alpha=0.75,
               label=f"{tier.capitalize()} ({len(sub)} districts)",
               edgecolors="white", linewidth=0.8, zorder=5)
    for _, row in sub.iterrows():
        ax.annotate(row["district"],
                    (row["pop_density_2022"], row["mean_cases"]),
                    fontsize=7, alpha=0.8,
                    xytext=(5, 3), textcoords="offset points")

# Log scale — spans 3 orders of magnitude
ax.set_xscale("log")
ax.set_yscale("log")

# Regression line on log-log
log_x = np.log(dist_stats["pop_density_2022"])
log_y = np.log(dist_stats["mean_cases"] + 1)
slope, intercept, r, p, _ = stats.linregress(log_x, log_y)
x_range = np.logspace(np.log10(dist_stats["pop_density_2022"].min()),
                      np.log10(dist_stats["pop_density_2022"].max()), 100)
ax.plot(x_range, np.exp(intercept) * x_range**slope,
        color="black", lw=1.5, ls="--", alpha=0.5,
        label=f"Log-log fit (r={r:.2f}, p={p:.3f})")

ax.set_title("Transfer Gap: Population Density vs Mean Weekly Cases\n"
             "(Bubble size = case variability; log-log scale)",
             fontweight="bold")
ax.set_xlabel("Population Density (persons/km², log scale)")
ax.set_ylabel("Mean Weekly Cases (log scale)")
ax.legend(loc="upper left")

save_fig("fig08_transfer_gap")

# ── Cell 11: Figure 9 — 2017 epidemic district breakdown ──────────────────────
log.info("[Fig 9] 2017 epidemic breakdown...")

epi2017 = df[df["year"] == 2017].copy()
epi2017_weekly = epi2017.groupby(["week_start", "tier"])["cases"].sum().reset_index()

fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

for i, tier in enumerate(["source", "target", "validation"]):
    ax = axes[i]
    tier_data = epi2017_weekly[epi2017_weekly["tier"] == tier]
    ax.fill_between(tier_data["week_start"], tier_data["cases"],
                    alpha=0.4, color=TIER_COLORS[tier])
    ax.plot(tier_data["week_start"], tier_data["cases"],
            lw=2, color=TIER_COLORS[tier], label=tier.capitalize())
    ax.set_ylabel("Cases")
    ax.set_title(f"{tier.capitalize()} Districts — 2017",
                 fontweight="bold", color=TIER_COLORS[tier])
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:,.0f}"))

fig.suptitle("2017 Dengue Epidemic Dynamics by Transfer Learning Tier",
             fontweight="bold", y=1.02)
axes[-1].set_xlabel("Week (2017)")
save_fig("fig09_2017_epidemic_breakdown")

# ── Cell 12: Figure 10 — Outbreak rate by district ────────────────────────────
log.info("[Fig 10] Outbreak rate by district...")

outbreak_rates = (
    df.groupby(["district", "tier"])["is_outbreak"]
    .mean()
    .reset_index()
    .rename(columns={"is_outbreak": "outbreak_rate"})
    .sort_values(["tier", "outbreak_rate"], ascending=[True, False])
)

fig, ax = plt.subplots(figsize=(14, 6))

colors_bar = [TIER_COLORS[t] for t in outbreak_rates["tier"]]
bars = ax.bar(range(len(outbreak_rates)), outbreak_rates["outbreak_rate"] * 100,
              color=colors_bar, edgecolor="white", linewidth=0.5)

ax.set_xticks(range(len(outbreak_rates)))
ax.set_xticklabels(outbreak_rates["district"], rotation=45, ha="right", fontsize=8)
ax.axhline(25, color="black", lw=1.2, ls="--", alpha=0.5, label="25% (threshold line)")
ax.set_title("Outbreak Rate by District\n(Outbreak = cases > district's 75th percentile)",
             fontweight="bold")
ax.set_ylabel("Outbreak Rate (%)")
ax.set_ylim(0, 40)

patches = [mpatches.Patch(color=v, label=k.capitalize())
           for k, v in TIER_COLORS.items()]
ax.legend(handles=patches + [ax.get_lines()[0]], loc="upper right")

save_fig("fig10_outbreak_rates")

# ── Cell 13: Table 1 — Dataset summary statistics ─────────────────────────────
log.info("[Table 1] Dataset summary...")

summary = df.groupby("tier").agg(
    Districts=("district", "nunique"),
    Weeks=("week_start", "nunique"),
    Total_Cases=("cases", "sum"),
    Mean_Weekly_Cases=("cases", "mean"),
    Std_Weekly_Cases=("cases", "std"),
    Median_Cases=("cases", "median"),
    Outbreak_Rate=("is_outbreak", "mean"),
    Mean_Rainfall_mm=("rainfall_mm", "mean"),
    Mean_Temp_C=("temp_mean_c", "mean"),
    Mean_Humidity_pct=("humidity_pct", "mean"),
).round(2)

summary["Total_Cases"] = summary["Total_Cases"].map("{:,}".format)
summary["Outbreak_Rate"] = (summary["Outbreak_Rate"] * 100).map("{:.1f}%".format)
summary.to_csv(os.path.join(TAB_DIR, "table1_dataset_summary.csv"))
print(summary.to_string())

# ── Cell 14: Table 2 — District-level statistics ──────────────────────────────
log.info("[Table 2] District statistics...")

dist_table = df.groupby(["district", "tier", "province"]).agg(
    Total_Cases=("cases", "sum"),
    Mean_Weekly=("cases", "mean"),
    Peak_Week=("cases", "max"),
    Outbreak_Rate=("is_outbreak", "mean"),
    Coverage_pct=("week_start", "count"),
).reset_index()

# Add population density
dist_table = dist_table.merge(
    static[["district", "pop_density_2022", "urban_pct_2012"]],
    on="district", how="left"
)
dist_table["Mean_Weekly"]   = dist_table["Mean_Weekly"].round(1)
dist_table["Outbreak_Rate"] = (dist_table["Outbreak_Rate"] * 100).round(1)
dist_table["Total_Cases"]   = dist_table["Total_Cases"].map("{:,}".format)
dist_table = dist_table.sort_values(["tier", "Mean_Weekly"], ascending=[True, False])
dist_table.to_csv(os.path.join(TAB_DIR, "table2_district_statistics.csv"), index=False)
print(dist_table[["district", "tier", "Mean_Weekly", "Outbreak_Rate",
                   "pop_density_2022"]].to_string(index=False))

# ── Cell 15: Table 3 — Transfer gap quantification ────────────────────────────
log.info("[Table 3] Transfer gap...")

transfer_gap = df.groupby("tier")["cases"].agg(["mean", "std", "median"]).round(2)
transfer_gap.columns = ["Mean", "Std", "Median"]
transfer_gap["CV (%)"] = (transfer_gap["Std"] / transfer_gap["Mean"] * 100).round(1)
source_mean = transfer_gap.loc["source", "Mean"]
transfer_gap["Gap_vs_Source"] = (
    (source_mean / transfer_gap["Mean"]).round(1).astype(str) + "x"
)
transfer_gap.to_csv(os.path.join(TAB_DIR, "table3_transfer_gap.csv"))
print(transfer_gap.to_string())

# ── Cell 16: Figure 11 — Correlation matrix (key features) ────────────────────
log.info("[Fig 11] Correlation matrix...")

key_cols = [
    "cases", "rainfall_mm", "temp_mean_c", "humidity_pct",
    "wind_speed_ms", "rainfall_mm_lag4w", "rainfall_mm_lag8w",
    "cases_lag1w", "cases_lag4w", "pop_density",
]
key_cols = [c for c in key_cols if c in df.columns]
corr_df  = df[key_cols].corr()

labels = {
    "cases":             "Cases",
    "rainfall_mm":       "Rainfall",
    "temp_mean_c":       "Temp (mean)",
    "humidity_pct":      "Humidity",
    "wind_speed_ms":     "Wind Speed",
    "rainfall_mm_lag4w": "Rainfall (lag 4w)",
    "rainfall_mm_lag8w": "Rainfall (lag 8w)",
    "cases_lag1w":       "Cases (lag 1w)",
    "cases_lag4w":       "Cases (lag 4w)",
    "pop_density":       "Pop Density",
}
corr_df.index   = [labels.get(c, c) for c in corr_df.index]
corr_df.columns = [labels.get(c, c) for c in corr_df.columns]

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_df, dtype=bool))
sns.heatmap(corr_df, ax=ax, mask=mask,
            annot=True, fmt=".2f", annot_kws={"size": 8},
            cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            linewidths=0.5, square=True,
            cbar_kws={"shrink": 0.7, "label": "Pearson r"})
ax.set_title("Correlation Matrix: Key Features\n"
             "(All districts combined)", fontweight="bold")
save_fig("fig11_correlation_matrix")

# ── Cell 17: Final summary ─────────────────────────────────────────────────────
log.info("=" * 60)
log.info("EDA COMPLETE")
log.info("=" * 60)
log.info(f"Figures saved to: {FIG_DIR}")
log.info(f"Tables saved to:  {TAB_DIR}")
log.info("Figures generated:")
figs = [
    "fig01 - National dengue trend 2009-2025",
    "fig02 - Annual totals bar chart",
    "fig03 - District tier comparison",
    "fig04 - District x year heatmap",
    "fig05 - Seasonal pattern by tier",
    "fig06 - Rainfall-dengue cross-correlation",
    "fig07 - Climate distributions by tier",
    "fig08 - Transfer gap (density vs cases)",
    "fig09 - 2017 epidemic breakdown",
    "fig10 - Outbreak rates by district",
    "fig11 - Correlation matrix",
]
for f in figs:
    log.info(f"  {f}")

log.info("Tables generated:")
tables = [
    "table1 - Dataset summary statistics",
    "table2 - District-level statistics",
    "table3 - Transfer gap quantification",
]
for t in tables:
    log.info(f"  {t}")

log.info("Key findings for paper:")
src_mean = df[df["tier"]=="source"]["cases"].mean()
tgt_mean = df[df["tier"]=="target"]["cases"].mean()
gap = src_mean / tgt_mean
peak_yr  = df.groupby("year")["cases"].sum().idxmax()
peak_val = df.groupby("year")["cases"].sum().max()
log.info(f"  - Source districts average {gap:.1f}x more cases than target")
log.info(f"  - Peak epidemic: {peak_yr} with {peak_val:,} cases nationally")
log.info(f"  - 2017 represents {peak_val/df.groupby('year')['cases'].sum().mean():.1f}x the average annual burden")
log.info("=" * 60)

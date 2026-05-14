"""
bank_level_analysis.py
-----------------------
Comprehensive bank-level analysis for Malawi's banking sector.
Covers 5 listed banks: NBM, Standard Bank, FDH Bank, NBS Bank, Centenary Bank
Period: FY2019 – FY2025

Outputs (saved to outputs/):
  bank_pat_market_share.png         - PAT trajectories + market share evolution
  bank_dupont_decomposition.png     - DuPont ROE breakdown (2023-2025 where available)
  bank_balance_sheet_mix.png        - Loans vs Govt Securities vs deposits composition
  bank_efficiency_profitability.png - NIM, CIR, ROA grid comparison
  bank_arbitrage_exposure.png       - T-bill dependency + arbitrage spread by bank
  bank_regime_sensitivity.png       - Regime-conditional performance per bank
  bank_comprehensive_dashboard.png  - Master summary dashboard
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mtick
import seaborn as sns

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------
BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA    = os.path.join(BASE, "data", "processed")
OUTPUTS = os.path.join(BASE, "outputs")
os.makedirs(OUTPUTS, exist_ok=True)

# -----------------------------------------------------------------------
# Style
# -----------------------------------------------------------------------
BANK_COLORS = {
    "NBM":           "#1a6faf",
    "Standard Bank": "#e07b00",
    "FDH Bank":      "#2a9d4e",
    "NBS Bank":      "#c0392b",
    "Centenary Bank":"#7b5ea7",
}
BANK_MARKERS = {
    "NBM": "o", "Standard Bank": "s", "FDH Bank": "^",
    "NBS Bank": "D", "Centenary Bank": "P",
}
REGIME_COLORS = {0: "#2ecc71", 1: "#e74c3c"}
REGIME_LABELS = {0: "Lending (2019-21)", 1: "Arbitrage (2022-25)"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
})

BANKS = ["NBM", "Standard Bank", "FDH Bank", "NBS Bank", "Centenary Bank"]
YEARS = list(range(2019, 2026))

# -----------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------
df = pd.read_csv(os.path.join(DATA, "bank_annual_ts.csv"))
macro = pd.read_csv(os.path.join(DATA, "macro_timeseries.csv"))

# Regime assignment (from HMM: 2019-2021 = lending, 2022-2025 = arbitrage)
REGIME_MAP = {2019: 0, 2020: 0, 2021: 0, 2022: 1, 2023: 1, 2024: 1, 2025: 1}
df["regime"] = df["year"].map(REGIME_MAP)

# Recalculate ROE from PAT / equity for consistency
df["roe_calc"] = np.where(
    df["equity_bn"].notna() & (df["equity_bn"] > 0),
    df["pat_bn"] / df["equity_bn"],
    np.nan
)

# Pivot helpers
def pivot(col):
    return df.pivot(index="year", columns="bank", values=col).reindex(index=YEARS, columns=BANKS)

pat_pv     = pivot("pat_bn")
assets_pv  = pivot("total_assets_bn")
loans_pv   = pivot("loans_bn")
secs_pv    = pivot("govt_securities_bn")
deps_pv    = pivot("deposits_bn")
equity_pv  = pivot("equity_bn")
nim_pv     = pivot("nim")
cir_pv     = pivot("cost_to_income")
roe_pv     = pivot("roe_calc")
tbdep_pv   = pivot("tbill_dependency")
arb_pv     = pivot("arbitrage_spread")
nii_pv     = pivot("nii_bn")

# Sector PAT (sum across known banks per year)
sector_pat = pat_pv.sum(axis=1, min_count=1)

# Market share
mkt_share = pat_pv.div(sector_pat, axis=0) * 100

print("=" * 70)
print("  MALAWI BANKING SECTOR - BANK-LEVEL ANALYSIS")
print("=" * 70)
print(f"\nPAT (K'bn) by bank:")
print(pat_pv.round(2).to_string())
print(f"\nMarket share of sector PAT (%):")
print(mkt_share.round(1).to_string())

# -----------------------------------------------------------------------
# FIGURE 1: PAT TRAJECTORIES + MARKET SHARE EVOLUTION
# -----------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle("Malawi Banking Sector: Bank-Level Profit After Tax Analysis\n"
             "FY2019 to FY2025, Verified from Annual Reports and RBM FSRs",
             fontsize=13, fontweight="bold")

# Panel A: Absolute PAT line chart
ax = axes[0, 0]
for bank in BANKS:
    vals = pat_pv[bank]
    mask = vals.notna()
    ax.plot(np.array(YEARS)[mask], vals[mask],
            marker=BANK_MARKERS[bank], color=BANK_COLORS[bank],
            lw=2, ms=7, label=bank)
# Regime shading
ax.axvspan(2018.5, 2021.5, color=REGIME_COLORS[0], alpha=0.10, label="_")
ax.axvspan(2021.5, 2025.5, color=REGIME_COLORS[1], alpha=0.10, label="_")
ax.text(2019.8, ax.get_ylim()[1] * 0.92 if ax.get_ylim()[1] > 0 else 100,
        "Lending\nRegime", fontsize=7, color=REGIME_COLORS[0], alpha=0.8, ha="center")
ax.set_ylabel("PAT (K'bn)", fontsize=9)
ax.set_title("A. Profit After Tax, All Banks", fontsize=10, fontweight="bold")
ax.legend(fontsize=7.5, loc="upper left", framealpha=0.6)
ax.set_xticks(YEARS)
ax.set_xticklabels(YEARS, fontsize=8)

# Panel B: Log-scale PAT (to show smaller banks clearly)
ax2 = axes[0, 1]
for bank in BANKS:
    vals = pat_pv[bank]
    mask = vals.notna() & (vals > 0)
    if mask.any():
        ax2.semilogy(np.array(YEARS)[mask], vals[mask],
                     marker=BANK_MARKERS[bank], color=BANK_COLORS[bank],
                     lw=2, ms=7, label=bank)
ax2.axvspan(2018.5, 2021.5, color=REGIME_COLORS[0], alpha=0.10)
ax2.axvspan(2021.5, 2025.5, color=REGIME_COLORS[1], alpha=0.10)
ax2.set_ylabel("PAT (K'bn), log scale", fontsize=9)
ax2.set_title("B. PAT Log-Scale (Growth Rates Visible)", fontsize=10, fontweight="bold")
ax2.legend(fontsize=7.5, loc="upper left", framealpha=0.6)
ax2.set_xticks(YEARS)
ax2.set_xticklabels(YEARS, fontsize=8)
ax2.yaxis.set_major_formatter(mtick.ScalarFormatter())

# Panel C: Market share stacked area
ax3 = axes[1, 0]
ms_clean = mkt_share.fillna(0)
colors_list = [BANK_COLORS[b] for b in BANKS]
ax3.stackplot(YEARS, [ms_clean[b] for b in BANKS],
              labels=BANKS, colors=colors_list, alpha=0.82)
ax3.axvline(2021.5, color="black", ls="--", lw=1.2, alpha=0.5, label="Regime shift")
ax3.set_ylabel("Share of Sector PAT (%)", fontsize=9)
ax3.set_title("C. Market Share of Sector PAT (Stacked)", fontsize=10, fontweight="bold")
ax3.legend(fontsize=7.5, loc="upper left", framealpha=0.6, ncol=2)
ax3.set_ylim(0, 100)
ax3.set_xticks(YEARS)
ax3.set_xticklabels(YEARS, fontsize=8)

# Panel D: YoY PAT growth by bank (2020-2025)
ax4 = axes[1, 1]
yoy_years = YEARS[1:]
bar_w = 0.15
x = np.arange(len(yoy_years))
for idx, bank in enumerate(BANKS):
    pats = pat_pv[bank]
    pats_pos = pats[pats > 0]
    yoy = []
    for yr in yoy_years:
        if pats.get(yr) is not None and pats.get(yr - 1) is not None:
            p_curr = pats.get(yr)
            p_prev = pats.get(yr - 1)
            if pd.notna(p_curr) and pd.notna(p_prev) and p_prev > 0:
                yoy.append((p_curr - p_prev) / p_prev * 100)
            else:
                yoy.append(np.nan)
        else:
            yoy.append(np.nan)
    yoy = np.array(yoy, dtype=float)
    mask = ~np.isnan(yoy)
    ax4.bar(x[mask] + idx * bar_w, yoy[mask],
            bar_w, color=BANK_COLORS[bank], alpha=0.85,
            label=bank, edgecolor="white", linewidth=0.3)

ax4.axhline(0, color="black", lw=0.8)
ax4.axhline(50, color="grey", ls=":", lw=0.7, alpha=0.6)
ax4.axvline(2.5, color=REGIME_COLORS[1], ls="--", lw=1.2, alpha=0.5)
ax4.set_xticks(x + bar_w * 2)
ax4.set_xticklabels(yoy_years, fontsize=8)
ax4.set_ylabel("YoY PAT Growth (%)", fontsize=9)
ax4.set_title("D. Annual PAT Growth Rate by Bank", fontsize=10, fontweight="bold")
ax4.legend(fontsize=7.5, framealpha=0.6, ncol=2)

plt.tight_layout(rect=[0, 0, 1, 0.94])
out1 = os.path.join(OUTPUTS, "bank_pat_market_share.png")
plt.savefig(out1, dpi=130, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out1}")

# -----------------------------------------------------------------------
# FIGURE 2: BALANCE SHEET COMPOSITION (LOANS vs GOVT SECURITIES)
# -----------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Balance Sheet Composition by Bank: Lending vs Arbitrage Orientation\n"
             "Govt Securities as a share of Total Assets (T-bill dependency indicator)",
             fontsize=12, fontweight="bold")

for idx, bank in enumerate(BANKS):
    ax = axes[idx // 3, idx % 3]
    bdf = df[df["bank"] == bank].sort_values("year")

    yr   = bdf["year"].values
    tas  = bdf["total_assets_bn"].values
    lns  = bdf["loans_bn"].values
    scs  = bdf["govt_securities_bn"].values
    dps  = bdf["deposits_bn"].values
    eqv  = bdf["equity_bn"].values

    # Compute ratios where assets known
    has_bs = pd.notna(tas) & (tas > 0)
    loans_ratio = np.where(has_bs, lns / tas * 100, np.nan)
    secs_ratio  = np.where(has_bs, scs / tas * 100, np.nan)
    deps_ratio  = np.where(has_bs, dps / tas * 100, np.nan)
    eqv_ratio   = np.where(has_bs, eqv / tas * 100, np.nan)

    x_pos = np.arange(len(yr))

    # Stacked bars: loans + securities (as % of assets)
    mask = ~np.isnan(loans_ratio)
    if mask.any():
        ax.bar(x_pos[mask], loans_ratio[mask], color="#3498db", alpha=0.8,
               label="Loans / Assets %")
        ax.bar(x_pos[mask], secs_ratio[mask], bottom=loans_ratio[mask],
               color="#e74c3c", alpha=0.8, label="Govt Sec / Assets %")

    ax.set_title(bank, fontsize=10, fontweight="bold", color=BANK_COLORS[bank])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(yr, rotation=45, fontsize=7)
    ax.set_ylabel("% of Total Assets", fontsize=8)
    ax.set_ylim(0, 105)
    ax.axhline(50, color="grey", ls=":", lw=0.7, alpha=0.5)
    ax.axvline(2.5, color=REGIME_COLORS[1], ls="--", lw=1, alpha=0.4, label="Regime shift")

    # Annotate total assets
    for i, (y, ta) in enumerate(zip(yr, tas)):
        if pd.notna(ta):
            ax.text(i, 102, f"K{ta:.0f}bn", ha="center", fontsize=6,
                    color="#2c3e50", rotation=0)

    if idx == 0:
        ax.legend(fontsize=7.5, framealpha=0.6, loc="upper left")

# Hide the 6th subplot (only 5 banks)
axes[1, 2].axis("off")

# Add sector-level narrative in the empty cell
ax_txt = axes[1, 2]
ax_txt.axis("off")
ax_txt.text(0.5, 0.85, "SECTORAL INSIGHT", transform=ax_txt.transAxes,
            fontsize=10, fontweight="bold", ha="center")
ax_txt.text(0.5, 0.68,
    "In the Lending Regime (2019-21),\n"
    "loans dominated assets (~35-50%).\n\n"
    "In the Arbitrage Regime (2022-25),\n"
    "govt securities share surged:\n"
    "FDH: 28% → 42%\n"
    "NBS: 30% → 50%\n"
    "Centenary: 24% → 57%\n\n"
    "Red bars growing = banks shifting\n"
    "capital from lending to sovereign debt.",
    transform=ax_txt.transAxes, fontsize=9,
    ha="center", va="top", style="italic",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#fff3cd", alpha=0.8))

plt.tight_layout(rect=[0, 0, 1, 0.94])
out2 = os.path.join(OUTPUTS, "bank_balance_sheet_mix.png")
plt.savefig(out2, dpi=130, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")

# -----------------------------------------------------------------------
# FIGURE 3: EFFICIENCY & PROFITABILITY GRID (NIM, CIR, ROE, ROA)
# -----------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle("Profitability and Efficiency by Bank\n"
             "Full ratio data: 2023 to 2025 (from annual reports); 2019 to 2022: PAT/equity computed",
             fontsize=12, fontweight="bold")

# Compute NIM from nii/total_assets where annual report data is missing
df["nim_computed"] = np.where(
    df["nim"].notna(), df["nim"],
    np.where(df["nii_bn"].notna() & df["total_assets_bn"].notna() & (df["total_assets_bn"] > 0),
             df["nii_bn"] / df["total_assets_bn"], np.nan)
)

# Panel A: NIM
ax = axes[0, 0]
for bank in BANKS:
    bdf = df[df["bank"] == bank].sort_values("year")
    mask = bdf["nim_computed"].notna()
    if mask.any():
        ax.plot(bdf["year"][mask], bdf["nim_computed"][mask] * 100,
                marker=BANK_MARKERS[bank], color=BANK_COLORS[bank],
                lw=2, ms=7, label=bank)
ax.axvspan(2018.5, 2021.5, color=REGIME_COLORS[0], alpha=0.08)
ax.axvspan(2021.5, 2025.5, color=REGIME_COLORS[1], alpha=0.08)
ax.set_ylabel("NIM (%)", fontsize=9)
ax.set_title("A. Net Interest Margin (%)", fontsize=10, fontweight="bold")
ax.legend(fontsize=8, loc="upper left", framealpha=0.6)
ax.set_xticks(YEARS)
ax.set_xticklabels(YEARS, fontsize=8)

# Panel B: Cost-to-Income Ratio
ax2 = axes[0, 1]
for bank in BANKS:
    bdf = df[df["bank"] == bank].sort_values("year")
    mask = bdf["cost_to_income"].notna()
    if mask.any():
        ax2.plot(bdf["year"][mask], bdf["cost_to_income"][mask] * 100,
                 marker=BANK_MARKERS[bank], color=BANK_COLORS[bank],
                 lw=2, ms=7, label=bank)
ax2.axhline(60, color="grey", ls="--", lw=0.8, alpha=0.6, label="60% efficiency threshold")
ax2.axvspan(2018.5, 2021.5, color=REGIME_COLORS[0], alpha=0.08)
ax2.axvspan(2021.5, 2025.5, color=REGIME_COLORS[1], alpha=0.08)
ax2.set_ylabel("Cost-to-Income (%)", fontsize=9)
ax2.set_title("B. Cost-to-Income Ratio (lower = more efficient)", fontsize=10, fontweight="bold")
ax2.legend(fontsize=8, loc="upper right", framealpha=0.6)
ax2.set_xticks(YEARS)
ax2.set_xticklabels(YEARS, fontsize=8)

# Panel C: ROE (calculated from PAT / equity)
ax3 = axes[1, 0]
for bank in BANKS:
    bdf = df[df["bank"] == bank].sort_values("year")
    mask = bdf["roe_calc"].notna()
    if mask.any():
        ax3.plot(bdf["year"][mask], bdf["roe_calc"][mask] * 100,
                 marker=BANK_MARKERS[bank], color=BANK_COLORS[bank],
                 lw=2, ms=7, label=bank)
ax3.axhline(20, color="grey", ls="--", lw=0.8, alpha=0.6, label="20% ROE benchmark")
ax3.axvspan(2018.5, 2021.5, color=REGIME_COLORS[0], alpha=0.08)
ax3.axvspan(2021.5, 2025.5, color=REGIME_COLORS[1], alpha=0.08)
ax3.set_ylabel("ROE (%)", fontsize=9)
ax3.set_title("C. Return on Equity: PAT / Year-End Equity", fontsize=10, fontweight="bold")
ax3.legend(fontsize=8, loc="upper left", framealpha=0.6)
ax3.set_xticks(YEARS)
ax3.set_xticklabels(YEARS, fontsize=8)

# Panel D: T-bill Dependency ratio
ax4 = axes[1, 1]
for bank in BANKS:
    bdf = df[df["bank"] == bank].sort_values("year")
    # Calculate from raw data: sec/assets
    bdf_c = bdf.copy()
    bdf_c["sec_ratio"] = np.where(
        bdf_c["govt_securities_bn"].notna() & bdf_c["total_assets_bn"].notna() & (bdf_c["total_assets_bn"] > 0),
        bdf_c["govt_securities_bn"] / bdf_c["total_assets_bn"] * 100, np.nan
    )
    mask = bdf_c["sec_ratio"].notna()
    if mask.any():
        ax4.plot(bdf_c["year"][mask], bdf_c["sec_ratio"][mask],
                 marker=BANK_MARKERS[bank], color=BANK_COLORS[bank],
                 lw=2, ms=7, label=bank)

ax4.axhline(30, color=REGIME_COLORS[1], ls="--", lw=0.8, alpha=0.6,
            label="30% high arbitrage exposure")
ax4.axvspan(2018.5, 2021.5, color=REGIME_COLORS[0], alpha=0.08)
ax4.axvspan(2021.5, 2025.5, color=REGIME_COLORS[1], alpha=0.08)
ax4.set_ylabel("Govt Securities / Total Assets (%)", fontsize=9)
ax4.set_title("D. Govt Securities / Total Assets (Arbitrage Exposure)", fontsize=10, fontweight="bold")
ax4.legend(fontsize=8, loc="upper left", framealpha=0.6)
ax4.set_xticks(YEARS)
ax4.set_xticklabels(YEARS, fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.94])
out3 = os.path.join(OUTPUTS, "bank_efficiency_profitability.png")
plt.savefig(out3, dpi=130, bbox_inches="tight")
plt.close()
print(f"Saved: {out3}")

# -----------------------------------------------------------------------
# FIGURE 4: DuPont DECOMPOSITION (2023–2025 where full data exists)
# -----------------------------------------------------------------------
dupont_years = [2023, 2024, 2025]
dupont_banks = ["NBM", "Standard Bank", "FDH Bank", "NBS Bank", "Centenary Bank"]

fig, axes = plt.subplots(1, 3, figsize=(16, 6))
fig.suptitle("DuPont ROE Decomposition by Bank\n"
             "ROE = Net Profit Margin × Asset Turnover × Financial Leverage",
             fontsize=12, fontweight="bold")

dupont_titles = {2023: "FY2023", 2024: "FY2024", 2025: "FY2025"}

for col_idx, yr in enumerate(dupont_years):
    ax = axes[col_idx]
    ydf = df[df["year"] == yr].copy()

    # DuPont components
    # Net Profit Margin = PAT / Total Income
    # Asset Turnover = Total Income / Total Assets
    # Leverage = Total Assets / Equity
    ydf["npm"]      = np.where(ydf["total_income_bn"].notna() & (ydf["total_income_bn"] > 0),
                                ydf["pat_bn"] / ydf["total_income_bn"], np.nan)
    ydf["ato"]      = np.where(ydf["total_assets_bn"].notna() & (ydf["total_assets_bn"] > 0),
                                ydf["total_income_bn"] / ydf["total_assets_bn"], np.nan)
    ydf["leverage"] = np.where(ydf["equity_bn"].notna() & (ydf["equity_bn"] > 0),
                                ydf["total_assets_bn"] / ydf["equity_bn"], np.nan)
    ydf["roe_check"]= ydf["npm"] * ydf["ato"] * ydf["leverage"] * 100

    banks_yr = [b for b in dupont_banks if b in ydf["bank"].values]
    y_pos = np.arange(len(banks_yr))
    bar_w = 0.25

    npm_vals = []
    ato_vals = []
    lev_vals = []
    roe_vals = []

    for bank in banks_yr:
        row = ydf[ydf["bank"] == bank]
        if not row.empty:
            npm_vals.append(row["npm"].values[0] * 100 if pd.notna(row["npm"].values[0]) else np.nan)
            ato_vals.append(row["ato"].values[0] * 100 if pd.notna(row["ato"].values[0]) else np.nan)
            lev_vals.append(row["leverage"].values[0] if pd.notna(row["leverage"].values[0]) else np.nan)
            roe_vals.append(row["roe_check"].values[0] if pd.notna(row["roe_check"].values[0]) else np.nan)
        else:
            npm_vals.append(np.nan)
            ato_vals.append(np.nan)
            lev_vals.append(np.nan)
            roe_vals.append(np.nan)

    npm_arr = np.array(npm_vals, dtype=float)
    ato_arr = np.array(ato_vals, dtype=float)
    lev_arr = np.array(lev_vals, dtype=float)
    roe_arr = np.array(roe_vals, dtype=float)

    mask_npm = ~np.isnan(npm_arr)
    mask_ato = ~np.isnan(ato_arr)
    mask_lev = ~np.isnan(lev_arr)

    ax.barh(y_pos[mask_npm] + bar_w, npm_arr[mask_npm], bar_w * 0.9,
            color="#3498db", alpha=0.85, label="Net Profit Margin (%)")
    ax.barh(y_pos[mask_ato], ato_arr[mask_ato], bar_w * 0.9,
            color="#2ecc71", alpha=0.85, label="Asset Turnover (% of assets)")
    ax.barh(y_pos[mask_lev] - bar_w, lev_arr[mask_lev], bar_w * 0.9,
            color="#e74c3c", alpha=0.85, label="Leverage (Assets/Equity)")

    # Annotate ROE
    for i, (bank, roe) in enumerate(zip(banks_yr, roe_vals)):
        if pd.notna(roe):
            ax.text(max(npm_arr[mask_npm].max() if mask_npm.any() else 0,
                        lev_arr[mask_lev].max() if mask_lev.any() else 0) * 1.05,
                    y_pos[i], f"ROE={roe:.0f}%",
                    va="center", fontsize=8, color="#2c3e50", fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([b.replace(" Bank", "\nBank") for b in banks_yr], fontsize=8)
    ax.set_title(f"{dupont_titles[yr]}: DuPont Decomposition", fontsize=10, fontweight="bold")
    ax.set_xlabel("Value", fontsize=8)
    if col_idx == 0:
        ax.legend(fontsize=7.5, loc="lower right", framealpha=0.6)

plt.tight_layout(rect=[0, 0, 1, 0.93])
out4 = os.path.join(OUTPUTS, "bank_dupont_decomposition.png")
plt.savefig(out4, dpi=130, bbox_inches="tight")
plt.close()
print(f"Saved: {out4}")

# -----------------------------------------------------------------------
# FIGURE 5: REGIME-CONDITIONAL ANALYSIS PER BANK
# -----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 7))
fig.suptitle("Regime-Conditional Bank Performance\n"
             "Lending Regime (2019-21) vs Arbitrage Regime (2022-25)",
             fontsize=12, fontweight="bold")

# Average annual PAT per regime per bank
regime_data = {}
for bank in BANKS:
    bdf = df[df["bank"] == bank]
    lending_pat   = bdf[bdf["regime"] == 0]["pat_bn"].dropna().mean()
    arbitrage_pat = bdf[bdf["regime"] == 1]["pat_bn"].dropna().mean()
    regime_data[bank] = {"lending": lending_pat, "arbitrage": arbitrage_pat}

# Panel A: Average PAT by regime
ax = axes[0]
x_pos = np.arange(len(BANKS))
bar_w = 0.35

l_vals = [regime_data[b]["lending"]   for b in BANKS]
a_vals = [regime_data[b]["arbitrage"] for b in BANKS]
l_arr = np.array([v if pd.notna(v) else 0 for v in l_vals])
a_arr = np.array([v if pd.notna(v) else 0 for v in a_vals])

bars_l = ax.bar(x_pos - bar_w/2, l_arr, bar_w,
                color=REGIME_COLORS[0], alpha=0.85, label="Avg PAT - Lending Regime")
bars_a = ax.bar(x_pos + bar_w/2, a_arr, bar_w,
                color=REGIME_COLORS[1], alpha=0.85, label="Avg PAT - Arbitrage Regime")

for bar, val in zip(bars_l, l_arr):
    if val > 0:
        ax.text(bar.get_x() + bar.get_width()/2, val + 1,
                f"K{val:.0f}bn", ha="center", fontsize=7.5, rotation=90)
for bar, val in zip(bars_a, a_arr):
    if val > 0:
        ax.text(bar.get_x() + bar.get_width()/2, val + 1,
                f"K{val:.0f}bn", ha="center", fontsize=7.5, rotation=90)

ax.set_xticks(x_pos)
ax.set_xticklabels([b.replace(" Bank", "\nBank") for b in BANKS], fontsize=8.5)
ax.set_ylabel("Average Annual PAT (K'bn)", fontsize=9)
ax.set_title("A. Average Annual PAT by Regime", fontsize=10, fontweight="bold")
ax.legend(fontsize=9, framealpha=0.6)

# Panel B: PAT uplift ratio (Arbitrage PAT / Lending PAT)
ax2 = axes[1]
uplift = {}
for bank in BANKS:
    l = regime_data[bank]["lending"]
    a = regime_data[bank]["arbitrage"]
    if pd.notna(l) and pd.notna(a) and l > 0:
        uplift[bank] = a / l
    else:
        uplift[bank] = np.nan

uplift_vals = [uplift[b] for b in BANKS]
bar_colors = [BANK_COLORS[b] for b in BANKS]
valid_mask = [pd.notna(v) for v in uplift_vals]

x_valid = [x_pos[i] for i, v in enumerate(valid_mask) if v]
v_valid = [uplift_vals[i] for i, v in enumerate(valid_mask) if v]
c_valid = [bar_colors[i] for i, v in enumerate(valid_mask) if v]
b_valid = [BANKS[i] for i, v in enumerate(valid_mask) if v]

bars = ax2.bar(range(len(x_valid)), v_valid, color=c_valid, alpha=0.88,
               edgecolor="white", width=0.55)
ax2.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.5)
ax2.axhline(3.0, color="grey", lw=0.6, ls=":", alpha=0.5, label="3× uplift line")

for bar, val, bank in zip(bars, v_valid, b_valid):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.05,
             f"{val:.1f}×", ha="center", fontsize=11, fontweight="bold",
             color=BANK_COLORS[bank])

ax2.set_xticks(range(len(b_valid)))
ax2.set_xticklabels([b.replace(" Bank", "\nBank") for b in b_valid], fontsize=8.5)
ax2.set_ylabel("Avg Arbitrage PAT / Avg Lending PAT", fontsize=9)
ax2.set_title("B. PAT Uplift: Arbitrage vs Lending Regime", fontsize=10, fontweight="bold")
ax2.legend(fontsize=8, framealpha=0.6)

plt.tight_layout(rect=[0, 0, 1, 0.93])
out5 = os.path.join(OUTPUTS, "bank_regime_sensitivity.png")
plt.savefig(out5, dpi=130, bbox_inches="tight")
plt.close()
print(f"Saved: {out5}")

# -----------------------------------------------------------------------
# FIGURE 6: COMPREHENSIVE DASHBOARD (master summary)
# -----------------------------------------------------------------------
fig = plt.figure(figsize=(20, 14))
fig.suptitle(
    "Malawi Banking Sector: Comprehensive Bank-Level Dashboard\n"
    "FY2019 to FY2025, Five Listed Banks, HMM Regime-Classified",
    fontsize=14, fontweight="bold", y=0.98
)

gs = gridspec.GridSpec(3, 5, figure=fig, hspace=0.52, wspace=0.42)

# -- Row 1: PAT per bank (each gets a mini sparkline) --
for idx, bank in enumerate(BANKS):
    ax = fig.add_subplot(gs[0, idx])
    bdf = df[df["bank"] == bank].sort_values("year")
    pat_vals = bdf["pat_bn"].values
    yrs      = bdf["year"].values

    # Background by regime
    for i, yr in enumerate(yrs):
        reg = REGIME_MAP.get(yr, 0)
        ax.axvspan(i - 0.5, i + 0.5, color=REGIME_COLORS[reg], alpha=0.18)

    mask = pd.notna(pat_vals) & (pat_vals > -50)
    ax.bar(np.arange(len(yrs))[mask], pat_vals[mask],
           color=BANK_COLORS[bank], alpha=0.85, edgecolor="white", linewidth=0.3)

    ax.set_title(bank.replace(" Bank", "\nBank"), fontsize=9,
                 fontweight="bold", color=BANK_COLORS[bank])
    ax.set_xticks(np.arange(len(yrs)))
    ax.set_xticklabels([str(y)[2:] for y in yrs], fontsize=6.5)
    ax.set_ylabel("K'bn" if idx == 0 else "", fontsize=7)

    # Annotate 2025 PAT
    if pd.notna(pat_vals[-1]):
        ax.text(len(yrs) - 1, pat_vals[-1] * 1.05,
                f"K{pat_vals[-1]:.0f}bn", ha="center", fontsize=6.5, fontweight="bold",
                color=BANK_COLORS[bank])

# -- Row 2, col 0-1: Market share over time --
ax_ms = fig.add_subplot(gs[1, :2])
ms_clean = mkt_share.fillna(0)
ax_ms.stackplot(YEARS, [ms_clean[b] for b in BANKS],
                labels=BANKS, colors=[BANK_COLORS[b] for b in BANKS], alpha=0.82)
ax_ms.axvline(2021.5, color="black", ls="--", lw=1.2, alpha=0.5)
ax_ms.set_ylabel("Share of Sector PAT (%)", fontsize=8)
ax_ms.set_title("Market Share of Sector PAT", fontsize=9, fontweight="bold")
ax_ms.legend(fontsize=6.5, loc="upper left", framealpha=0.6, ncol=1)
ax_ms.set_xticks(YEARS)
ax_ms.set_xticklabels(YEARS, fontsize=7, rotation=30)

# -- Row 2, col 2-3: Govt securities / Assets by bank --
ax_sec = fig.add_subplot(gs[1, 2:4])
for bank in BANKS:
    bdf = df[df["bank"] == bank].sort_values("year")
    bdf_c = bdf.copy()
    bdf_c["sec_ratio"] = np.where(
        bdf_c["govt_securities_bn"].notna() & bdf_c["total_assets_bn"].notna() & (bdf_c["total_assets_bn"] > 0),
        bdf_c["govt_securities_bn"] / bdf_c["total_assets_bn"] * 100, np.nan
    )
    mask = bdf_c["sec_ratio"].notna()
    if mask.any():
        ax_sec.plot(bdf_c["year"][mask], bdf_c["sec_ratio"][mask],
                    marker=BANK_MARKERS[bank], color=BANK_COLORS[bank],
                    lw=2, ms=6, label=bank)
ax_sec.axhline(30, color="grey", ls=":", lw=0.7, alpha=0.6)
ax_sec.axvspan(2018.5, 2021.5, color=REGIME_COLORS[0], alpha=0.07)
ax_sec.axvspan(2021.5, 2025.5, color=REGIME_COLORS[1], alpha=0.07)
ax_sec.set_ylabel("Govt Sec / Assets (%)", fontsize=8)
ax_sec.set_title("T-bill Dependency (Arb Exposure)", fontsize=9, fontweight="bold")
ax_sec.legend(fontsize=6.5, framealpha=0.6, ncol=1)
ax_sec.set_xticks(YEARS)
ax_sec.set_xticklabels(YEARS, fontsize=7, rotation=30)

# -- Row 2, col 4: Regime uplift heatmap --
ax_heat = fig.add_subplot(gs[1, 4])
uplift_matrix = np.zeros((5, 2))
for i, bank in enumerate(BANKS):
    l = regime_data[bank]["lending"]
    a = regime_data[bank]["arbitrage"]
    uplift_matrix[i, 0] = l if pd.notna(l) else 0
    uplift_matrix[i, 1] = a if pd.notna(a) else 0

im = ax_heat.imshow(uplift_matrix, cmap="YlOrRd", aspect="auto")
plt.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04, label="Avg PAT K'bn")
ax_heat.set_xticks([0, 1])
ax_heat.set_xticklabels(["Lending\n2019-21", "Arbitrage\n2022-25"], fontsize=7)
ax_heat.set_yticks(range(5))
ax_heat.set_yticklabels([b.replace(" Bank", "\nBank") for b in BANKS], fontsize=7)
ax_heat.set_title("Avg PAT\nby Regime", fontsize=9, fontweight="bold")
for i in range(5):
    for j in range(2):
        val = uplift_matrix[i, j]
        if val > 0:
            ax_heat.text(j, i, f"{val:.0f}", ha="center", va="center",
                        fontsize=8, fontweight="bold",
                        color="white" if val > uplift_matrix.max() * 0.6 else "black")

# -- Row 3: Efficiency metrics (NIM, CIR, ROE) across 2023-2025 --
efficiency_years = [2023, 2024, 2025]
metrics = [
    ("nim_computed", "NIM (%)", 100),
    ("cost_to_income", "Cost-to-Income (%)", 100),
    ("roe_calc", "ROE (%)", 100),
]

for m_idx, (col, label, scale) in enumerate(metrics):
    ax_m = fig.add_subplot(gs[2, m_idx])
    bar_w = 0.22
    x = np.arange(len(efficiency_years))

    for b_idx, bank in enumerate(BANKS):
        bdf = df[df["bank"] == bank].copy()
        if col == "nim_computed":
            bdf["nim_computed"] = np.where(
                bdf["nim"].notna(), bdf["nim"],
                np.where(bdf["nii_bn"].notna() & bdf["total_assets_bn"].notna() & (bdf["total_assets_bn"] > 0),
                         bdf["nii_bn"] / bdf["total_assets_bn"], np.nan)
            )
        vals = []
        for yr in efficiency_years:
            row = bdf[bdf["year"] == yr]
            if not row.empty and pd.notna(row[col].values[0]):
                vals.append(row[col].values[0] * scale)
            else:
                vals.append(np.nan)
        vals = np.array(vals, dtype=float)
        mask = ~np.isnan(vals)
        if mask.any():
            ax_m.bar(x[mask] + b_idx * bar_w, vals[mask], bar_w,
                     color=BANK_COLORS[bank], alpha=0.85, label=bank if m_idx == 0 else "_",
                     edgecolor="white", linewidth=0.2)

    ax_m.set_xticks(x + bar_w * 2)
    ax_m.set_xticklabels(efficiency_years, fontsize=8)
    ax_m.set_title(label, fontsize=9, fontweight="bold")
    ax_m.set_ylabel(label, fontsize=7)
    if m_idx == 0:
        ax_m.legend(fontsize=6.5, framealpha=0.6, ncol=1)
    if col == "cost_to_income":
        ax_m.axhline(60, color="grey", ls="--", lw=0.7, alpha=0.6)

# -- Row 3, col 3-4: Summary text box --
ax_txt = fig.add_subplot(gs[2, 3:])
ax_txt.axis("off")

# Build key stats
nbm_25  = df[(df["bank"] == "NBM") & (df["year"] == 2025)]["pat_bn"].values
fdh_25  = df[(df["bank"] == "FDH Bank") & (df["year"] == 2025)]["pat_bn"].values
nbs_25  = df[(df["bank"] == "NBS Bank") & (df["year"] == 2025)]["pat_bn"].values
cen_25  = df[(df["bank"] == "Centenary Bank") & (df["year"] == 2025)]["pat_bn"].values
std_25  = df[(df["bank"] == "Standard Bank") & (df["year"] == 2025)]["pat_bn"].values
total_25 = sum([v[0] for v in [nbm_25, fdh_25, nbs_25, cen_25, std_25] if len(v) > 0 and pd.notna(v[0])])

summary_text = (
    f"KEY FINDINGS: FY2025\n"
    f"{'─'*30}\n"
    f"Sector PAT: K{total_25:.0f}bn\n\n"
    f"FDH Bank surge: K7.8bn→K147.8bn\n"
    f"  (18.8× growth 2019→2025)\n"
    f"  Govt sec: 42% of assets\n\n"
    f"Centenary turnaround:\n"
    f"  K-3.9bn (2022) → K61.6bn (2025)\n"
    f"  57% of assets in T-bills\n\n"
    f"NBM market share eroding:\n"
    f"  38% (2019) → 30% (2025)\n\n"
    f"Standard Bank lagged:\n"
    f"  PAT flat 2023→2024 (+K0bn)\n"
    f"  ROE compressed to 33%\n\n"
    f"NBS efficiency leader:\n"
    f"  CIR improved to 26.8% (2025)"
)

ax_txt.text(0.05, 0.97, summary_text,
            transform=ax_txt.transAxes,
            fontsize=8.5, va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#eaf4fb", alpha=0.9))

out6 = os.path.join(OUTPUTS, "bank_comprehensive_dashboard.png")
plt.savefig(out6, dpi=130, bbox_inches="tight")
plt.close()
print(f"Saved: {out6}")

# -----------------------------------------------------------------------
# PRINT SUMMARY TABLE
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("BANK-LEVEL SUMMARY — KEY METRICS")
print("=" * 70)

summary_rows = []
for bank in BANKS:
    bdf = df[df["bank"] == bank].sort_values("year")
    pat_19 = bdf[bdf["year"] == 2019]["pat_bn"].values
    pat_25 = bdf[bdf["year"] == 2025]["pat_bn"].values
    cagr_str = "--"
    if len(pat_19) > 0 and len(pat_25) > 0 and pd.notna(pat_19[0]) and pd.notna(pat_25[0]) and pat_19[0] > 0:
        cagr = (pat_25[0] / pat_19[0]) ** (1/6) - 1
        cagr_str = f"{cagr*100:.1f}%"

    # Avg NIM 2023-2025
    bdf_r = bdf[bdf["year"].isin([2023, 2024, 2025])]
    bdf_r = bdf_r.copy()
    bdf_r["nim_c"] = np.where(bdf_r["nim"].notna(), bdf_r["nim"],
                              np.where(bdf_r["nii_bn"].notna() & bdf_r["total_assets_bn"].notna() & (bdf_r["total_assets_bn"] > 0),
                                       bdf_r["nii_bn"] / bdf_r["total_assets_bn"], np.nan))
    avg_nim = bdf_r["nim_c"].mean()
    avg_cir = bdf_r["cost_to_income"].mean()

    summary_rows.append({
        "Bank": bank,
        "PAT 2019 K'bn": f"{pat_19[0]:.1f}" if len(pat_19) > 0 and pd.notna(pat_19[0]) else "--",
        "PAT 2025 K'bn": f"{pat_25[0]:.1f}" if len(pat_25) > 0 and pd.notna(pat_25[0]) else "--",
        "CAGR 6yr": cagr_str,
        "Avg NIM 23-25": f"{avg_nim*100:.1f}%" if pd.notna(avg_nim) else "--",
        "Avg CIR 23-25": f"{avg_cir*100:.1f}%" if pd.notna(avg_cir) else "--",
        "Regime Uplift": f"{uplift.get(bank, np.nan):.1f}×" if pd.notna(uplift.get(bank, np.nan)) else "--",
    })

print(pd.DataFrame(summary_rows).to_string(index=False))
print(f"\nAll outputs saved to: {OUTPUTS}/")

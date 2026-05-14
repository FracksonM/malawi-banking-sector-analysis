"""
vasicek_forecast.py
--------------------
WQU MScFE 622 (Module 2) — Vasicek interest rate model
  dr = κ(θ - r)dt + σ dW

Steps:
  1. Calibrate Vasicek on RBM semi-annual policy rate history (2019-2025)
  2. Monte Carlo: 3 narrative scenarios × 1000 paths → 2026 rate distribution
  3. Map policy rate → T-bill 364d yield (OLS from observed data)
  4. Bank-level income model: NII = sec×tbill + loans×lend_rate - deps×dep_rate
  5. PAT = (NII + nonint - opex - impairment) × (1 - 0.30 tax)
  6. Produce scenario fan charts + bank PAT distribution plots

Outputs saved to outputs/:
  vasicek_calibration.png
  vasicek_scenarios.png
  forecast_bank_pat_scenarios.png
  forecast_sector_summary.png
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from scipy import stats
warnings.filterwarnings("ignore")

np.random.seed(42)

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS = os.path.join(BASE, "outputs")
os.makedirs(OUTPUTS, exist_ok=True)

BANK_COLORS = {
    "NBM":           "#1a6faf",
    "Standard Bank": "#e07b00",
    "FDH Bank":      "#2a9d4e",
    "NBS Bank":      "#c0392b",
    "Centenary Bank":"#7b5ea7",
}
BANKS = ["NBM", "Standard Bank", "FDH Bank", "NBS Bank", "Centenary Bank"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 120,
})

# -----------------------------------------------------------------------
# 1. SEMI-ANNUAL RATE DATA (from HMM script + macro_timeseries)
# -----------------------------------------------------------------------
# policy_rate (% decimal), tbill_364d (% decimal)
RATE_DATA = pd.DataFrame([
    ("2019-H1", 0.135, 0.140),
    ("2019-H2", 0.135, 0.140),
    ("2020-H1", 0.120, 0.125),
    ("2020-H2", 0.120, 0.125),
    ("2021-H1", 0.120, 0.125),
    ("2021-H2", 0.120, 0.125),
    ("2022-H1", 0.140, 0.200),
    ("2022-H2", 0.180, 0.200),
    ("2023-H1", 0.210, 0.285),
    ("2023-H2", 0.236, 0.285),
    ("2024-H1", 0.260, 0.330),
    ("2024-H2", 0.260, 0.330),
    ("2025-H1", 0.260, 0.260),
    ("2025-H2", 0.260, 0.260),
], columns=["period", "policy_rate", "tbill_364d"])

r = RATE_DATA["policy_rate"].values  # shape (14,)
t = RATE_DATA["tbill_364d"].values
DT = 0.5  # semi-annual step

# -----------------------------------------------------------------------
# 2. VASICEK CALIBRATION (OLS on discrete form)
# dr = κ(θ-r)dt + σdW  →  r_{t+1} = a + b*r_t + ε
# a = κθΔt,  b = 1 - κΔt,  σ_ε = σ√Δt
# -----------------------------------------------------------------------
r_t  = r[:-1]   # r_t
r_t1 = r[1:]    # r_{t+1}

slope, intercept, rval, pval, se = stats.linregress(r_t, r_t1)
# b = slope, a = intercept
b = slope
a = intercept
kappa = (1 - b) / DT          # mean-reversion speed
theta = a / (1 - b)           # long-run mean
eps   = r_t1 - (a + b * r_t)
sigma = np.std(eps, ddof=2) / np.sqrt(DT)   # volatility

print("=" * 65)
print("  VASICEK INTEREST RATE MODEL — CALIBRATION")
print("=" * 65)
print(f"\n  κ (mean reversion speed): {kappa:.4f}")
print(f"  θ (long-run mean rate):   {theta*100:.2f}%")
print(f"  σ (volatility):           {sigma*100:.2f}%")
print(f"  OLS R²:                   {rval**2:.4f}")
print(f"  Half-life of shock:       {np.log(2)/kappa/2:.1f} years")

# -----------------------------------------------------------------------
# 3. SCENARIO DEFINITIONS
# Three 2026 narratives based on observed 2025 T-bill compression
# -----------------------------------------------------------------------
# NOTE: Calibrated κ is negative (-0.020) — the 2019-2025 history is a
# one-directional hike cycle with no reversals, so OLS cannot identify
# mean-reversion. This is a known limitation with short non-stationary
# rate histories. For scenario generation we use DOMAIN-INFORMED κ values
# grounded in the observed 2025 T-bill compression signal:
#   91d T-bill:  16% (Dec 2025)
#   182d T-bill: 20% (Dec 2025)
#   364d T-bill: 26% (Dec 2025)
# This compression already signals the rate cycle is turning.

KAPPA_DOMAIN = 0.40   # moderate mean-reversion (half-life ~0.9 years)

SCENARIOS = {
    "Bull: Rate Cuts": {
        "color":   "#27ae60",
        "r0":      0.260,
        "theta_s": 0.160,          # RBM cuts aggressively; inflation cools to 15-16%
        "kappa_s": KAPPA_DOMAIN * 1.8,  # fast adjustment (active policy)
        "sigma_s": sigma * 0.7,
        "label":   "Policy rate → 16-18% by end-2026\n(RBM cuts as inflation cools)",
        "tbill_364d_end": 0.180,   # direct 364d T-bill target end-2026
    },
    "Base: Gradual Easing": {
        "color":   "#2980b9",
        "r0":      0.260,
        "theta_s": 0.210,          # RBM cautious; inflation sticky at 18-20%
        "kappa_s": KAPPA_DOMAIN,
        "sigma_s": sigma,
        "label":   "Policy rate → 20-22% by end-2026\n(Cautious RBM; inflation sticky)",
        "tbill_364d_end": 0.220,
    },
    "Bear: Higher for Longer": {
        "color":   "#e74c3c",
        "r0":      0.260,
        "theta_s": 0.265,          # Inflation resurges; FX pressure; rate holds
        "kappa_s": KAPPA_DOMAIN * 0.3,
        "sigma_s": sigma * 1.4,
        "label":   "Policy rate stays 24-26% through 2026\n(Inflation resurge / FX pressure)",
        "tbill_364d_end": 0.260,
    },
}

N_PATHS = 2000
N_STEPS = 4    # 4 quarterly steps in 2026 (Q1, Q2, Q3, Q4)
DT_Q    = 0.25

scenario_paths = {}
for name, sc in SCENARIOS.items():
    paths = np.zeros((N_PATHS, N_STEPS + 1))
    paths[:, 0] = sc["r0"]
    for t_step in range(N_STEPS):
        dW = np.random.normal(0, np.sqrt(DT_Q), N_PATHS)
        dr = sc["kappa_s"] * (sc["theta_s"] - paths[:, t_step]) * DT_Q \
             + sc["sigma_s"] * dW
        paths[:, t_step + 1] = np.clip(paths[:, t_step] + dr, 0.05, 0.45)
    scenario_paths[name] = paths

# T-bill 364d from policy rate: OLS regression on historical data
# tbill ≈ α + β × policy_rate
tb_slope, tb_int, tb_r, _, _ = stats.linregress(
    RATE_DATA["policy_rate"].values,
    RATE_DATA["tbill_364d"].values
)
print(f"\n  T-bill 364d OLS: tbill = {tb_int*100:.2f}% + {tb_slope:.3f} × policy_rate")
print(f"  R²: {tb_r**2:.4f}")

def policy_to_tbill(r_policy):
    """Historical OLS mapping — used for calibration chart only."""
    return np.clip(tb_int + tb_slope * r_policy, 0.05, 0.45)

def scenario_tbill(r_policy, sc_name):
    """
    Scenario-aware T-bill mapping.
    Interpolates from 2025 actual (26%) to scenario end-2026 target
    based on how far rates have moved from starting 26%.
    """
    r_start = 0.260
    tbill_start = 0.260   # 2025 actual 364d T-bill
    tbill_end   = SCENARIOS[sc_name]["tbill_364d_end"]
    # Linear interpolation: as policy rate moves to theta, tbill moves to target
    frac = np.clip((r_start - r_policy) / max(r_start - SCENARIOS[sc_name]["theta_s"], 0.01), 0, 1)
    return np.clip(tbill_start + frac * (tbill_end - tbill_start), 0.05, 0.45)

# End-of-2026 rate distributions
print("\n  End-2026 Policy Rate Distribution:")
for name, paths in scenario_paths.items():
    end_rates = paths[:, -1]
    p5, p50, p95 = np.percentile(end_rates, [5, 50, 95])
    print(f"  {name:32s}  p5={p5*100:.1f}%  median={p50*100:.1f}%  p95={p95*100:.1f}%")

# -----------------------------------------------------------------------
# FIGURE 1: VASICEK CALIBRATION
# -----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Vasicek Model Calibration: RBM Policy Rate",
             fontsize=12, fontweight="bold")

# Left: fitted vs actual
ax = axes[0]
ax.plot(range(len(r)), r * 100, "o-", color="#2c3e50", lw=2, ms=7, label="Observed policy rate")
r_fitted = np.array([a + b * r[i] for i in range(len(r) - 1)])
ax.plot(range(1, len(r)), r_fitted * 100, "s--", color="#e74c3c", lw=1.5, ms=5,
        label=f"Vasicek fitted (R²={rval**2:.3f})")
ax.set_xticks(range(len(r)))
ax.set_xticklabels(RATE_DATA["period"], rotation=45, ha="right", fontsize=7)
ax.set_ylabel("Policy Rate (%)", fontsize=9)
ax.set_title(f"Fitted vs Actual\nκ={kappa:.3f}  θ={theta*100:.1f}%  σ={sigma*100:.2f}%",
             fontsize=9, fontweight="bold")
ax.legend(fontsize=8)

# Right: OLS scatter
ax2 = axes[1]
ax2.scatter(r_t * 100, r_t1 * 100, color="#2980b9", s=60, zorder=5, label="Observed pairs")
r_line = np.linspace(r_t.min(), r_t.max(), 100)
ax2.plot(r_line * 100, (a + b * r_line) * 100, color="#e74c3c", lw=2, label="OLS fit")
ax2.axline((theta * 100, theta * 100), slope=1, ls=":", color="grey", lw=1, alpha=0.6,
           label="45° line (no change)")
ax2.set_xlabel("r(t): Policy Rate (%)", fontsize=9)
ax2.set_ylabel("r(t+1): Policy Rate (%)", fontsize=9)
ax2.set_title("OLS Regression: r(t+1) = a + b·r(t)", fontsize=9, fontweight="bold")
ax2.legend(fontsize=8)

plt.tight_layout()
out1 = os.path.join(OUTPUTS, "vasicek_calibration.png")
plt.savefig(out1, dpi=130, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out1}")

# -----------------------------------------------------------------------
# FIGURE 2: SCENARIO FAN CHARTS
# -----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Vasicek Monte Carlo: 2026 Interest Rate Scenarios\n"
             "2,000 paths per scenario, Policy Rate and T-bill 364d",
             fontsize=12, fontweight="bold")

quarter_labels = ["2025-H2", "Q1-26", "Q2-26", "Q3-26", "Q4-26"]

for ax_idx, (ylab, transform) in enumerate([
        ("Policy Rate (%)", lambda x: x * 100),
        ("T-bill 364d (%)", lambda x: x * 100)]):

    ax = axes[ax_idx]

    # Historical line
    hist_r = RATE_DATA["policy_rate"].values if ax_idx == 0 else RATE_DATA["tbill_364d"].values
    x_hist = np.linspace(-len(hist_r) + 1, 0, len(hist_r))
    ax.plot(x_hist, hist_r * 100, "o-", color="#2c3e50", lw=2, ms=4,
            label="Historical", zorder=5)

    for name, sc in SCENARIOS.items():
        paths = scenario_paths[name]
        if ax_idx == 1:
            # Use scenario-aware T-bill: interpolate from 26% to scenario end target
            tbill_start = 0.260
            tbill_end   = sc["tbill_364d_end"]
            r0          = sc["r0"]
            theta_s     = sc["theta_s"]
            frac_paths  = np.clip((r0 - paths) / max(r0 - theta_s, 0.01), 0, 1)
            paths_plot  = (tbill_start + frac_paths * (tbill_end - tbill_start)) * 100
        else:
            paths_plot = paths * 100

        x_fwd = np.arange(0, N_STEPS + 1)
        p5  = np.percentile(paths_plot, 5, axis=0)
        p25 = np.percentile(paths_plot, 25, axis=0)
        p50 = np.percentile(paths_plot, 50, axis=0)
        p75 = np.percentile(paths_plot, 75, axis=0)
        p95 = np.percentile(paths_plot, 95, axis=0)

        ax.fill_between(x_fwd, p5, p95, color=sc["color"], alpha=0.12)
        ax.fill_between(x_fwd, p25, p75, color=sc["color"], alpha=0.20)
        ax.plot(x_fwd, p50, color=sc["color"], lw=2.5, label=name.split(":")[0])

        # Annotate median end-2026
        ax.annotate(f"{p50[-1]:.1f}%",
                    xy=(N_STEPS, p50[-1]),
                    xytext=(N_STEPS + 0.1, p50[-1]),
                    color=sc["color"], fontsize=8.5, fontweight="bold",
                    va="center")

    ax.axvline(0, color="black", ls="--", lw=0.8, alpha=0.5)
    ax.set_xticks(list(range(-len(hist_r) + 1, N_STEPS + 1, 2)))
    ax.set_xticklabels(
        [RATE_DATA["period"].iloc[i] for i in range(0, len(hist_r), 2)] + quarter_labels[1::2],
        rotation=45, ha="right", fontsize=7
    )
    ax.set_ylabel(ylab, fontsize=9)
    ax.set_title(ylab, fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.5, framealpha=0.6)

plt.tight_layout()
out2 = os.path.join(OUTPUTS, "vasicek_scenarios.png")
plt.savefig(out2, dpi=130, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")

# -----------------------------------------------------------------------
# 4. BANK-LEVEL 2026 PAT FORECASTING
# Income model per bank:
#   Interest income  = sec × tbill_rate + loans × lend_rate
#   Interest expense = deposits × deposit_rate
#   NII  = int_income - int_expense
#   Total income = NII + non_int_income (fee income)
#   PAT  = (Total_income × (1 - CIR) - impairment) × (1 - tax=0.30)
#
# Base year: FY2025 balance sheet
# Asset growth: bank-specific (derived from 2024→2025 growth rate, moderated)
# Lending rate = policy_rate + spread (spread calibrated from 2025 NIM data)
# Deposit rate = policy_rate × 0.55 (historical deposit beta)
# -----------------------------------------------------------------------
BANK_2025 = {
    "NBM": {
        "assets": 2494.8, "loans": 614.6, "govt_sec": 836.3,
        "deposits": 1908.5, "equity": 413.6,
        "nii": 294.1, "non_int": 508.6 - 294.1,
        "opex": 167.6, "impair": 21.4, "cir": 0.3295,
        "asset_growth_base": 0.25,    # 2024→2025 was +44%, moderate to 25%
        "lend_spread": 0.125,         # lending rate = policy + 12.5%
        "sec_ratio": 836.3 / 2494.8,
        "loan_ratio": 614.6 / 2494.8,
    },
    "Standard Bank": {
        "assets": 1937.3, "loans": 496.2, "govt_sec": 642.8,
        "deposits": 1320.2, "equity": 348.7,
        "nii": 259.1, "non_int": 352.8 - 259.1,
        "opex": 124.8, "impair": 23.1, "cir": 0.3539,
        "asset_growth_base": 0.18,
        "lend_spread": 0.130,
        "sec_ratio": 642.8 / 1937.3,
        "loan_ratio": 496.2 / 1937.3,
    },
    "FDH Bank": {
        "assets": 1635.5, "loans": 349.2, "govt_sec": 685.8,
        "deposits": 1125.0, "equity": 249.1,
        "nii": 256.6, "non_int": 333.4 - 256.6,
        "opex": 79.3, "impair": 6.6, "cir": 0.2380,
        "asset_growth_base": 0.30,    # FDH growing fastest
        "lend_spread": 0.155,
        "sec_ratio": 685.8 / 1635.5,
        "loan_ratio": 349.2 / 1635.5,
    },
    "NBS Bank": {
        "assets": 1539.0, "loans": 349.9, "govt_sec": 769.0,
        "deposits": 1040.0, "equity": 221.3,
        "nii": 307.7, "non_int": 418.8 - 307.7,
        "opex": 112.2, "impair": 38.4, "cir": 0.2680,
        "asset_growth_base": 0.20,
        "lend_spread": 0.165,
        "sec_ratio": 769.0 / 1539.0,
        "loan_ratio": 349.9 / 1539.0,
    },
    "Centenary Bank": {
        "assets": 245.5, "loans": 56.8, "govt_sec": 141.2,
        "deposits": 209.7, "equity": 25.7,
        "nii": 26.4, "non_int": 51.2 - 26.4,
        "opex": 29.4, "impair": 14.8, "cir": 0.5741,
        "asset_growth_base": 0.45,    # fast growing from small base
        "lend_spread": 0.140,
        "sec_ratio": 141.2 / 245.5,
        "loan_ratio": 56.8 / 245.5,
    },
}

TAX_RATE    = 0.30
DEP_BETA    = 0.55     # deposit rate = policy_rate × 0.55
IMPAIR_BETA = 0.015    # impairment ≈ 1.5% of loans (credit risk)

def project_bank_pat(bank_name, policy_rate_end, scenario_name):
    """
    Project FY2026 PAT for a bank given an end-2026 policy rate.
    Uses average of starting rate (26%) and end rate.
    T-bill rate is scenario-aware (not from broken OLS regression).
    """
    b = BANK_2025[bank_name]

    # Average policy rate over 2026
    avg_policy = (0.260 + policy_rate_end) / 2

    # Scenario-aware average T-bill 364d
    tbill_start = 0.260
    tbill_end   = SCENARIOS[scenario_name]["tbill_364d_end"]
    avg_tbill   = (tbill_start + tbill_end) / 2

    # Asset growth
    growth_adj   = 0.90 if "Bull" in scenario_name else (1.05 if "Bear" in scenario_name else 1.0)
    asset_growth = b["asset_growth_base"] * growth_adj
    new_assets   = b["assets"] * (1 + asset_growth)

    # Balance sheet composition shifts
    if "Bull" in scenario_name:
        # Banks rotate out of shrinking-yield T-bills back into lending
        sec_ratio  = max(b["sec_ratio"] - 0.06, 0.15)
        loan_ratio = min(b["loan_ratio"] + 0.05, 0.60)
    elif "Bear" in scenario_name:
        # High rates: banks park more in T-bills, credit demand weak
        sec_ratio  = min(b["sec_ratio"] + 0.02, 0.65)
        loan_ratio = b["loan_ratio"]
    else:
        sec_ratio  = b["sec_ratio"]
        loan_ratio = b["loan_ratio"]

    new_sec   = new_assets * sec_ratio
    new_loans = new_assets * loan_ratio
    new_deps  = new_assets * (b["deposits"] / b["assets"])

    # Interest rates
    lend_rate = avg_policy + b["lend_spread"]
    dep_rate  = avg_policy * DEP_BETA

    # Income model
    int_income  = new_sec * avg_tbill + new_loans * lend_rate
    int_expense = new_deps * dep_rate
    nii         = int_income - int_expense

    # Non-interest income (fees, forex trading, commissions) — grows with asset base
    # Use NIM-based anchor: non_int ≈ historical ratio of NII
    non_int_ratio = b["non_int"] / max(b["nii"], 1)   # ratio to NII
    non_int_inc   = nii * non_int_ratio * 1.05

    total_income = nii + non_int_inc

    # Operating expenses
    cir_adj = -0.025 if "Bull" in scenario_name else (+0.02 if "Bear" in scenario_name else -0.01)
    new_cir = np.clip(b["cir"] + cir_adj, 0.20, 0.80)
    opex    = total_income * new_cir

    # Impairment
    impair_mult = 0.9 if "Bull" in scenario_name else (1.8 if "Bear" in scenario_name else 1.1)
    impairment  = new_loans * IMPAIR_BETA * impair_mult

    pbt = total_income - opex - impairment
    pat = max(pbt * (1 - TAX_RATE), -new_assets * 0.02)
    return pat, nii, total_income, new_assets

# -----------------------------------------------------------------------
# Run Monte Carlo: for each bank, sample N end-2026 policy rates per scenario
# -----------------------------------------------------------------------
N_MC = 1000
forecast_results = {}

print("\n" + "=" * 65)
print("2026 BANK PAT FORECAST — MONTE CARLO RESULTS")
print("=" * 65)

for scenario_name, sc in SCENARIOS.items():
    end_rates = scenario_paths[scenario_name][:N_MC, -1]
    forecast_results[scenario_name] = {}

    for bank in BANKS:
        pats = np.array([
            project_bank_pat(bank, r_end, scenario_name)[0]
            for r_end in end_rates
        ])
        forecast_results[scenario_name][bank] = pats

    print(f"\n  {scenario_name}")
    sector_mc = sum(forecast_results[scenario_name][b] for b in BANKS)
    for bank in BANKS:
        p = forecast_results[scenario_name][bank]
        print(f"    {bank:20s}  p10={np.percentile(p,10):.0f}  "
              f"median={np.median(p):.0f}  p90={np.percentile(p,90):.0f}  K'bn")
    print(f"    {'SECTOR TOTAL':20s}  p10={np.percentile(sector_mc,10):.0f}  "
          f"median={np.median(sector_mc):.0f}  p90={np.percentile(sector_mc,90):.0f}  K'bn")

# -----------------------------------------------------------------------
# FIGURE 3: BANK PAT DISTRIBUTIONS BY SCENARIO
# -----------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("2026 PAT Forecast: Bank-Level Monte Carlo Distributions\n"
             "1,000 paths per scenario, Vasicek interest rate model",
             fontsize=12, fontweight="bold")

for idx, bank in enumerate(BANKS):
    ax = axes[idx // 3, idx % 3]
    actual_2025 = BANK_2025[bank]["assets"]  # just for reference

    for name, sc in SCENARIOS.items():
        pats = forecast_results[name][bank]
        ax.hist(pats, bins=40, color=sc["color"], alpha=0.45,
                label=f"{name.split(' — ')[0]} (median K{np.median(pats):.0f}bn)")
        ax.axvline(np.median(pats), color=sc["color"], lw=2, ls="--")

    # 2025 actual
    pat_2025 = {
        "NBM": 133.6, "Standard Bank": 56.8, "FDH Bank": 147.8,
        "NBS Bank": 53.0, "Centenary Bank": 61.6
    }[bank]
    ax.axvline(pat_2025, color="black", lw=2, label=f"FY2025 actual K{pat_2025:.0f}bn")

    ax.set_title(bank, fontsize=10, fontweight="bold", color=BANK_COLORS[bank])
    ax.set_xlabel("PAT (K'bn)", fontsize=8)
    ax.set_ylabel("Frequency", fontsize=8)
    ax.legend(fontsize=7, framealpha=0.6)

# Sector total in 6th panel
ax6 = axes[1, 2]
for name, sc in SCENARIOS.items():
    sector_mc = sum(forecast_results[name][b] for b in BANKS)
    ax6.hist(sector_mc, bins=40, color=sc["color"], alpha=0.45,
             label=f"{name.split(' — ')[0]} (K{np.median(sector_mc):.0f}bn)")
    ax6.axvline(np.median(sector_mc), color=sc["color"], lw=2, ls="--")
ax6.axvline(452.8, color="black", lw=2, label="FY2025 sector K452.8bn")
ax6.set_title("SECTOR TOTAL", fontsize=10, fontweight="bold")
ax6.set_xlabel("Sector PAT (K'bn)", fontsize=8)
ax6.legend(fontsize=7, framealpha=0.6)

plt.tight_layout(rect=[0, 0, 1, 0.94])
out3 = os.path.join(OUTPUTS, "forecast_bank_pat_scenarios.png")
plt.savefig(out3, dpi=130, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out3}")

# -----------------------------------------------------------------------
# FIGURE 4: SECTOR SUMMARY + COMPARISON TABLE
# -----------------------------------------------------------------------
fig = plt.figure(figsize=(16, 10))
fig.suptitle("Malawi Banking Sector: 2026 PAT Forecast Summary\n"
             "HMM Regime, Vasicek Rate Paths, Bank Income Model",
             fontsize=13, fontweight="bold")

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

# Panel A: Sector median PAT by scenario (bar with CI)
ax_a = fig.add_subplot(gs[0, :2])
scenario_names = list(SCENARIOS.keys())
sc_short = ["Bull\n(Rate Cuts)", "Base\n(Gradual Ease)", "Bear\n(Hold)"]
sc_colors = [SCENARIOS[n]["color"] for n in scenario_names]
x_pos = np.arange(len(scenario_names))

for idx, (name, sc) in enumerate(SCENARIOS.items()):
    sector_mc = sum(forecast_results[name][b] for b in BANKS)
    p10, p50, p90 = np.percentile(sector_mc, [10, 50, 90])
    ax_a.bar(idx, p50, color=sc["color"], alpha=0.85, width=0.5)
    ax_a.errorbar(idx, p50, yerr=[[p50 - p10], [p90 - p50]],
                  fmt="none", color="black", capsize=6, lw=2)
    ax_a.text(idx, p90 + 5, f"K{p50:.0f}bn\n[K{p10:.0f}-K{p90:.0f}]",
              ha="center", fontsize=9, fontweight="bold", color=sc["color"])

ax_a.axhline(452.8, color="black", ls="--", lw=1.5, label="FY2025 actual K452.8bn")
ax_a.set_xticks(x_pos)
ax_a.set_xticklabels(sc_short, fontsize=10)
ax_a.set_ylabel("Sector PAT (K'bn)", fontsize=9)
ax_a.set_title("A. 2026 Sector PAT Forecast by Scenario\n(bars=median, error=p10-p90)",
               fontsize=10, fontweight="bold")
ax_a.legend(fontsize=9, framealpha=0.6)

# Panel B: Bank median PAT comparison across scenarios
ax_b = fig.add_subplot(gs[0, 2])
bar_w = 0.22
x = np.arange(len(BANKS))

for sc_idx, (name, sc) in enumerate(SCENARIOS.items()):
    medians = [np.median(forecast_results[name][b]) for b in BANKS]
    ax_b.bar(x + sc_idx * bar_w, medians, bar_w, color=sc["color"],
             alpha=0.85, label=name.split(":")[0])

ax_b.set_xticks(x + bar_w)
ax_b.set_xticklabels([b.replace(" Bank", "\nBank") for b in BANKS], fontsize=7.5)
ax_b.set_ylabel("Median PAT (K'bn)", fontsize=8)
ax_b.set_title("B. Median 2026 PAT by Bank", fontsize=10, fontweight="bold")
ax_b.legend(fontsize=7.5, framealpha=0.6)

# Panel C: PAT sensitivity (Bull vs Bear spread)
ax_c = fig.add_subplot(gs[1, :2])
for bank in BANKS:
    bull_pats  = forecast_results["Bull: Rate Cuts"][bank]
    bear_pats  = forecast_results["Bear: Higher for Longer"][bank]
    base_pats  = forecast_results["Base: Gradual Easing"][bank]

    ax_c.scatter([bank] * 3,
                 [np.median(bull_pats), np.median(base_pats), np.median(bear_pats)],
                 c=[SCENARIOS["Bull: Rate Cuts"]["color"],
                    SCENARIOS["Base: Gradual Easing"]["color"],
                    SCENARIOS["Bear: Higher for Longer"]["color"]],
                 s=100, zorder=5)
    ax_c.plot([bank, bank, bank],
              [np.median(bull_pats), np.median(base_pats), np.median(bear_pats)],
              color=BANK_COLORS[bank], lw=2, alpha=0.5)

ax_c.set_ylabel("Median PAT (K'bn)", fontsize=9)
ax_c.set_title("C. PAT Sensitivity Range: Bull vs Base vs Bear by Bank", fontsize=10, fontweight="bold")

# Add 2025 actuals as X markers
actuals_2025 = {"NBM": 133.6, "Standard Bank": 56.8, "FDH Bank": 147.8,
                "NBS Bank": 53.0, "Centenary Bank": 61.6}
for bank, val in actuals_2025.items():
    ax_c.scatter(bank, val, marker="X", color="black", s=120, zorder=6)

bull_p = mpatches.Patch(color=SCENARIOS["Bull: Rate Cuts"]["color"], label="Bull")
base_p = mpatches.Patch(color=SCENARIOS["Base: Gradual Easing"]["color"], label="Base")
bear_p = mpatches.Patch(color=SCENARIOS["Bear: Higher for Longer"]["color"], label="Bear")
act_p  = plt.scatter([], [], marker="X", color="black", s=80, label="FY2025 actual")
ax_c.legend(handles=[bull_p, base_p, bear_p, act_p], fontsize=8, framealpha=0.6)

# Panel D: Summary table
ax_d = fig.add_subplot(gs[1, 2])
ax_d.axis("off")

# Build table text
lines = ["2026 PAT FORECAST (K'bn)", "─" * 34]
lines.append(f"{'Bank':16s} {'Bull':>6} {'Base':>6} {'Bear':>6}")
lines.append("─" * 34)
sector_row = {"Bull: Rate Cuts": 0, "Base: Gradual Easing": 0, "Bear: Higher for Longer": 0}

for bank in BANKS:
    bull_m = np.median(forecast_results["Bull: Rate Cuts"][bank])
    base_m = np.median(forecast_results["Base: Gradual Easing"][bank])
    bear_m = np.median(forecast_results["Bear: Higher for Longer"][bank])
    short  = bank.replace(" Bank", "").replace("Standard", "Std")
    lines.append(f"{short:16s} {bull_m:6.0f} {base_m:6.0f} {bear_m:6.0f}")
    sector_row["Bull: Rate Cuts"]          += bull_m
    sector_row["Base: Gradual Easing"]     += base_m
    sector_row["Bear: Higher for Longer"]  += bear_m

lines.append("─" * 34)
lines.append(f"{'SECTOR':16s} {sector_row['Bull: Rate Cuts']:6.0f} "
             f"{sector_row['Base: Gradual Easing']:6.0f} "
             f"{sector_row['Bear: Higher for Longer']:6.0f}")
lines.append(f"{'FY2025 actual':16s} {'452.8':>6} {'452.8':>6} {'452.8':>6}")
lines.append("─" * 34)
lines.append("")
lines.append("Key risk: T-bill compression")
lines.append("FDH & Centenary most exposed")
lines.append("(42-57% assets in govt sec)")

ax_d.text(0.05, 0.97, "\n".join(lines),
          transform=ax_d.transAxes, fontsize=8, va="top",
          fontfamily="monospace",
          bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", alpha=0.9))

out4 = os.path.join(OUTPUTS, "forecast_sector_summary.png")
plt.savefig(out4, dpi=130, bbox_inches="tight")
plt.close()
print(f"Saved: {out4}")

# -----------------------------------------------------------------------
# PRINT FINAL NUMBERS FOR REPORT
# -----------------------------------------------------------------------
print("\n" + "=" * 65)
print("2026 FORECAST SUMMARY TABLE (median PAT, K'bn)")
print("=" * 65)
print(f"\n{'Bank':20s}  {'2025 Act':>9}  {'Bull':>8}  {'Base':>8}  {'Bear':>8}")
print("-" * 65)
actuals = {"NBM": 133.6, "Standard Bank": 56.8, "FDH Bank": 147.8,
           "NBS Bank": 53.0, "Centenary Bank": 61.6}
sector_totals = {"Bull": 0, "Base": 0, "Bear": 0}
for bank in BANKS:
    bull_m = np.median(forecast_results["Bull: Rate Cuts"][bank])
    base_m = np.median(forecast_results["Base: Gradual Easing"][bank])
    bear_m = np.median(forecast_results["Bear: Higher for Longer"][bank])
    print(f"{bank:20s}  {actuals[bank]:9.1f}  {bull_m:8.1f}  {base_m:8.1f}  {bear_m:8.1f}")
    sector_totals["Bull"] += bull_m
    sector_totals["Base"] += base_m
    sector_totals["Bear"] += bear_m
print("-" * 65)
print(f"{'SECTOR TOTAL':20s}  {'452.8':>9}  "
      f"{sector_totals['Bull']:8.1f}  {sector_totals['Base']:8.1f}  {sector_totals['Bear']:8.1f}")
print(f"\nBase scenario YoY: {(sector_totals['Base']/452.8 - 1)*100:+.1f}%")
print(f"Bull scenario YoY: {(sector_totals['Bull']/452.8 - 1)*100:+.1f}%")
print(f"Bear scenario YoY: {(sector_totals['Bear']/452.8 - 1)*100:+.1f}%")
print(f"\nAll outputs saved to: {OUTPUTS}/")

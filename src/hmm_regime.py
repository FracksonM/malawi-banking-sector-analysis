"""
hmm_regime.py
-------------
Hidden Markov Model regime-shift detection for Malawi's banking sector.

WQU MScFE 622 approach (Module 4, Lessons 3-4):
  - Gaussian HMM with 2 hidden states (lending regime vs arbitrage regime)
  - Baum-Welch (EM) algorithm for parameter estimation
  - Viterbi algorithm for most-likely state sequence
  - Forward-backward for smoothed state probabilities

Data: semi-annual (H1/H2) observations 2019-2025
  - 14 time points = much better conditioning than 7 annual points
  - Source: RBM Financial Stability Reports (Dec 2020, Dec 2021, Dec 2022,
            Dec 2023, Dec 2024, Dec 2025) + macro_timeseries.csv

Features (3D Gaussian emissions):
  [0] policy_rate_pct  : RBM monetary policy rate (percent)
  [1] sector_roa_pct   : banking sector return on assets (percent)
  [2] tbill_364d_pct   : 364-day T-bill yield (percent) - arbitrage anchor

Outputs saved to: outputs/
  hmm_regime_probabilities.png
  hmm_feature_distributions.png
  hmm_transition_and_emissions.png
  hmm_pat_with_regimes.png
  hmm_summary_dashboard.png
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
from hmmlearn.hmm import GaussianHMM
from scipy.stats import multivariate_normal

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------
BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS = os.path.join(BASE, "outputs")
os.makedirs(OUTPUTS, exist_ok=True)

# -----------------------------------------------------------------------
# Style constants
# -----------------------------------------------------------------------
REGIME_COLORS  = {0: "#2ecc71", 1: "#e74c3c"}   # green=lending, red=arbitrage
REGIME_LABELS  = {0: "Lending Regime", 1: "Arbitrage Regime"}
REGIME_ALPHA   = 0.25
BANK_COLORS    = {
    "NBM":           "#1a6faf",
    "Standard Bank": "#e07b00",
    "FDH Bank":      "#2a9d4e",
    "NBS Bank":      "#c0392b",
    "Centenary Bank":"#7b5ea7",
}
plt.rcParams.update({
    "font.family":     "DejaVu Sans",
    "font.size":       10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi":      120,
})

# -----------------------------------------------------------------------
# SEMI-ANNUAL DATA
# Compiled from RBM Financial Stability Reports (Dec issues)
# FSR Dec 2020 Table 2.2, FSR Dec 2022 Tables 4-5, FSR Dec 2023-2025 Table 1
# -----------------------------------------------------------------------
# Columns: period, policy_rate_pct, sector_roa_pct, sector_roe_pct,
#          tbill_364d_pct, sector_half_year_pat_bn
SEMI_ANNUAL = [
    # period       pol_r   roa    roe   t364  h_pat_bn
    ("2019-H1",   13.5,   2.8,  21.2,  14.0,  29.5),
    ("2019-H2",   13.5,   2.7,  20.5,  14.0,  31.8),  # H2 = 61.3 - 29.5
    ("2020-H1",   12.0,   3.2,  23.6,  12.5,  38.4),
    ("2020-H2",   12.0,   3.1,  23.3,  12.5,  42.6),  # H2 = 81.0 - 38.4
    ("2021-H1",   12.0,   3.4,  25.7,  12.5,  48.5),
    ("2021-H2",   12.0,   3.4,  26.0,  12.5,  60.3),  # H2 = 108.8 - 48.5
    ("2022-H1",   14.0,   3.5,  28.2,  20.0,  68.6),  # rate rising H1 2022
    ("2022-H2",   18.0,   4.1,  33.3,  20.0,  99.5),  # H2 = 168.1 - 68.6
    ("2023-H1",   21.0,   5.4,  None,  28.5,  None),
    ("2023-H2",   23.6,   5.1,  None,  28.5,  None),
    ("2024-H1",   26.0,   5.9,  None,  33.0,  None),
    ("2024-H2",   26.0,   5.6,  None,  33.0,  None),
    ("2025-H1",   26.0,   7.7,  None,  26.0,  None),
    ("2025-H2",   26.0,   8.0,  None,  26.0,  None),
]

cols = ["period", "policy_rate_pct", "sector_roa_pct", "sector_roe_pct",
        "tbill_364d_pct", "half_year_pat_bn"]
sa = pd.DataFrame(SEMI_ANNUAL, columns=cols)
sa["t"]  = np.arange(len(sa))          # integer time index
sa["year"] = sa["period"].str[:4].astype(int)
sa["half"] = sa["period"].str[-1]

# Compute arbitrage premium: T-bill 364d minus deposit cost proxy
# Deposit cost proxy = policy_rate * 0.55 (banks historically paid ~55% of policy rate)
sa["deposit_cost_pct"]     = sa["policy_rate_pct"] * 0.55
sa["arbitrage_premium_pct"] = sa["tbill_364d_pct"] - sa["deposit_cost_pct"]

# -----------------------------------------------------------------------
# Annual bank PAT for regime overlay (verified from PDF extractions)
# -----------------------------------------------------------------------
SECTOR_PAT_ANNUAL = {
    2019: 45.3,   # NBM + Std + FDH + NBS (Centenary: no data)
    2020: 67.6,
    2021: 78.3,
    2022: 123.1,
    2023: 190.0,
    2024: 237.4,
    2025: 452.8,
}

# -----------------------------------------------------------------------
# FEATURE MATRIX for HMM
# X = [policy_rate_pct, sector_roa_pct, tbill_364d_pct]
# -----------------------------------------------------------------------
feature_cols = ["policy_rate_pct", "sector_roa_pct", "tbill_364d_pct"]
X = sa[feature_cols].values.astype(float)   # shape (14, 3)
n_obs = X.shape[0]

print("=" * 65)
print("  MALAWI BANKING SECTOR - HMM REGIME-SHIFT MODEL")
print("  WQU MScFE 622 - Gaussian HMM + Baum-Welch + Viterbi")
print("=" * 65)
print(f"\nObservations: {n_obs} semi-annual periods (2019-H1 to 2025-H2)")
print(f"Features:     {feature_cols}")
print(f"\nRaw feature summary:")
print(pd.DataFrame(X, columns=feature_cols, index=sa["period"].values).round(1).to_string())

# -----------------------------------------------------------------------
# MODEL INITIALISATION - informed by domain knowledge
# State 0 = Lending Regime  (low rates, low ROA)
# State 1 = Arbitrage Regime (high rates, high ROA)
# -----------------------------------------------------------------------
# Transition matrix: regimes are persistent (sticky), occasional switches
A_init = np.array([[0.85, 0.15],   # lending -> stays lending 85%, switches 15%
                   [0.10, 0.90]])   # arbitrage -> stays arbitrage 90%

# Initial distribution: start in lending regime (2019 was clearly lending)
pi_init = np.array([1.0, 0.0])

# Emission means - domain-informed starting point
# pol_rate%  roa%   t364d%
means_init = np.array([
    [12.5, 3.0, 12.5],   # state 0: lending regime (low rates)
    [22.0, 5.5, 28.0],   # state 1: arbitrage regime (high rates)
])

# Diagonal covariances (independence across features - WQU 622 approach)
covs_init = np.array([
    np.diag([2.0**2, 0.4**2, 2.0**2]),   # lending regime variance
    np.diag([3.5**2, 1.5**2, 5.0**2]),   # arbitrage regime variance
])

# -----------------------------------------------------------------------
# FIT GAUSSIAN HMM WITH EM (BAUM-WELCH)
# WQU 622 M4 L3: the EM algorithm iterates E-step (forward-backward)
# and M-step (update A, pi, means, covariances) until convergence.
# -----------------------------------------------------------------------
model = GaussianHMM(
    n_components    = 2,
    covariance_type = "full",
    n_iter          = 2000,
    tol             = 1e-6,
    random_state    = 42,
    init_params     = "",    # we supply our own initialization
    params          = "stmc",  # estimate: startprob, transmat, means, covariances
)
model.startprob_ = pi_init
model.transmat_  = A_init
model.means_     = means_init
model.covars_    = covs_init

model.fit(X)

log_likelihood = model.score(X)
print(f"\nEM converged. Log-likelihood: {log_likelihood:.4f}")
print(f"AIC: {-2*log_likelihood + 2*2*(3+3+9):.2f}")   # rough AIC

# -----------------------------------------------------------------------
# VITERBI DECODE - most probable state sequence
# WQU 622 M4 L4: Viterbi finds argmax P(S_1..T | X_1..T, theta)
# -----------------------------------------------------------------------
viterbi_states = model.predict(X)

# -----------------------------------------------------------------------
# FORWARD-BACKWARD - smoothed state probabilities
# gamma_t(i) = P(S_t = i | X_1..T, theta)
# -----------------------------------------------------------------------
smoothed_probs = model.predict_proba(X)   # shape (T, 2)

# Relabel states so state 0 = lending, state 1 = arbitrage
# (check: lending regime should have lower mean policy rate)
if model.means_[0, 0] > model.means_[1, 0]:
    # states are flipped - relabel
    viterbi_states = 1 - viterbi_states
    smoothed_probs = smoothed_probs[:, ::-1]
    model.means_       = model.means_[[1, 0], :]
    model.covars_      = model.covars_[[1, 0], :, :]
    model.transmat_    = model.transmat_[[1, 0], :][:, [1, 0]]
    model.startprob_   = model.startprob_[[1, 0]]
    print("States relabelled: state 0 = Lending, state 1 = Arbitrage")

sa["regime_viterbi"]      = viterbi_states
sa["prob_lending"]         = smoothed_probs[:, 0]
sa["prob_arbitrage"]       = smoothed_probs[:, 1]

print("\nViterbi state sequence:")
for _, row in sa.iterrows():
    label = REGIME_LABELS[int(row["regime_viterbi"])]
    marker = "***" if row["regime_viterbi"] == 1 else "   "
    print(f"  {row['period']}  {marker} {label:22s}  "
          f"P(arb)={row['prob_arbitrage']:.3f}")

# -----------------------------------------------------------------------
# PRINT LEARNED PARAMETERS
# -----------------------------------------------------------------------
print("\n" + "-" * 65)
print("LEARNED HMM PARAMETERS")
print("-" * 65)
print("\nTransition Matrix A:")
print("          -> Lending  -> Arbitrage")
for i, label in REGIME_LABELS.items():
    row_str = "  " + f"{label:22s}  "
    for j in range(2):
        row_str += f"{model.transmat_[i, j]:.3f}      "
    print(row_str)

print("\nEmission Means (mu):")
print(f"  {'Regime':22s}  {'Policy%':>9}  {'ROA%':>7}  {'T364d%':>8}")
for i, label in REGIME_LABELS.items():
    mu = model.means_[i]
    print(f"  {label:22s}  {mu[0]:9.2f}  {mu[1]:7.2f}  {mu[2]:8.2f}")

print("\nEmission Std Devs (sigma diagonal):")
print(f"  {'Regime':22s}  {'Policy%':>9}  {'ROA%':>7}  {'T364d%':>8}")
for i, label in REGIME_LABELS.items():
    sig = np.sqrt(np.diag(model.covars_[i]))
    print(f"  {label:22s}  {sig[0]:9.2f}  {sig[1]:7.2f}  {sig[2]:8.2f}")

# Expected sojourn (half-years) in each regime before switching
print("\nExpected sojourn before switching:")
for i, label in REGIME_LABELS.items():
    sojourn = 1.0 / (1.0 - model.transmat_[i, i])
    print(f"  {label}: {sojourn:.1f} half-years ({sojourn/2:.1f} years)")

# -----------------------------------------------------------------------
# FIGURE 1: REGIME PROBABILITIES OVER TIME
# -----------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
fig.suptitle("Malawi Banking Sector - HMM Regime Detection\n"
             "Gaussian HMM (2 states) fitted via Baum-Welch EM",
             fontsize=13, fontweight="bold", y=0.98)

periods = sa["period"].values
x_ticks = np.arange(n_obs)

# -- Subplot 1: Arbitrage regime probability + Viterbi state --
ax = axes[0]
ax.fill_between(x_ticks, smoothed_probs[:, 1],
                color=REGIME_COLORS[1], alpha=0.35, label="P(Arbitrage Regime)")
ax.fill_between(x_ticks, smoothed_probs[:, 0],
                color=REGIME_COLORS[0], alpha=0.35, label="P(Lending Regime)")
ax.axhline(0.5, ls="--", color="grey", lw=0.8, alpha=0.6)

# Viterbi state as rug marks at top
for t, s in enumerate(viterbi_states):
    ax.axvline(t, color=REGIME_COLORS[s], alpha=0.15, lw=6)

ax.set_ylabel("Regime Probability", fontsize=9)
ax.set_ylim(0, 1)
ax.legend(loc="upper left", fontsize=8, framealpha=0.5)
ax.set_title("Smoothed State Probabilities (Forward-Backward) + Viterbi Sequence", fontsize=9)

# Annotate transition
ax.annotate("Regime shift\n(2022 H1)", xy=(6, 0.5),
            xytext=(4.5, 0.75),
            arrowprops=dict(arrowstyle="->", color="black", lw=1),
            fontsize=8, color="black")

# -- Subplot 2: Policy rate + T-bill yield --
ax2 = axes[1]
ax2.plot(x_ticks, sa["policy_rate_pct"], "o-", color="#2c3e50", lw=2,
         ms=5, label="Policy Rate %")
ax2.plot(x_ticks, sa["tbill_364d_pct"], "s--", color="#e67e22", lw=2,
         ms=5, label="T-bill 364d %")
ax2.plot(x_ticks, sa["arbitrage_premium_pct"], "^:", color="#8e44ad", lw=1.5,
         ms=4, label="Arbitrage Premium % (T364d - deposit cost)")

# Shade by regime
for t, s in enumerate(viterbi_states):
    ax2.axvspan(t - 0.5, t + 0.5, color=REGIME_COLORS[s], alpha=REGIME_ALPHA)

ax2.set_ylabel("Rate (%)", fontsize=9)
ax2.legend(loc="upper left", fontsize=8, framealpha=0.5)
ax2.set_title("Interest Rate Landscape by Detected Regime", fontsize=9)

# -- Subplot 3: Sector ROA --
ax3 = axes[2]
ax3.plot(x_ticks, sa["sector_roa_pct"], "D-", color="#16a085", lw=2,
         ms=6, label="Sector ROA % (RBM FSR)")
ax3.fill_between(x_ticks, sa["sector_roa_pct"],
                 where=sa["regime_viterbi"] == 1,
                 color=REGIME_COLORS[1], alpha=0.2, label="Arbitrage regime periods")
ax3.fill_between(x_ticks, sa["sector_roa_pct"],
                 where=sa["regime_viterbi"] == 0,
                 color=REGIME_COLORS[0], alpha=0.2, label="Lending regime periods")

for t, s in enumerate(viterbi_states):
    ax3.axvspan(t - 0.5, t + 0.5, color=REGIME_COLORS[s], alpha=REGIME_ALPHA)

ax3.set_ylabel("ROA (%)", fontsize=9)
ax3.legend(loc="upper left", fontsize=8, framealpha=0.5)
ax3.set_title("Banking Sector Return on Assets by Detected Regime", fontsize=9)
ax3.set_xticks(x_ticks)
ax3.set_xticklabels(periods, rotation=45, ha="right", fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.96])
out1 = os.path.join(OUTPUTS, "hmm_regime_probabilities.png")
plt.savefig(out1, dpi=130, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out1}")

# -----------------------------------------------------------------------
# FIGURE 2: FEATURE DISTRIBUTIONS BY REGIME
# -----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Feature Distributions by Detected Regime\n"
             "(Gaussian Emission Densities from Fitted HMM)",
             fontsize=12, fontweight="bold")

feature_labels = ["Policy Rate (%)", "Sector ROA (%)", "T-bill 364d (%)"]

for j, (col, flabel) in enumerate(zip(feature_cols, feature_labels)):
    ax = axes[j]
    vals = X[:, j]
    x_range = np.linspace(vals.min() - 2, vals.max() + 2, 300)

    for i, label in REGIME_LABELS.items():
        mask = viterbi_states == i
        obs  = vals[mask]

        # Observed data
        ax.scatter(obs, np.zeros_like(obs) - 0.01,
                   color=REGIME_COLORS[i], s=60, alpha=0.8,
                   marker="|", linewidths=2, zorder=5)

        # Fitted Gaussian density
        mu_i    = model.means_[i, j]
        sigma_i = np.sqrt(model.covars_[i, j, j])
        from scipy.stats import norm
        pdf = norm.pdf(x_range, mu_i, sigma_i)
        ax.fill_between(x_range, pdf,
                        color=REGIME_COLORS[i], alpha=0.25, label=label)
        ax.plot(x_range, pdf, color=REGIME_COLORS[i], lw=2)
        ax.axvline(mu_i, color=REGIME_COLORS[i], ls="--", lw=1.5, alpha=0.8)
        ax.text(mu_i, pdf.max() * 1.05, f"mu={mu_i:.1f}",
                color=REGIME_COLORS[i], fontsize=8, ha="center")

    ax.set_xlabel(flabel, fontsize=10)
    ax.set_ylabel("Density" if j == 0 else "", fontsize=9)
    ax.set_title(flabel, fontsize=10)
    if j == 0:
        ax.legend(fontsize=8, framealpha=0.5)

plt.tight_layout()
out2 = os.path.join(OUTPUTS, "hmm_feature_distributions.png")
plt.savefig(out2, dpi=130, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")

# -----------------------------------------------------------------------
# FIGURE 3: TRANSITION MATRIX + EMISSION PARAMETERS PANEL
# -----------------------------------------------------------------------
fig = plt.figure(figsize=(13, 6))
fig.suptitle("HMM Learned Parameters - Malawi Banking Sector Regimes",
             fontsize=12, fontweight="bold")

gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.4)

# Transition matrix heatmap
ax_tm = fig.add_subplot(gs[0, 0])
tm_data = model.transmat_
im = ax_tm.imshow(tm_data, cmap="Blues", vmin=0, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax_tm, fraction=0.046, pad=0.04)
ax_tm.set_xticks([0, 1])
ax_tm.set_yticks([0, 1])
ax_tm.set_xticklabels(["Lending", "Arbitrage"], fontsize=9)
ax_tm.set_yticklabels(["Lending", "Arbitrage"], fontsize=9)
ax_tm.set_xlabel("To state", fontsize=9)
ax_tm.set_ylabel("From state", fontsize=9)
ax_tm.set_title("Transition Matrix A", fontsize=10)
for i in range(2):
    for j in range(2):
        ax_tm.text(j, i, f"{tm_data[i, j]:.3f}",
                   ha="center", va="center", fontsize=11,
                   color="white" if tm_data[i, j] > 0.5 else "black",
                   fontweight="bold")

# Regime means bar chart
ax_mu = fig.add_subplot(gs[0, 1])
x_pos   = np.arange(len(feature_cols))
width   = 0.35
flabels = ["Policy Rate\n(%)", "Sector ROA\n(%)", "T-bill 364d\n(%)"]
for i in range(2):
    ax_mu.bar(x_pos + (i - 0.5) * width, model.means_[i],
              width, color=REGIME_COLORS[i], alpha=0.85,
              label=REGIME_LABELS[i])

ax_mu.set_xticks(x_pos)
ax_mu.set_xticklabels(flabels, fontsize=8)
ax_mu.set_ylabel("Mean value (%)", fontsize=9)
ax_mu.set_title("Emission Means by Regime", fontsize=10)
ax_mu.legend(fontsize=8, framealpha=0.5)
ax_mu.set_ylim(0, max(model.means_.max() * 1.2, 35))

# Regime std devs bar chart
ax_sg = fig.add_subplot(gs[0, 2])
for i in range(2):
    sigs = np.sqrt(np.diag(model.covars_[i]))
    ax_sg.bar(x_pos + (i - 0.5) * width, sigs,
              width, color=REGIME_COLORS[i], alpha=0.85,
              label=REGIME_LABELS[i])

ax_sg.set_xticks(x_pos)
ax_sg.set_xticklabels(flabels, fontsize=8)
ax_sg.set_ylabel("Std deviation (%)", fontsize=9)
ax_sg.set_title("Emission Volatility (Sigma) by Regime", fontsize=10)
ax_sg.legend(fontsize=8, framealpha=0.5)

plt.tight_layout(rect=[0, 0, 1, 0.93])
out3 = os.path.join(OUTPUTS, "hmm_transition_and_emissions.png")
plt.savefig(out3, dpi=130, bbox_inches="tight")
plt.close()
print(f"Saved: {out3}")

# -----------------------------------------------------------------------
# FIGURE 4: SECTOR PAT GROWTH WITH REGIME SHADING
# -----------------------------------------------------------------------
years     = list(SECTOR_PAT_ANNUAL.keys())
pat_vals  = list(SECTOR_PAT_ANNUAL.values())
pat_yoy   = [np.nan] + [
    (pat_vals[i] - pat_vals[i-1]) / pat_vals[i-1] * 100
    for i in range(1, len(pat_vals))
]

# Map viterbi states to annual (use H2 = year-end state)
annual_regime = {}
for _, row in sa[sa["half"] == "2"].iterrows():
    annual_regime[row["year"]] = int(row["regime_viterbi"])

fig, (ax_pat, ax_growth) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
fig.suptitle("Malawi Banking Sector PAT vs HMM Regime Classification\n"
             "5 Listed Banks (NBM, Standard Bank, FDH, NBS, Centenary)",
             fontsize=12, fontweight="bold")

x_yr = np.array(years)

# Shade background by regime
for yr in years:
    reg = annual_regime.get(yr, 0)
    ax_pat.axvspan(yr - 0.4, yr + 0.4,
                   color=REGIME_COLORS[reg], alpha=0.18)
    ax_growth.axvspan(yr - 0.4, yr + 0.4,
                      color=REGIME_COLORS[reg], alpha=0.18)

# PAT bar chart
bar_colors = [REGIME_COLORS[annual_regime.get(yr, 0)] for yr in years]
bars = ax_pat.bar(x_yr, pat_vals, color=bar_colors, alpha=0.8, width=0.6,
                  edgecolor="white", linewidth=0.5)
ax_pat.plot(x_yr, pat_vals, "ko-", ms=5, lw=1.5, zorder=5)

for bar, val in zip(bars, pat_vals):
    ax_pat.text(bar.get_x() + bar.get_width() / 2,
                val + 5, f"K{val:.0f}bn",
                ha="center", va="bottom", fontsize=8, fontweight="bold")

ax_pat.set_ylabel("Sector PAT (K'bn)", fontsize=10)
ax_pat.set_title("Annual Sector Profit After Tax - 5 Banks", fontsize=10)

# YoY growth
growth_colors = [REGIME_COLORS[annual_regime.get(yr, 0)] for yr in years]
valid_mask = ~np.isnan(pat_yoy)
ax_growth.bar(x_yr[valid_mask], np.array(pat_yoy)[valid_mask],
              color=np.array(growth_colors)[valid_mask],
              alpha=0.75, width=0.6, edgecolor="white")
ax_growth.axhline(0, color="black", lw=0.8)
ax_growth.axhline(50, color="grey", lw=0.6, ls="--", alpha=0.5, label="50% growth line")
ax_growth.set_ylabel("PAT YoY Growth (%)", fontsize=10)
ax_growth.set_title("Year-on-Year PAT Growth by Regime", fontsize=10)

# Legend patches
lending_patch   = mpatches.Patch(color=REGIME_COLORS[0], alpha=0.6, label="Lending Regime")
arbitrage_patch = mpatches.Patch(color=REGIME_COLORS[1], alpha=0.6, label="Arbitrage Regime")
ax_pat.legend(handles=[lending_patch, arbitrage_patch], loc="upper left", fontsize=9)

ax_growth.set_xticks(x_yr)
ax_growth.set_xticklabels(years, fontsize=10)
ax_growth.legend(fontsize=8, framealpha=0.5)

plt.tight_layout(rect=[0, 0, 1, 0.95])
out4 = os.path.join(OUTPUTS, "hmm_pat_with_regimes.png")
plt.savefig(out4, dpi=130, bbox_inches="tight")
plt.close()
print(f"Saved: {out4}")

# -----------------------------------------------------------------------
# FIGURE 5: SUMMARY DASHBOARD
# -----------------------------------------------------------------------
fig = plt.figure(figsize=(16, 11))
fig.suptitle(
    "Malawi Banking Sector - HMM Regime-Shift Analysis\n"
    "Gaussian HMM (K=2), Baum-Welch EM and Viterbi Decoding",
    fontsize=13, fontweight="bold", y=0.98
)

gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.38)

# -- Panel A: Regime probability timeline --
ax_a = fig.add_subplot(gs[0, :3])
ax_a.fill_between(x_ticks, smoothed_probs[:, 1],
                  color=REGIME_COLORS[1], alpha=0.5, label="P(Arbitrage)")
ax_a.fill_between(x_ticks, smoothed_probs[:, 0],
                  color=REGIME_COLORS[0], alpha=0.5, label="P(Lending)")
ax_a.axhline(0.5, ls="--", color="grey", lw=0.8)
ax_a.set_ylim(0, 1.05)
ax_a.set_xticks(x_ticks)
ax_a.set_xticklabels(periods, rotation=45, ha="right", fontsize=7)
ax_a.set_ylabel("P(regime)", fontsize=9)
ax_a.set_title("A. Smoothed Regime Probabilities (Forward-Backward)", fontsize=9, fontweight="bold")
ax_a.legend(fontsize=8, loc="upper left", framealpha=0.5)

# Add Viterbi state labels
for t, s in enumerate(viterbi_states):
    ax_a.text(t, 1.02, "A" if s == 1 else "L",
              ha="center", fontsize=7, color=REGIME_COLORS[s], fontweight="bold")

# -- Panel B: Policy + T-bill trajectory --
ax_b = fig.add_subplot(gs[1, :3])
for t, s in enumerate(viterbi_states):
    ax_b.axvspan(t - 0.5, t + 0.5, color=REGIME_COLORS[s], alpha=0.12)
ax_b.plot(x_ticks, sa["policy_rate_pct"], "o-", color="#2c3e50", lw=2, ms=5, label="Policy Rate %")
ax_b.plot(x_ticks, sa["tbill_364d_pct"],  "s--", color="#e67e22", lw=2, ms=5, label="T-bill 364d %")
ax_b.plot(x_ticks, sa["arbitrage_premium_pct"], "^:", color="#8e44ad", lw=1.5, ms=4, label="Arbitrage Premium %")
ax_b.set_xticks(x_ticks)
ax_b.set_xticklabels(periods, rotation=45, ha="right", fontsize=7)
ax_b.set_ylabel("Rate (%)", fontsize=9)
ax_b.set_title("B. Interest Rate Landscape", fontsize=9, fontweight="bold")
ax_b.legend(fontsize=7, loc="upper left", framealpha=0.5)

# -- Panel C: ROA over time --
ax_c = fig.add_subplot(gs[2, :3])
for t, s in enumerate(viterbi_states):
    ax_c.axvspan(t - 0.5, t + 0.5, color=REGIME_COLORS[s], alpha=0.12)
ax_c.plot(x_ticks, sa["sector_roa_pct"], "D-", color="#16a085", lw=2, ms=6, label="Sector ROA %")
ax_c.fill_between(x_ticks, sa["sector_roa_pct"], alpha=0.15, color="#16a085")
ax_c.set_xticks(x_ticks)
ax_c.set_xticklabels(periods, rotation=45, ha="right", fontsize=7)
ax_c.set_ylabel("ROA (%)", fontsize=9)
ax_c.set_title("C. Banking Sector ROA (RBM FSR data)", fontsize=9, fontweight="bold")
ax_c.legend(fontsize=8, framealpha=0.5)

# -- Panel D: Transition matrix --
ax_d = fig.add_subplot(gs[0, 3])
im_d = ax_d.imshow(model.transmat_, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
ax_d.set_xticks([0, 1]); ax_d.set_yticks([0, 1])
ax_d.set_xticklabels(["L", "A"], fontsize=8)
ax_d.set_yticklabels(["L", "A"], fontsize=8)
ax_d.set_title("D. Transition\nMatrix A", fontsize=9, fontweight="bold")
for i in range(2):
    for j in range(2):
        ax_d.text(j, i, f"{model.transmat_[i,j]:.2f}",
                  ha="center", va="center", fontsize=10, fontweight="bold",
                  color="white" if model.transmat_[i,j] > 0.6 else "black")

# -- Panel E: Emission means (radar-style bar) --
ax_e = fig.add_subplot(gs[1, 3])
feat_short = ["Policy%", "ROA%", "T364d%"]
x_e = np.arange(3)
w   = 0.3
for i in range(2):
    ax_e.bar(x_e + (i - 0.5) * w, model.means_[i],
             w, color=REGIME_COLORS[i], alpha=0.8,
             label=REGIME_LABELS[i])
ax_e.set_xticks(x_e)
ax_e.set_xticklabels(feat_short, fontsize=7)
ax_e.set_title("E. Emission\nMeans", fontsize=9, fontweight="bold")
ax_e.legend(fontsize=6, framealpha=0.5)

# -- Panel F: Annual PAT bar with regime color --
ax_f = fig.add_subplot(gs[2, 3])
bar_colors_f = [REGIME_COLORS[annual_regime.get(yr, 0)] for yr in years]
ax_f.bar(np.arange(len(years)), pat_vals, color=bar_colors_f, alpha=0.85,
         edgecolor="white")
ax_f.set_xticks(np.arange(len(years)))
ax_f.set_xticklabels([str(y) for y in years], rotation=45, fontsize=7)
ax_f.set_ylabel("K'bn", fontsize=8)
ax_f.set_title("F. Sector PAT\nby Regime", fontsize=9, fontweight="bold")
lending_p   = mpatches.Patch(color=REGIME_COLORS[0], alpha=0.7, label="Lending")
arbitrage_p = mpatches.Patch(color=REGIME_COLORS[1], alpha=0.7, label="Arbitrage")
ax_f.legend(handles=[lending_p, arbitrage_p], fontsize=6, framealpha=0.5)

out5 = os.path.join(OUTPUTS, "hmm_summary_dashboard.png")
plt.savefig(out5, dpi=130, bbox_inches="tight")
plt.close()
print(f"Saved: {out5}")

# -----------------------------------------------------------------------
# SAVE RESULTS TABLE
# -----------------------------------------------------------------------
results_path = os.path.join(OUTPUTS, "hmm_regime_sequence.csv")
sa_out = sa[["period", "year", "half", "policy_rate_pct", "sector_roa_pct",
             "tbill_364d_pct", "arbitrage_premium_pct",
             "regime_viterbi", "prob_lending", "prob_arbitrage"]].copy()
sa_out["regime_label"] = sa_out["regime_viterbi"].map(REGIME_LABELS)
sa_out.to_csv(results_path, index=False, float_format="%.4f")
print(f"Saved: {results_path}")

# -----------------------------------------------------------------------
# PRINT FINAL SUMMARY
# -----------------------------------------------------------------------
print("\n" + "=" * 65)
print("HMM REGIME-SHIFT SUMMARY")
print("=" * 65)
lending_periods   = sa[sa["regime_viterbi"] == 0]["period"].values
arbitrage_periods = sa[sa["regime_viterbi"] == 1]["period"].values

print(f"\nLending Regime   ({len(lending_periods)} half-years): {list(lending_periods)}")
print(f"Arbitrage Regime ({len(arbitrage_periods)} half-years): {list(arbitrage_periods)}")

print(f"\nRegime transition probability summary:")
sojourn_L = 1 / (1 - model.transmat_[0, 0])
sojourn_A = 1 / (1 - model.transmat_[1, 1])
print(f"  Expected stay in Lending Regime:   {sojourn_L:.1f} half-years ({sojourn_L/2:.1f} years)")
print(f"  Expected stay in Arbitrage Regime: {sojourn_A:.1f} half-years ({sojourn_A/2:.1f} years)")
print(f"  Prob switch L->A per half-year: {model.transmat_[0,1]:.3f}")
print(f"  Prob switch A->L per half-year: {model.transmat_[1,0]:.3f}")

print(f"\nEmission parameter comparison:")
print(f"                 Lending       Arbitrage    Ratio")
for j, flabel in enumerate(["Policy Rate%", "Sector ROA% ", "T-bill 364d%"]):
    mu_L = model.means_[0, j]
    mu_A = model.means_[1, j]
    ratio = mu_A / mu_L if mu_L != 0 else float("inf")
    print(f"  {flabel}: {mu_L:10.2f}   {mu_A:10.2f}   {ratio:.2f}x")

print(f"\nKey finding: In the arbitrage regime, banks earned {model.means_[1,2]:.1f}% on")
print(f"  T-bills vs {model.means_[1,0]*0.55:.1f}% deposit cost -> net spread of")
print(f"  ~{model.means_[1,2] - model.means_[1,0]*0.55:.1f}pp. ROA rose {model.means_[1,1]:.1f}% vs {model.means_[0,1]:.1f}% in lending regime.")

print(f"\nLog-likelihood: {log_likelihood:.4f}")
print(f"\nAll outputs saved to: {OUTPUTS}/")
print("  hmm_regime_probabilities.png")
print("  hmm_feature_distributions.png")
print("  hmm_transition_and_emissions.png")
print("  hmm_pat_with_regimes.png")
print("  hmm_summary_dashboard.png")
print("  hmm_regime_sequence.csv")

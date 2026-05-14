"""
visuals.py
----------
Generates all key charts and saves them to outputs/.

Charts produced:
  01_pat_growth.png            - PAT by bank FY2024 vs FY2025
  02_roe_comparison.png        - ROE by bank FY2024 vs FY2025
  03_tbill_vs_lending.png      - T-bill dependency vs lending franchise scatter
  04_arbitrage_spread.png      - Deposit cost vs implied securities yield (the spread)
  05_rate_scenarios.png        - PAT under each rate scenario (line chart per bank)
  06_loan_to_deposit.png       - Loan-to-deposit ratios with reference band
  07_sector_gdp_context.png    - Sector PAT, interest income as % of GDP
  08_three_year_trend.png      - NBS Bank and Centenary 3-year trajectory
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
OUTPUTS   = Path(__file__).resolve().parents[1] / "outputs"
OUTPUTS.mkdir(exist_ok=True)

# Consistent bank colour palette
BANK_COLOURS = {
    "NBM":            "#1a6faf",
    "Standard Bank":  "#e07b00",
    "FDH Bank":       "#2a9d4e",
    "NBS Bank":       "#c0392b",
    "Centenary Bank": "#7b5ea7",
}

PERIOD_COLOURS = {"FY2024": "#5b9bd5", "FY2025": "#e85d04"}

SCENARIOS_ORDER = [
    "Base (26%)", "Mild cut (22%)", "Moderate (18%)",
    "Significant (14%)", "Normalised (10%)"
]

def style_ax(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)
    return ax


def load():
    r = pd.read_csv(PROCESSED / "ratios.csv")
    i = pd.read_csv(PROCESSED / "income_statement.csv")
    b = pd.read_csv(PROCESSED / "balance_sheet.csv")
    s = pd.read_csv(PROCESSED / "scenarios.csv")
    ag = pd.read_csv(PROCESSED / "sector_aggregates.csv") if (PROCESSED / "sector_aggregates.csv").exists() else None
    return r, i, b, s, ag


# ---------------------------------------------------------------------------
# 01 - PAT growth: FY2024 vs FY2025 grouped bar
# ---------------------------------------------------------------------------
def chart_pat_growth(ratios_df):
    fig, ax = plt.subplots(figsize=(10, 5))

    df = ratios_df[ratios_df.period.isin(["FY2024", "FY2025"])].copy()
    banks  = sorted(df.bank.unique(), key=lambda b: df[df.bank==b]["pat_bn"].max(), reverse=True)
    x      = np.arange(len(banks))
    width  = 0.35

    bars24 = df[df.period=="FY2024"].set_index("bank")["pat_bn"].reindex(banks)
    bars25 = df[df.period=="FY2025"].set_index("bank")["pat_bn"].reindex(banks)

    r1 = ax.bar(x - width/2, bars24, width, color=PERIOD_COLOURS["FY2024"], label="FY2024")
    r2 = ax.bar(x + width/2, bars25, width, color=PERIOD_COLOURS["FY2025"], label="FY2025")

    # Growth % annotation above FY2025 bar
    for idx, bank in enumerate(banks):
        p24 = bars24[bank]
        p25 = bars25[bank]
        growth = (p25 - p24) / p24 * 100
        ax.text(idx + width/2, p25 + 3, f"+{growth:.0f}%",
                ha="center", va="bottom", fontsize=8, color="#e85d04", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(banks, rotation=15, ha="right")
    ax.legend(fontsize=9)
    style_ax(ax,
             "Profit After Tax: FY2024 vs FY2025 (MK billions)",
             ylabel="PAT (MK billions)")
    ax.set_ylim(0, bars25.max() * 1.18)

    # Annotation box
    ax.text(0.98, 0.97,
            "Every bank nearly doubled profit.\nGDP grew 1.8% then 2.8%.",
            transform=ax.transAxes, fontsize=8, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", fc="#fff9db", ec="#f0c040", alpha=0.9))

    fig.tight_layout()
    fig.savefig(OUTPUTS / "01_pat_growth.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved 01_pat_growth.png")


# ---------------------------------------------------------------------------
# 02 - ROE comparison FY2024 vs FY2025
# ---------------------------------------------------------------------------
def chart_roe(ratios_df):
    fig, ax = plt.subplots(figsize=(10, 5))

    df     = ratios_df[ratios_df.period.isin(["FY2024","FY2025"])].copy()
    banks  = sorted(df.bank.unique(), key=lambda b: df[(df.bank==b)&(df.period=="FY2025")]["roe"].values[0], reverse=True)
    x      = np.arange(len(banks))
    width  = 0.35

    r24 = df[df.period=="FY2024"].set_index("bank")["roe"].reindex(banks) * 100
    r25 = df[df.period=="FY2025"].set_index("bank")["roe"].reindex(banks) * 100

    ax.bar(x - width/2, r24, width, color=PERIOD_COLOURS["FY2024"], label="FY2024")
    ax.bar(x + width/2, r25, width, color=PERIOD_COLOURS["FY2025"], label="FY2025")

    # Global benchmark band
    ax.axhspan(8, 18, alpha=0.08, color="green")
    ax.text(len(banks)-0.1, 13, "Global banking ROE norm\n(8-18%)",
            fontsize=7.5, color="darkgreen", ha="right", va="center")

    ax.set_xticks(x)
    ax.set_xticklabels(banks, rotation=15, ha="right")
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    style_ax(ax, "Return on Equity: FY2024 vs FY2025", ylabel="ROE")

    fig.tight_layout()
    fig.savefig(OUTPUTS / "02_roe_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved 02_roe_comparison.png")


# ---------------------------------------------------------------------------
# 03 - Scatter: T-bill dependency vs lending franchise
# ---------------------------------------------------------------------------
def chart_tbill_vs_lending(ratios_df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

    for ax, period in zip(axes, ["FY2024", "FY2025"]):
        df = ratios_df[ratios_df.period == period]

        for _, row in df.iterrows():
            colour = BANK_COLOURS.get(row["bank"], "grey")
            ax.scatter(row["tbill_dependency"]*100, row["lending_franchise"]*100,
                       s=row["pat_bn"]*2.5, color=colour, alpha=0.85, edgecolors="white", linewidths=1.5)
            ax.annotate(row["bank"].replace(" Bank","").replace(" Malawi",""),
                        (row["tbill_dependency"]*100, row["lending_franchise"]*100),
                        xytext=(5, 5), textcoords="offset points", fontsize=8)

        # Diagonal: if tbill + lending = 70% of assets (rough earning asset share)
        x_range = np.linspace(20, 65, 100)
        ax.plot(x_range, 70 - x_range, linestyle="--", color="grey", linewidth=0.8, alpha=0.5)
        ax.text(22, 46, "Earning asset\ntrade-off line", fontsize=7, color="grey")

        ax.set_xlim(15, 70)
        ax.set_ylim(10, 40)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
        style_ax(ax,
                 f"T-bill Dependency vs Lending Franchise ({period})\n(bubble size = PAT)",
                 "Govt Securities / Total Assets",
                 "Loans / Total Assets")

    # Shared legend
    patches = [mpatches.Patch(color=c, label=b) for b, c in BANK_COLOURS.items()]
    fig.legend(handles=patches, loc="lower center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, -0.04))

    fig.tight_layout()
    fig.savefig(OUTPUTS / "03_tbill_vs_lending.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved 03_tbill_vs_lending.png")


# ---------------------------------------------------------------------------
# 04 - Arbitrage spread: what banks earn vs what they pay depositors
# ---------------------------------------------------------------------------
def chart_arbitrage_spread(ratios_df):
    fig, ax = plt.subplots(figsize=(11, 5))

    df     = ratios_df[ratios_df.period == "FY2025"].copy()
    banks  = df.sort_values("arbitrage_spread", ascending=False)["bank"].tolist()
    y      = np.arange(len(banks))
    height = 0.55

    dep_cost  = df.set_index("bank")["deposit_cost"].reindex(banks) * 100
    sec_yield = df.set_index("bank")["implied_securities_yield"].reindex(banks) * 100
    spread    = df.set_index("bank")["arbitrage_spread"].reindex(banks) * 100

    ax.barh(y, dep_cost,  height, color="#74b9ff", label="Deposit cost paid to customers")
    ax.barh(y, spread,    height, left=dep_cost,   color="#e85d04", label="Arbitrage spread (kept by bank)")

    # Annotate total yield and spread value
    for idx, bank in enumerate(banks):
        total = sec_yield[bank]
        sp    = spread[bank]
        ax.text(total + 0.5, idx, f"{total:.1f}%  |  spread: {sp:.1f}pp",
                va="center", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(banks, fontsize=9)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlim(0, sec_yield.max() * 1.45)
    ax.legend(fontsize=9, loc="lower right")
    style_ax(ax,
             "The Arbitrage: Implied Securities Yield vs Deposit Cost (FY2025)",
             "Rate (%)")

    ax.text(0.01, 0.02,
            "Banks paid depositors 1-11%.\nThey earned 13-40% on government securities.\nThe difference is the sovereign arbitrage spread.",
            transform=ax.transAxes, fontsize=8, va="bottom",
            bbox=dict(boxstyle="round,pad=0.4", fc="#fff9db", ec="#f0c040", alpha=0.9))

    fig.tight_layout()
    fig.savefig(OUTPUTS / "04_arbitrage_spread.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved 04_arbitrage_spread.png")


# ---------------------------------------------------------------------------
# 05 - Rate scenario PAT curves (line chart)
# ---------------------------------------------------------------------------
def chart_rate_scenarios(scenarios_df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    rates  = [0.26, 0.22, 0.18, 0.14, 0.10]
    labels = ["26%", "22%", "18%", "14%", "10%"]
    banks  = scenarios_df["bank"].unique()

    # Left: absolute PAT
    ax = axes[0]
    for bank in banks:
        sub  = scenarios_df[scenarios_df.bank == bank].sort_values("policy_rate", ascending=False)
        col  = BANK_COLOURS.get(bank, "grey")
        ax.plot(sub["policy_rate"]*100, sub["new_pat"],
                marker="o", color=col, label=bank, linewidth=2, markersize=5)
        # Label end point
        last = sub[sub.policy_rate == sub.policy_rate.min()].iloc[0]
        ax.annotate(bank.replace(" Bank","").replace(" Malawi",""),
                    (last["policy_rate"]*100, last["new_pat"]),
                    xytext=(-4, 4), textcoords="offset points", fontsize=7.5, color=col)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks([r*100 for r in rates])
    ax.set_xticklabels(labels)
    ax.invert_xaxis()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}"))
    style_ax(ax, "New PAT (MK billions) as Policy Rate Falls",
             "Policy Rate (rates fall left to right)", "PAT (MK billions)")

    # Right: PAT change %
    ax2 = axes[1]
    for bank in banks:
        sub = scenarios_df[scenarios_df.bank == bank].sort_values("policy_rate", ascending=False)
        col = BANK_COLOURS.get(bank, "grey")
        ax2.plot(sub["policy_rate"]*100, sub["delta_pat_pct"]*100,
                 marker="o", color=col, label=bank, linewidth=2, markersize=5)
        last = sub[sub.policy_rate == sub.policy_rate.min()].iloc[0]
        ax2.annotate(bank.replace(" Bank","").replace(" Malawi",""),
                     (last["policy_rate"]*100, last["delta_pat_pct"]*100),
                     xytext=(-4, 4), textcoords="offset points", fontsize=7.5, color=col)

    ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax2.set_xticks([r*100 for r in rates])
    ax2.set_xticklabels(labels)
    ax2.invert_xaxis()
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    style_ax(ax2, "PAT Change % vs FY2025 Baseline as Policy Rate Falls",
             "Policy Rate (rates fall left to right)", "Delta PAT %")

    # Shared legend
    patches = [mpatches.Patch(color=BANK_COLOURS.get(b,"grey"), label=b) for b in banks]
    fig.legend(handles=patches, loc="lower center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, -0.04))

    fig.tight_layout()
    fig.savefig(OUTPUTS / "05_rate_scenarios.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved 05_rate_scenarios.png")


# ---------------------------------------------------------------------------
# 06 - Loan-to-deposit ratios with healthy reference band
# ---------------------------------------------------------------------------
def chart_loan_to_deposit(ratios_df):
    fig, ax = plt.subplots(figsize=(10, 5))

    df     = ratios_df[ratios_df.period == "FY2025"].copy()
    df["loan_to_deposit"] = df["loans_bn"] / df["deposits_bn"] * 100
    df     = df.sort_values("loan_to_deposit", ascending=False)
    y      = np.arange(len(df))
    height = 0.55

    colours = [BANK_COLOURS.get(b, "grey") for b in df["bank"]]
    bars = ax.barh(y, df["loan_to_deposit"], height, color=colours)

    # Healthy range band
    ax.axvspan(60, 80, alpha=0.10, color="green")
    ax.text(65, len(df)-0.05, "Healthy range\n(60-80%)", fontsize=8, color="darkgreen", va="top")

    # Value labels
    for bar, val in zip(bars, df["loan_to_deposit"]):
        ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels(df["bank"], fontsize=9)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlim(0, 90)
    style_ax(ax,
             "Loan-to-Deposit Ratio (FY2025)\nDeposits recycled into loans vs govt securities",
             "Loans / Customer Deposits")

    ax.text(0.98, 0.04,
            "Normal banking: 60-80% of deposits become loans.\nMalawi banks: 27-38%.\nThe rest bought government paper.",
            transform=ax.transAxes, fontsize=8, va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", fc="#fff0f0", ec="#e74c3c", alpha=0.9))

    fig.tight_layout()
    fig.savefig(OUTPUTS / "06_loan_to_deposit.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved 06_loan_to_deposit.png")


# ---------------------------------------------------------------------------
# 07 - Sector GDP context
# ---------------------------------------------------------------------------
def chart_sector_gdp(income_df, balance_df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    GDP = 14_000.0

    periods = ["FY2024", "FY2025"]
    cols    = ["#5b9bd5", "#e85d04"]

    # a) PAT as % of GDP
    ax = axes[0]
    pat = [income_df[income_df.period==p]["pat"].sum() / GDP * 100 for p in periods]
    bars = ax.bar(periods, pat, color=cols, width=0.5)
    for bar, val in zip(bars, pat):
        ax.text(bar.get_x()+bar.get_width()/2, val+0.05,
                f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(pat)*1.4)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f"{v:.1f}%"))
    style_ax(ax, "Banking Sector PAT\nas % of GDP", ylabel="% of GDP")

    # b) Total interest income as % of GDP
    ax2 = axes[1]
    ii = [income_df[income_df.period==p]["interest_income"].sum() / GDP * 100 for p in periods]
    bars2 = ax2.bar(periods, ii, color=cols, width=0.5)
    for bar, val in zip(bars2, ii):
        ax2.text(bar.get_x()+bar.get_width()/2, val+0.1,
                 f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, max(ii)*1.3)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f"{v:.1f}%"))
    style_ax(ax2, "Total Interest Income\nas % of GDP", ylabel="% of GDP")

    # c) Asset composition stacked (FY2025 only, sector total)
    ax3 = axes[2]
    b25 = balance_df[balance_df.period=="FY2025"]
    total_assets = b25["total_assets"].sum()
    govt_sec     = b25["govt_securities"].sum()
    loans        = b25["loans"].sum()
    other        = total_assets - govt_sec - loans

    shares = [govt_sec/total_assets*100, loans/total_assets*100, other/total_assets*100]
    labels = [
        f"Govt Securities\n{shares[0]:.1f}%",
        f"Loans\n{shares[1]:.1f}%",
        f"Other Assets\n{shares[2]:.1f}%",
    ]
    colors = ["#e85d04", "#2a9d4e", "#adb5bd"]
    wedges, texts = ax3.pie(shares, colors=colors, startangle=90,
                            wedgeprops=dict(edgecolor="white", linewidth=1.5))
    ax3.legend(wedges, labels, loc="lower center", bbox_to_anchor=(0.5, -0.18),
               fontsize=8, ncol=1)
    ax3.set_title("Sector Asset Mix (FY2025)", fontsize=13,
                  fontweight="bold", pad=12)

    fig.suptitle("Malawi Banking Sector: GDP Context (5-bank aggregate)",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUTPUTS / "07_sector_gdp_context.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved 07_sector_gdp_context.png")


# ---------------------------------------------------------------------------
# 08 - Three-year trend: NBS Bank and Centenary
# ---------------------------------------------------------------------------
def chart_three_year_trend(ratios_df):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle("Three-Year Trajectory: NBS Bank vs Centenary Bank",
                 fontsize=13, fontweight="bold")

    banks  = ["NBS Bank", "Centenary Bank"]
    b_cols = [BANK_COLOURS["NBS Bank"], BANK_COLOURS["Centenary Bank"]]
    periods = ["FY2023", "FY2024", "FY2025"]

    metrics = [
        ("pat_bn",           "PAT (MK billions)",      False),
        ("tbill_dependency", "T-bill Dependency (%)",  True),
        ("lending_franchise","Lending Franchise (%)",  True),
        ("arbitrage_spread", "Arbitrage Spread (%)",   True),
        ("nim",              "Net Interest Margin (%)", True),
        ("cost_to_income",   "Cost-to-Income (%)",     True),
    ]

    for ax, (metric, label, pct) in zip(axes.flat, metrics):
        for bank, col in zip(banks, b_cols):
            df  = ratios_df[(ratios_df.bank==bank) & (ratios_df.period.isin(periods))]
            df  = df.sort_values("period")
            vals = df[metric].values * (100 if pct else 1)
            ax.plot(periods[:len(vals)], vals,
                    marker="o", color=col, label=bank, linewidth=2, markersize=7)
            for i, (p, v) in enumerate(zip(periods[:len(vals)], vals)):
                ax.annotate(f"{v:.1f}", (p, v),
                            xytext=(0, 8), textcoords="offset points",
                            fontsize=7.5, ha="center", color=col)

        if pct:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f"{v:.0f}%"))
        style_ax(ax, label)

    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUTS / "08_three_year_trend.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved 08_three_year_trend.png")


# ---------------------------------------------------------------------------
# RUN ALL
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ratios_df, income_df, balance_df, scenarios_df, _ = load()

    chart_pat_growth(ratios_df)
    chart_roe(ratios_df)
    chart_tbill_vs_lending(ratios_df)
    chart_arbitrage_spread(ratios_df)
    chart_rate_scenarios(scenarios_df)
    chart_loan_to_deposit(ratios_df)
    chart_sector_gdp(income_df, balance_df)
    chart_three_year_trend(ratios_df)

    print(f"\nAll charts saved to: outputs/")

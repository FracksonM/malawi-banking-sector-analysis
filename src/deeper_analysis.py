"""
deeper_analysis.py
------------------
Goes beyond the top-line metrics into the structural anatomy of each bank.

Sections:
  1. Du Pont ROE decomposition - what is actually driving the high returns
  2. Risk profile - capital adequacy, liquidity, credit quality
  3. Sector aggregates and GDP context
  4. Franchise assessment - who is building a real bank vs a T-bill vehicle
  5. Three-year trend (NBS Bank and Centenary where FY2023 data exists)

All monetary values in MK billions unless stated.
Malawi nominal GDP estimate: MK14.0 trillion (USD 8bn at MK1,749/USD).
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"

MALAWI_GDP_BN = 14_000.0   # MK billions, approximate FY2025 nominal GDP
POLICY_RATE   = 0.26


def load():
    r = pd.read_csv(PROCESSED / "ratios.csv")
    i = pd.read_csv(PROCESSED / "income_statement.csv")
    b = pd.read_csv(PROCESSED / "balance_sheet.csv")
    return r, i, b


# ---------------------------------------------------------------------------
# 1. Du Pont decomposition
# ROE = Net Profit Margin * Asset Turnover * Equity Multiplier
# ---------------------------------------------------------------------------

def dupont(ratios_df, income_df, balance_df):
    periods = ["FY2024", "FY2025"]
    rows = []

    for period in periods:
        r = ratios_df[ratios_df.period == period]
        i = income_df[income_df.period == period]
        b = balance_df[balance_df.period == period]

        merged = r.merge(
            i[["bank", "total_income", "pat"]],
            on="bank"
        ).merge(
            b[["bank", "total_assets", "equity"]],
            on="bank"
        )

        merged["net_margin"]       = merged["pat"]         / merged["total_income"]
        merged["asset_turnover"]   = merged["total_income"] / merged["total_assets"]
        merged["equity_multiplier"]= merged["total_assets"] / merged["equity"]
        merged["roe_check"]        = (
            merged["net_margin"]
            * merged["asset_turnover"]
            * merged["equity_multiplier"]
        )
        merged["period"] = period
        rows.append(merged[[
            "bank", "period",
            "net_margin", "asset_turnover", "equity_multiplier", "roe_check"
        ]])

    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# 2. Risk profile
# ---------------------------------------------------------------------------

def risk_profile(ratios_df, income_df, balance_df):
    periods = ["FY2024", "FY2025"]
    rows = []

    for period in periods:
        r = ratios_df[ratios_df.period == period]
        i = income_df[income_df.period == period]
        b = balance_df[balance_df.period == period]

        merged = r.merge(
            i[["bank", "impairment"]],
            on="bank"
        ).merge(
            b[["bank", "total_assets", "equity", "customer_deposits", "loans"]],
            on="bank"
        )

        # Capital adequacy proxy: equity / total assets (leverage ratio)
        # Regulatory minimum in Malawi is 8% Tier 1, 10% total capital
        merged["equity_to_assets"]   = merged["equity"] / merged["total_assets"]

        # Liquidity: loan-to-deposit ratio
        # Normal banking range: 60-80%. These banks are well below that.
        merged["loan_to_deposit"]    = merged["loans"] / merged["customer_deposits"]

        # Credit quality proxy: impairment charge / loan book
        merged["impairment_rate"]    = merged["impairment"] / merged["loans_bn"]

        # Securities-to-deposit ratio: what % of deposits went into govt paper
        merged["securities_to_dep"]  = merged["govt_securities_bn"] / merged["customer_deposits"]

        # Earning asset concentration: govt securities / (govt securities + loans)
        merged["asset_concentration"]= (
            merged["govt_securities_bn"]
            / (merged["govt_securities_bn"] + merged["loans_bn"])
        )

        # Net interest margin on loans only (proxy for loan profitability)
        # Total interest expense allocated proportionally to loans vs securities
        # Simplified: NIM = NII / total earning assets (already in ratios)
        # Here we compute loan-specific NIM using the implied loan income split
        # Loan NIM = (loan_income - allocated_funding_cost) / loans
        # We use a rough 70% of deposit cost allocated to loans (proportional to size)
        merged["interest_expense"] = (
            merged["deposit_cost"] * merged["customer_deposits"]
        )
        loan_share = merged["loans_bn"] / (merged["loans_bn"] + merged["govt_securities_bn"])
        merged["allocated_loan_funding"] = merged["interest_expense"] * loan_share
        loan_yield = 0.303   # base rate (25.3%) + 5% avg spread
        merged["loan_income"] = merged["loans_bn"] * loan_yield
        merged["loan_nim"] = (
            (merged["loan_income"] - merged["allocated_loan_funding"])
            / merged["loans_bn"]
        )

        merged["period"] = period
        rows.append(merged[[
            "bank", "period",
            "equity_to_assets", "loan_to_deposit", "impairment_rate",
            "securities_to_dep", "asset_concentration", "loan_nim"
        ]])

    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# 3. Sector aggregates and GDP context
# ---------------------------------------------------------------------------

def sector_aggregates(income_df, balance_df):
    periods = ["FY2024", "FY2025"]
    rows = []

    for period in periods:
        i = income_df[income_df.period == period]
        b = balance_df[balance_df.period == period]

        row = {
            "period": period,
            "total_sector_pat_bn":           i["pat"].sum(),
            "total_sector_interest_income_bn": i["interest_income"].sum(),
            "total_sector_nii_bn":           i["nii"].sum(),
            "total_sector_assets_bn":        b["total_assets"].sum(),
            "total_sector_govt_sec_bn":      b["govt_securities"].sum(),
            "total_sector_loans_bn":         b["loans"].sum(),
            "total_sector_deposits_bn":      b["customer_deposits"].sum(),
            "num_banks":                     len(i),
        }
        row["pat_as_pct_gdp"]        = row["total_sector_pat_bn"] / MALAWI_GDP_BN
        row["interest_inc_as_pct_gdp"]= row["total_sector_interest_income_bn"] / MALAWI_GDP_BN
        row["assets_as_pct_gdp"]     = row["total_sector_assets_bn"] / MALAWI_GDP_BN
        row["avg_securities_share"]  = row["total_sector_govt_sec_bn"] / row["total_sector_assets_bn"]
        row["avg_loan_share"]        = row["total_sector_loans_bn"] / row["total_sector_assets_bn"]
        row["sector_loan_to_deposit"]= row["total_sector_loans_bn"] / row["total_sector_deposits_bn"]
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Franchise assessment
# Who built a real lending business vs who loaded up on T-bills?
# ---------------------------------------------------------------------------

def franchise_score(ratios_df, income_df, balance_df):
    """
    Composite score across five dimensions. Higher = stronger real franchise.

    Dimensions (each scored 0-1, then averaged):
      a. Lending franchise ratio (loans/assets) - higher is better
      b. Loan book growth FY2024->FY2025 (where available)
      c. Non-interest income as % of total income - diversification
      d. Cost-to-income ratio (lower is better, inverted)
      e. T-bill dependency (lower is better, inverted)
    """
    r25 = ratios_df[ratios_df.period == "FY2025"].set_index("bank")
    r24 = ratios_df[ratios_df.period == "FY2024"].set_index("bank")
    i25 = income_df[income_df.period == "FY2025"].set_index("bank")
    b25 = balance_df[balance_df.period == "FY2025"].set_index("bank")
    b24 = balance_df[balance_df.period == "FY2024"].set_index("bank")

    banks = r25.index.tolist()
    rows = []

    for bank in banks:
        lf        = r25.loc[bank, "lending_franchise"]
        td        = r25.loc[bank, "tbill_dependency"]
        cir       = r25.loc[bank, "cost_to_income"]
        nii_ratio = (i25.loc[bank, "non_interest_income"]
                     / i25.loc[bank, "total_income"])

        # Loan book growth where prior year available
        if bank in b24.index:
            loan_growth = (
                (b25.loc[bank, "loans"] - b24.loc[bank, "loans"])
                / b24.loc[bank, "loans"]
            )
        else:
            loan_growth = np.nan

        rows.append({
            "bank": bank,
            "lending_franchise":     round(lf, 4),
            "tbill_dependency":      round(td, 4),
            "cost_to_income":        round(cir, 4),
            "nii_pct_of_income":     round(nii_ratio, 4),
            "loan_book_growth":      round(loan_growth, 4) if not np.isnan(loan_growth) else np.nan,
        })

    df = pd.DataFrame(rows).set_index("bank")

    # Score each dimension 0-1 (min-max normalisation)
    def score_asc(col):   # higher raw = higher score
        mn, mx = col.min(), col.max()
        return (col - mn) / (mx - mn) if mx > mn else col * 0

    def score_desc(col):  # lower raw = higher score
        return 1 - score_asc(col)

    df["score_lending"]  = score_asc(df["lending_franchise"])
    df["score_tbill"]    = score_desc(df["tbill_dependency"])
    df["score_cir"]      = score_desc(df["cost_to_income"])
    df["score_nii_div"]  = score_asc(df["nii_pct_of_income"])
    df["score_loan_growth"] = score_asc(df["loan_book_growth"].fillna(df["loan_book_growth"].mean()))

    df["franchise_score"] = df[[
        "score_lending", "score_tbill", "score_cir",
        "score_nii_div", "score_loan_growth"
    ]].mean(axis=1).round(4)

    return df.reset_index().sort_values("franchise_score", ascending=False)


# ---------------------------------------------------------------------------
# 5. Three-year trend (NBS Bank and Centenary)
# ---------------------------------------------------------------------------

def three_year_trend(ratios_df, income_df):
    banks_with_3yr = ["NBS Bank", "Centenary Bank"]
    rows = []

    for bank in banks_with_3yr:
        for period in ["FY2023", "FY2024", "FY2025"]:
            r = ratios_df[(ratios_df.bank == bank) & (ratios_df.period == period)]
            i = income_df[(income_df.bank == bank) & (income_df.period == period)]
            if r.empty or i.empty:
                continue
            rows.append({
                "bank":             bank,
                "period":           period,
                "pat_bn":           r["pat_bn"].values[0],
                "roe":              r["roe"].values[0],
                "nim":              r["nim"].values[0],
                "tbill_dependency": r["tbill_dependency"].values[0],
                "lending_franchise":r["lending_franchise"].values[0],
                "arbitrage_spread": r["arbitrage_spread"].values[0],
                "cost_to_income":   r["cost_to_income"].values[0],
                "interest_income":  i["interest_income"].values[0],
                "nii":              i["nii"].values[0],
                "pat":              i["pat"].values[0],
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# RUN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ratios_df, income_df, balance_df = load()

    dp    = dupont(ratios_df, income_df, balance_df)
    risk  = risk_profile(ratios_df, income_df, balance_df)
    agg   = sector_aggregates(income_df, balance_df)
    franc = franchise_score(ratios_df, income_df, balance_df)
    trend = three_year_trend(ratios_df, income_df)

    # Save to Excel (add new sheets)
    with pd.ExcelWriter(
        PROCESSED / "malawi_banking_master.xlsx",
        engine="openpyxl", mode="a", if_sheet_exists="replace"
    ) as writer:
        dp.to_excel(writer,    sheet_name="Du Pont Decomposition", index=False)
        risk.to_excel(writer,  sheet_name="Risk Profile",          index=False)
        agg.to_excel(writer,   sheet_name="Sector Aggregates",     index=False)
        franc.to_excel(writer, sheet_name="Franchise Score",       index=False)
        trend.to_excel(writer, sheet_name="Three Year Trend",      index=False)

    print("=== DU PONT ROE DECOMPOSITION (FY2025) ===")
    d25 = dp[dp.period == "FY2025"].copy()
    d25["net_margin%"]        = (d25["net_margin"]        * 100).round(1)
    d25["asset_turnover%"]    = (d25["asset_turnover"]    * 100).round(1)
    d25["equity_multiplier"]  = d25["equity_multiplier"].round(2)
    d25["roe_check%"]         = (d25["roe_check"]         * 100).round(1)
    print(d25[["bank","net_margin%","asset_turnover%","equity_multiplier","roe_check%"]].to_string(index=False))

    print("\n=== RISK PROFILE (FY2025) ===")
    r25 = risk[risk.period == "FY2025"].copy()
    for col in ["equity_to_assets","loan_to_deposit","impairment_rate",
                "securities_to_dep","asset_concentration","loan_nim"]:
        r25[col] = (r25[col] * 100).round(1)
    r25 = r25.rename(columns={
        "equity_to_assets":   "equity/assets%",
        "loan_to_deposit":    "loan/dep%",
        "impairment_rate":    "impair/loans%",
        "securities_to_dep":  "sec/dep%",
        "asset_concentration":"sec/(sec+loans)%",
        "loan_nim":           "loan NIM%",
    })
    print(r25[["bank","equity/assets%","loan/dep%","impair/loans%",
               "sec/dep%","sec/(sec+loans)%","loan NIM%"]].to_string(index=False))

    print("\n=== SECTOR AGGREGATES ===")
    ag = agg.copy()
    for col in ["pat_as_pct_gdp","interest_inc_as_pct_gdp","assets_as_pct_gdp",
                "avg_securities_share","avg_loan_share","sector_loan_to_deposit"]:
        ag[col] = (ag[col] * 100).round(1)
    print(ag[[
        "period","total_sector_pat_bn","total_sector_interest_income_bn",
        "total_sector_assets_bn","pat_as_pct_gdp","interest_inc_as_pct_gdp",
        "assets_as_pct_gdp","avg_securities_share","avg_loan_share","sector_loan_to_deposit"
    ]].to_string(index=False))

    print("\n=== FRANCHISE SCORE (FY2025, higher = stronger real bank) ===")
    fs = franc.copy()
    for col in ["lending_franchise","tbill_dependency","cost_to_income",
                "nii_pct_of_income","loan_book_growth"]:
        fs[col] = (fs[col] * 100).round(1)
    fs["franchise_score"] = (fs["franchise_score"] * 100).round(1)
    print(fs[["bank","franchise_score","lending_franchise","tbill_dependency",
              "loan_book_growth","nii_pct_of_income","cost_to_income"]].to_string(index=False))

    print("\n=== THREE-YEAR TREND: NBS Bank and Centenary ===")
    t = trend.copy()
    for col in ["roe","nim","tbill_dependency","lending_franchise","arbitrage_spread","cost_to_income"]:
        t[col] = (t[col] * 100).round(1)
    t["pat_bn"]   = t["pat_bn"].round(2)
    print(t[["bank","period","pat_bn","roe","nim","tbill_dependency",
             "lending_franchise","arbitrage_spread","cost_to_income"]].to_string(index=False))

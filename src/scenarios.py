"""
scenarios.py
------------
Rate normalisation scenario engine.

The core question: when the RBM policy rate falls, what happens to each
bank's net interest income and profit after tax?

Model logic:
  - Baseline is FY2025 actual for each bank
  - In each scenario, securities yields reprice 1:1 with policy rate movement
  - Loan yields also reprice 1:1 (floating rate base lending rate)
  - Deposit costs reprice at 70% of the rate movement (stickier, mix of
    fixed term deposits and non-rate-sensitive current accounts)
  - Deposit cost has a practical floor of 1.5% across all banks
  - Opex and impairments held constant (conservative, no management response)
  - Non-interest income held constant (fees and FX assumed unchanged)
  - Tax applied at each bank's effective FY2025 rate

Scenarios:
  Base         - 26% policy rate (FY2025 actual)
  Mild cut     - 22% (- 4pp)
  Moderate     - 18% (- 8pp)
  Significant  - 14% (-12pp)
  Normalised   - 10% (-16pp)

All monetary figures in MK billions.
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"

BASE_POLICY_RATE = 0.26

SCENARIOS = {
    "Base (26%)":        0.26,
    "Mild cut (22%)":    0.22,
    "Moderate (18%)":    0.18,
    "Significant (14%)": 0.14,
    "Normalised (10%)":  0.10,
}

DEPOSIT_COST_FLOOR = 0.015   # 1.5% - practical minimum
DEPOSIT_REPRICE_FACTOR = 0.70  # deposits only reprice 70% of the rate move


def build_baseline(ratios_df, income_df):
    """
    Merge FY2025 data to get all inputs needed for scenario modelling.
    Returns one row per bank with full baseline parameters.
    """
    r = ratios_df[ratios_df["period"] == "FY2025"].copy()
    i = income_df[income_df["period"] == "FY2025"].copy()

    i["eff_tax_rate"] = (i["tax"] / i["pbt"]).clip(lower=0.25, upper=0.50)

    merged = r.merge(
        i[["bank","interest_income","nii","non_interest_income",
           "opex","impairment","tax","pbt","pat","eff_tax_rate"]],
        on="bank"
    )

    # Implied loan yield: total interest income minus implied securities income,
    # divided by loan book. Implied securities income derived from securities yield.
    # We use the pre-computed implied_securities_yield from ratios.
    merged["securities_income"] = merged["implied_securities_yield"] * merged["govt_securities_bn"]
    merged["loan_income"]       = merged["interest_income"] - merged["securities_income"]
    merged["loan_yield"]        = merged["loan_income"] / merged["loans_bn"]
    merged["interest_expense"]  = merged["interest_income"] - merged["nii"]

    return merged.set_index("bank")


def run_scenario(baseline_row, new_policy_rate):
    """
    Given a bank's baseline parameters and a new policy rate,
    compute new NII and PAT.

    Returns a dict with the key scenario outputs.
    """
    rate_ratio = new_policy_rate / BASE_POLICY_RATE

    # New yields - reprice 1:1 with policy rate
    new_sec_yield  = baseline_row["implied_securities_yield"] * rate_ratio
    new_loan_yield = baseline_row["loan_yield"] * rate_ratio

    # New deposit cost - slower repricing with a floor
    raw_new_deposit_cost = baseline_row["deposit_cost"] * (
        1 - (1 - rate_ratio) * DEPOSIT_REPRICE_FACTOR
    )
    new_deposit_cost = max(raw_new_deposit_cost, DEPOSIT_COST_FLOOR)

    # New income lines
    new_securities_income = new_sec_yield  * baseline_row["govt_securities_bn"]
    new_loan_income       = new_loan_yield * baseline_row["loans_bn"]
    new_interest_income   = new_securities_income + new_loan_income
    new_interest_expense  = new_deposit_cost * baseline_row["deposits_bn"]
    new_nii               = new_interest_income - new_interest_expense

    # P&L: opex and impairments unchanged, non-interest income unchanged
    new_total_income = new_nii + baseline_row["non_interest_income"]
    new_pbt          = new_total_income - baseline_row["opex"] - baseline_row["impairment"]
    new_pat          = new_pbt * (1 - baseline_row["eff_tax_rate"])

    # Deltas
    delta_nii = new_nii - baseline_row["nii"]
    delta_pat = new_pat - baseline_row["pat_bn"]

    return {
        "new_policy_rate":      new_policy_rate,
        "new_sec_yield":        round(new_sec_yield,  4),
        "new_loan_yield":       round(new_loan_yield, 4),
        "new_deposit_cost":     round(new_deposit_cost, 4),
        "new_nii":              round(new_nii, 3),
        "new_pat":              round(new_pat, 3),
        "delta_nii_bn":         round(delta_nii, 3),
        "delta_pat_bn":         round(delta_pat, 3),
        "delta_nii_pct":        round(delta_nii / baseline_row["nii"], 4),
        "delta_pat_pct":        round(delta_pat / baseline_row["pat_bn"], 4),
        "new_roe":              round(new_pat / baseline_row["equity_bn"], 4),
        "still_profitable":     new_pat > 0,
    }


def build_scenario_table(ratios_df, income_df):
    baseline = build_baseline(ratios_df, income_df)
    rows = []

    for bank, brow in baseline.iterrows():
        for scenario_name, policy_rate in SCENARIOS.items():
            result = run_scenario(brow, policy_rate)
            rows.append({
                "bank":              bank,
                "scenario":          scenario_name,
                "policy_rate":       policy_rate,
                "baseline_nii":      round(brow["nii"], 3),
                "baseline_pat":      round(brow["pat_bn"], 3),
                "baseline_roe":      round(brow["roe"], 4),
                "tbill_dependency":  round(brow["tbill_dependency"], 4),
                **result,
            })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    ratios_df = pd.read_csv(PROCESSED / "ratios.csv")
    income_df = pd.read_csv(PROCESSED / "income_statement.csv")

    scenarios_df = build_scenario_table(ratios_df, income_df)
    scenarios_df.to_csv(PROCESSED / "scenarios.csv", index=False)

    # Write to Excel workbook
    with pd.ExcelWriter(PROCESSED / "malawi_banking_master.xlsx",
                        engine="openpyxl", mode="a",
                        if_sheet_exists="replace") as writer:
        scenarios_df.to_excel(writer, sheet_name="Rate Scenarios", index=False)

    print("Scenarios saved.\n")

    # --- Clean summary: PAT change by bank and scenario ---
    pivot_pat = scenarios_df.pivot_table(
        index="bank", columns="scenario", values="delta_pat_pct"
    )[list(SCENARIOS.keys())]
    pivot_pat_pct = (pivot_pat * 100).round(1)

    print("=== PAT CHANGE % vs BASELINE (FY2025) BY SCENARIO ===")
    print(pivot_pat_pct.to_string())

    print("\n=== NEW ROE BY SCENARIO ===")
    pivot_roe = scenarios_df.pivot_table(
        index="bank", columns="scenario", values="new_roe"
    )[list(SCENARIOS.keys())]
    print((pivot_roe * 100).round(1).to_string())

    print("\n=== NEW PAT (MK bn) BY SCENARIO ===")
    pivot_newpat = scenarios_df.pivot_table(
        index="bank", columns="scenario", values="new_pat"
    )[list(SCENARIOS.keys())]
    print(pivot_newpat.round(1).to_string())

    print("\n=== CURRENT T-BILL DEPENDENCY (FY2025) ===")
    dep = ratios_df[ratios_df.period=="FY2025"][["bank","tbill_dependency","lending_franchise"]].copy()
    dep["tbill_dependency"] = (dep["tbill_dependency"]*100).round(1)
    dep["lending_franchise"] = (dep["lending_franchise"]*100).round(1)
    print(dep.sort_values("tbill_dependency", ascending=False).to_string(index=False))

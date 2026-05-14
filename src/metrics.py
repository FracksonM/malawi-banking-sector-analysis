"""
metrics.py
----------
Computes all analytical ratios from the structured bank data.

All monetary values are in MK billions unless noted.
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Layer 1 — Profitability & Efficiency
# ---------------------------------------------------------------------------

def return_on_equity(pat: float, avg_equity: float) -> float:
    """PAT / Average Equity"""
    return pat / avg_equity if avg_equity else np.nan


def return_on_assets(pat: float, avg_assets: float) -> float:
    """PAT / Average Total Assets"""
    return pat / avg_assets if avg_assets else np.nan


def net_interest_margin(nii: float, avg_earning_assets: float) -> float:
    """Net Interest Income / Average Earning Assets"""
    return nii / avg_earning_assets if avg_earning_assets else np.nan


def cost_to_income(opex: float, total_income: float) -> float:
    """Operating Expenses / Total Operating Income"""
    return opex / total_income if total_income else np.nan


# ---------------------------------------------------------------------------
# Layer 2 — T-bill Arbitrage Decomposition
# ---------------------------------------------------------------------------

def tbill_dependency(govt_securities: float, total_assets: float) -> float:
    """
    Government Securities / Total Assets.
    The core measure of sovereign debt arbitrage exposure.
    """
    return govt_securities / total_assets if total_assets else np.nan


def lending_franchise(loans: float, total_assets: float) -> float:
    """Loans & Advances / Total Assets"""
    return loans / total_assets if total_assets else np.nan


def implied_securities_yield(interest_income_securities: float, avg_securities: float) -> float:
    """
    Implied yield on the government securities portfolio.
    Requires interest income to be split between loans and securities.
    Where split is unavailable, total interest income / avg earning assets is used as proxy.
    """
    return interest_income_securities / avg_securities if avg_securities else np.nan


def effective_deposit_cost(interest_expense: float, avg_deposits: float) -> float:
    """Interest Expense / Average Customer Deposits"""
    return interest_expense / avg_deposits if avg_deposits else np.nan


def arbitrage_spread(securities_yield: float, deposit_cost: float) -> float:
    """
    The sovereign arbitrage spread: implied securities yield minus deposit cost.
    At peak, this was 20–30 percentage points across Malawian banks.
    """
    return securities_yield - deposit_cost


# ---------------------------------------------------------------------------
# Layer 3 — Rate Normalisation Scenarios
# ---------------------------------------------------------------------------

def rate_shock_nii(
    current_nii: float,
    govt_securities: float,
    loans: float,
    current_securities_yield: float,
    shocked_securities_yield: float,
    deposit_cost: float,
    shocked_deposit_cost: float,
    avg_deposits: float,
) -> dict:
    """
    Estimate NII under a rate shock scenario.

    Assumptions:
    - Loan yields are stickier (base rate + spread, floats with policy rate)
    - Deposit costs adjust upward as rate falls (competition for stable funding)
    - Securities are repriced at shocked yield

    Returns dict with new NII and change vs. baseline.
    """
    current_securities_income = govt_securities * current_securities_yield
    current_loan_income = current_nii  # placeholder — will be decomposed properly

    shocked_securities_income = govt_securities * shocked_securities_yield
    shocked_interest_expense = avg_deposits * shocked_deposit_cost

    delta_securities_income = shocked_securities_income - current_securities_income
    delta_interest_expense = shocked_interest_expense - (avg_deposits * deposit_cost)

    delta_nii = delta_securities_income - delta_interest_expense

    return {
        "baseline_nii": current_nii,
        "shocked_nii": current_nii + delta_nii,
        "delta_nii": delta_nii,
        "delta_nii_pct": delta_nii / current_nii if current_nii else np.nan,
    }


# ---------------------------------------------------------------------------
# Scenario grid
# ---------------------------------------------------------------------------

RATE_SCENARIOS = {
    "Base (26%)":      {"policy_rate": 0.26, "securities_yield": 0.30, "deposit_cost": 0.06},
    "Mild cut (20%)":  {"policy_rate": 0.20, "securities_yield": 0.22, "deposit_cost": 0.07},
    "Moderate (15%)":  {"policy_rate": 0.15, "securities_yield": 0.17, "deposit_cost": 0.08},
    "Normalised (10%)":{"policy_rate": 0.10, "securities_yield": 0.12, "deposit_cost": 0.09},
}

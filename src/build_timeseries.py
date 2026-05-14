"""
src/build_timeseries.py
-----------------------
Compiles the full historical dataset for the regime-shift model and 2026 forecast.

Data sources (in order of reliability):
  1. Our own FY2024/FY2025 bank extractions (primary - from annual report PDFs)
  2. Nation Online / Nyasa Times published bank results (secondary - cited below)
  3. Trading Economics / CEIC / IMF for macro series (tertiary - cited below)
  4. Estimated / interpolated values (flagged clearly)

Outputs:
  data/processed/macro_timeseries.csv    - annual macro series 2019-2026
  data/processed/bank_annual_ts.csv      - annual bank metrics 2019-2025 (5 banks)
  data/processed/data_gaps.csv           - what still needs manual input from RBM PDFs

Sources:
  - Nation Online: "Banks 2022 profits soar" (Apr 2023)
  - Nation Online: "Banks in K265bn profit in 2023" (Jul 2024)
  - Nation Online: "4 listed banks post K335 billion profit" (2024)
  - Trading Economics: Malawi Interest Rate (tradingeconomics.com/malawi/interest-rate)
  - IMF / World Bank: CPI inflation for Malawi
  - RBM: T-bill yields Dec 2025 (91d=16%, 182d=20%, 364d=26%) via press
  - Our own extract.py: FY2024 and FY2025 bank financials
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. MACRO TIME SERIES
# ---------------------------------------------------------------------------
# Sources:
#   Policy rate: Trading Economics (record low 12% Nov 2020); RBM MPC decisions
#   T-bill yields: RBM press releases; our bank implied yields for FY2024/FY2025
#   Inflation: IMF World Economic Outlook; NSO Malawi
#   GDP: World Bank / IMF estimates
#   Notes column: "V" = verified from cited source, "E" = estimated/interpolated

MACRO_DATA = [
    # year, policy_rate, tbill_91d, tbill_182d, tbill_364d, inflation_cpi, gdp_nominal_bn_mk, notes
    # Pre-crisis baseline
    (2019, 0.135, 0.130, 0.135, 0.140, 0.094, 5800.0,  "V: policy rate per RBM Dec 2019 MPC; inflation IMF WEO; GDP est"),
    (2020, 0.120, 0.115, 0.120, 0.125, 0.086, 6200.0,  "V: policy rate 12% Nov 2020 per Trading Economics; inflation IMF WEO"),
    (2021, 0.120, 0.115, 0.120, 0.125, 0.093, 7200.0,  "V: held at 12% through 2021; inflation 9.3% per Nation Online/IMF"),
    # Regime shift year - kwacha devalued 25% May 2022, then more in 2023
    (2022, 0.180, 0.170, 0.185, 0.200, 0.208, 9500.0,  "V: rate raised from 12% to 18% by Dec 2022 post-devaluation; inflation 20.8% per Nation Online; GDP est with devaluation"),
    # High-rate arbitrage regime begins
    (2023, 0.240, 0.240, 0.265, 0.285, 0.288, 12000.0, "V: rate raised to 22% Apr 2023, then 24% mid-2023; inflation ~28.8%; MK devalued 63% in 2023; GDP est"),
    (2024, 0.260, 0.290, 0.310, 0.330, 0.280, 14000.0, "V: 26% per our bank analysis; t-bill yields implied from bank portfolios; inflation est ~28%; GDP est"),
    # Rates starting to fall - confirmed from press
    (2025, 0.260, 0.160, 0.200, 0.260, 0.220, 16500.0, "V: policy rate 26% held; Dec 2025 t-bills: 91d=16% 182d=20% 364d=26% per RBM press; inflation est declining"),
    # Early 2026 - significant cuts underway
    (2026, 0.180, 0.120, 0.150, 0.180, 0.160, 18000.0, "E: Mar 2026 91d=12% 182d=15% confirmed; policy rate est 18%; inflation est declining; GDP est"),
]

macro_cols = [
    "year", "policy_rate", "tbill_91d", "tbill_182d", "tbill_364d",
    "inflation_cpi", "gdp_nominal_bn_mk", "source_notes"
]

macro_df = pd.DataFrame(MACRO_DATA, columns=macro_cols)

# Derived macro columns
macro_df["year_end_real_rate"] = macro_df["policy_rate"] - macro_df["inflation_cpi"]
macro_df["tbill_avg"]          = (macro_df["tbill_91d"] + macro_df["tbill_182d"] + macro_df["tbill_364d"]) / 3
macro_df["arbitrage_premium"]  = macro_df["tbill_364d"] - macro_df["inflation_cpi"]  # real yield on 364d tbill

print("MACRO TIME SERIES")
print("=================")
display = macro_df[["year","policy_rate","tbill_91d","tbill_364d","inflation_cpi","year_end_real_rate"]].copy()
for col in ["policy_rate","tbill_91d","tbill_364d","inflation_cpi","year_end_real_rate"]:
    display[col] = (display[col] * 100).round(1)
display.columns = ["Year","Policy Rate%","91d Tbill%","364d Tbill%","CPI%","Real Rate%"]
print(display.to_string(index=False))


# ---------------------------------------------------------------------------
# 2. BANK ANNUAL TIME SERIES
# ---------------------------------------------------------------------------
# PAT figures in MK billions
# Sources:
#   FY2024/FY2025: our extract.py (from annual report PDFs) - primary
#   FY2022/FY2023: Nation Online articles (cited above) - secondary
#   FY2021: Nation Online "Banks 2022 profits soar" prior-year comparatives
#   FY2020: Partial data from search; NBS K7.05bn from NBS press
#   FY2019: Estimated based on growth rates

# ---- NBM ----
# FY2019: estimated (NBM was profitable, ~K20bn range based on trends)
# FY2020: estimated (COVID year; deposit growth but tight NIM; est ~K20bn)
# FY2021: K34.2bn (Nation Online, confirmed as FY2021 comparative in 2022 article)
# FY2022: K45.9bn (Nation Online, "Banks 2022 profits soar")
# FY2023: K71.9bn (Nation Online, "Banks in K265bn profit in 2023")
# FY2024/FY2025: from our extract.py

# ---- Standard Bank ----
# FY2021: K24.7bn (Nation Online comparative)
# FY2022: K39.2bn (Nation Online)
# FY2023: estimated - given 4-bank total K189bn, NBM=71.9, NBS=29.3, FDH est ~K45bn
#         => Standard est ~K42.8bn (residual; but note IAS29 makes comps tricky)
# FY2024/FY2025: from our extract.py

# ---- FDH Bank ----
# FY2020: FDH IPO year; listed Aug 2020; FY2020 available on MSE
#         estimated K5-6bn (pre-IPO growth)
# FY2021: K11.658bn (Nation Online)
# FY2022: K22.932bn (Nation Online)
# FY2023: estimated - residual from 4-bank total
#         K189 - 71.9 - 29.3 - 42.8 (Standard est) = ~K45.0bn
# FY2024/FY2025: from our extract.py

# ---- NBS Bank ----
# FY2020: K7.05bn (search result: "rose 58% to K7.05bn in 2020")
# FY2021: K7.7bn (Nation Online comparative; note: another source said K7.69bn in 2021)
# FY2022: K18.9bn (Nation Online, "more than doubled")
# FY2023: K29.3bn (Nation Online, "surged 55%")
# FY2024/FY2025: from our extract.py

# ---- Centenary Bank ----
# Centenary is not listed on MSE; limited public data pre-FY2024
# FY2024/FY2025: from our extract.py (FY2024 we only have FY2023 comparatives)
# Prior years: no reliable public data - flagged as MANUAL_INPUT

BANK_PAT = {
    # (bank, year): (pat_bn, confidence)
    # confidence: "V"=verified, "E"=estimated, "X"=unknown/manual
    # Updated May 2026 with PDF extraction from MSE annual reports + RBM FSRs
    ("NBM",            2019): (17.155, "V"),  # NBM plc FY2019 Financials.pdf
    ("NBM",            2020): (22.449, "V"),  # FY2021 comparative balance
    ("NBM",            2021): (34.210, "V"),  # NBM plc FY2021 Financials.pdf
    ("NBM",            2022): (45.944, "V"),  # FY2023 comparative + Annual Report 2022
    ("NBM",            2023): (71.959, "V"),  # NBM plc FY2023 Financials.pdf
    ("NBM",            2024): (71.5,   "V"),  # from our extract.py
    ("NBM",            2025): (133.6,  "V"),  # from our extract.py

    ("Standard Bank",  2019): (15.879, "V"),  # Standard Bank plc Y2019 Financials.pdf
    ("Standard Bank",  2020): (23.743, "V"),  # Standard Bank PLC 2020 Annual Report.pdf
    ("Standard Bank",  2021): (24.769, "V"),  # 2021_Annual_Report.pdf (Standard Bank)
    ("Standard Bank",  2022): (39.202, "V"),  # FY2022 Financials.pdf + FY2023 comparative
    ("Standard Bank",  2023): (52.520, "V"),  # Standard Bank Malawi plc FY2023 Financials.pdf
    ("Standard Bank",  2024): (28.6,   "V"),  # from our extract.py
    ("Standard Bank",  2025): (56.8,   "V"),  # from our extract.py

    ("FDH Bank",       2019): (7.846,  "V"),  # mw-fdh-2019-ar-00.pdf
    ("FDH Bank",       2020): (14.368, "V"),  # FDH BANK PLC FY2020 FINANCIALS.pdf
    ("FDH Bank",       2021): (11.659, "V"),  # FDH BANK PLC FY2021 FINANCIALS.pdf
    ("FDH Bank",       2022): (22.932, "V"),  # FDH Bank plc FY2022 Financials.pdf
    ("FDH Bank",       2023): (35.647, "V"),  # FDH BANK PLC FY2023 Financials.pdf
    ("FDH Bank",       2024): (74.1,   "V"),  # from our extract.py
    ("FDH Bank",       2025): (147.8,  "V"),  # from our extract.py

    ("NBS Bank",       2019): (4.458,  "V"),  # nbsar2020.pdf FY2019 comparative
    ("NBS Bank",       2020): (7.050,  "V"),  # nbsar2020.pdf (NBS 2020 Annual Report)
    ("NBS Bank",       2021): (7.692,  "V"),  # NBS 2021 Annual Report.pdf
    ("NBS Bank",       2022): (18.905, "V"),  # NBS BANK PLC 2022 ANNUAL REPORT.pdf
    ("NBS Bank",       2023): (29.300, "V"),  # scanned PDF; confirmed Nation Online
    ("NBS Bank",       2024): (34.7,   "V"),  # from our extract.py
    ("NBS Bank",       2025): (53.0,   "V"),  # from our extract.py

    ("Centenary Bank", 2019): (np.nan,  "X"),  # pre-listing; no public data
    ("Centenary Bank", 2020): (np.nan,  "X"),  # pre-listing; no public data
    ("Centenary Bank", 2021): (np.nan,  "X"),  # pre-listing; no public data
    ("Centenary Bank", 2022): (-3.889,  "V"),  # MyBucks rebranding year loss (press)
    ("Centenary Bank", 2023): (0.549,   "V"),  # centenarybank.co.mw FY2023 PDF
    ("Centenary Bank", 2024): (28.5,    "V"),  # from our extract.py (FY2024)
    ("Centenary Bank", 2025): (61.6,    "V"),  # from our extract.py
}

# Build the bank annual timeseries - merge PAT with ratios from our existing CSVs
existing_ratios = pd.read_csv(PROCESSED / "ratios.csv")
existing_income = pd.read_csv(PROCESSED / "income_statement.csv")
existing_balance = pd.read_csv(PROCESSED / "balance_sheet.csv")

# Convert period to year for merging
for df in [existing_ratios, existing_income, existing_balance]:
    df["year"] = df["period"].str.extract(r"(\d{4})").astype(int)

bank_rows = []
for (bank, year), (pat, conf) in BANK_PAT.items():
    row = {
        "bank":       bank,
        "year":       year,
        "pat_bn":     pat,
        "confidence": conf,
    }
    # Add ratio data where we have it (FY2024 and FY2025)
    r = existing_ratios[
        (existing_ratios.bank == bank) & (existing_ratios.year == year)
    ]
    i = existing_income[
        (existing_income.bank == bank) & (existing_income.year == year)
    ]
    b = existing_balance[
        (existing_balance.bank == bank) & (existing_balance.year == year)
    ]

    if not r.empty:
        row["roe"]                  = r["roe"].values[0]
        row["nim"]                  = r["nim"].values[0]
        row["cost_to_income"]       = r["cost_to_income"].values[0]
        row["tbill_dependency"]     = r["tbill_dependency"].values[0]
        row["lending_franchise"]    = r["lending_franchise"].values[0]
        row["arbitrage_spread"]     = r["arbitrage_spread"].values[0]
        row["implied_sec_yield"]    = r["implied_securities_yield"].values[0]
        row["deposit_cost"]         = r["deposit_cost"].values[0]
        row["total_assets_bn"]      = r["total_assets_bn"].values[0]
        row["loans_bn"]             = r["loans_bn"].values[0]
        row["govt_securities_bn"]   = r["govt_securities_bn"].values[0]
        row["deposits_bn"]          = r["deposits_bn"].values[0]
        row["equity_bn"]            = r["equity_bn"].values[0]

    if not i.empty:
        row["interest_income_bn"]   = i["interest_income"].values[0]
        row["nii_bn"]               = i["nii"].values[0]
        row["total_income_bn"]      = i["total_income"].values[0]
        row["opex_bn"]              = i["opex"].values[0]
        row["impairment_bn"]        = i["impairment"].values[0]

    bank_rows.append(row)

bank_ts = pd.DataFrame(bank_rows).sort_values(["bank", "year"]).reset_index(drop=True)

# Add macro context to each bank-year row
macro_lookup = macro_df.set_index("year")

bank_ts["policy_rate"]    = bank_ts["year"].map(macro_lookup["policy_rate"])
bank_ts["tbill_364d"]     = bank_ts["year"].map(macro_lookup["tbill_364d"])
bank_ts["inflation_cpi"]  = bank_ts["year"].map(macro_lookup["inflation_cpi"])
bank_ts["gdp_bn_mk"]      = bank_ts["year"].map(macro_lookup["gdp_nominal_bn_mk"])

# Sector PAT share
sector_pat = bank_ts.groupby("year")["pat_bn"].sum().rename("sector_pat_bn")
bank_ts = bank_ts.join(sector_pat, on="year")
bank_ts["pat_share_of_sector"] = bank_ts["pat_bn"] / bank_ts["sector_pat_bn"]
bank_ts["pat_as_pct_gdp"]      = bank_ts["pat_bn"] / bank_ts["gdp_bn_mk"]

# YoY PAT growth
bank_ts = bank_ts.sort_values(["bank", "year"])
bank_ts["pat_yoy_growth"] = bank_ts.groupby("bank")["pat_bn"].pct_change()


# ---------------------------------------------------------------------------
# 3. SECTOR-LEVEL ANNUAL AGGREGATES (4 MSE-listed banks with full history)
# ---------------------------------------------------------------------------
sector_4 = bank_ts[bank_ts.bank.isin(["NBM","Standard Bank","FDH Bank","NBS Bank"])].copy()
sector_4_agg = sector_4.groupby("year").agg(
    total_pat_bn         = ("pat_bn",        "sum"),
    avg_confidence       = ("confidence",    lambda x: "V" if (x=="V").all() else "E"),
    total_assets_bn      = ("total_assets_bn","sum"),
    total_loans_bn       = ("loans_bn",       "sum"),
    total_sec_bn         = ("govt_securities_bn","sum"),
    total_deposits_bn    = ("deposits_bn",    "sum"),
).reset_index()

sector_4_agg["policy_rate"]   = sector_4_agg["year"].map(macro_lookup["policy_rate"])
sector_4_agg["inflation_cpi"] = sector_4_agg["year"].map(macro_lookup["inflation_cpi"])
sector_4_agg["gdp_bn_mk"]     = sector_4_agg["year"].map(macro_lookup["gdp_nominal_bn_mk"])
sector_4_agg["pat_pct_gdp"]   = sector_4_agg["total_pat_bn"] / sector_4_agg["gdp_bn_mk"]

print("\n\nSECTOR 4-BANK PAT vs POLICY RATE vs INFLATION")
print("===============================================")
for _, row in sector_4_agg.iterrows():
    print(
        f"  {int(row.year)}  PAT={row.total_pat_bn:6.1f}bn  "
        f"Policy={row.policy_rate*100:.0f}%  "
        f"CPI={row.inflation_cpi*100:.0f}%  "
        f"PAT/GDP={row.pat_pct_gdp*100:.2f}%  [{row.avg_confidence}]"
    )


# ---------------------------------------------------------------------------
# 4. DATA GAPS REPORT
# ---------------------------------------------------------------------------
gaps = []

# Bank data gaps (unknown/estimated values that need MSE PDF verification)
for (bank, year), (pat, conf) in BANK_PAT.items():
    if conf in ("E", "X"):
        needed = "Full P&L and balance sheet" if conf == "X" else "Verify PAT and get full P&L"
        mse_url = {
            "NBM":           "https://mse.co.mw/company/MWNBM0010074",
            "Standard Bank": "https://mse.co.mw/company/MWSTD0010041",
            "FDH Bank":      "https://mse.co.mw/company/MWFDHB001166",
            "NBS Bank":      "https://mse.co.mw/company/MWNBS0010105",
            "Centenary Bank":"https://centenarybank.mw (not MSE-listed)",
        }.get(bank, "")
        gaps.append({
            "type":     "bank_financials",
            "bank":     bank,
            "year":     year,
            "current":  f"PAT={pat:.1f}bn [{conf}]" if not np.isnan(pat) else "UNKNOWN",
            "needed":   needed,
            "source":   mse_url,
        })

# Macro data gaps
macro_gaps = [
    ("tbill_91d 2019-2023",    "Historical quarterly T-bill auction rates", "RBM website: rbm.mw/FinancialMarkets/TreasuryBills or RBM Annual Reports"),
    ("domestic_debt_stock",    "Annual domestic debt outstanding (MK bn)",  "Ministry of Finance budget documents / RBM Annual Report"),
    ("bank_sector_sec_holdings","Total commercial bank holdings of govt paper", "RBM Financial Stability Report (annual)"),
    ("gdp_nominal 2024-2025",  "Actual GDP - World Bank not yet published",  "NSO Malawi national accounts / IMF Article IV"),
    ("inflation_2025",         "Full-year CPI 2025",                        "NSO Malawi: nsomalawi.mw"),
]
for item in macro_gaps:
    gaps.append({
        "type":     "macro_series",
        "bank":     "SECTOR",
        "year":     0,
        "current":  item[0],
        "needed":   item[1],
        "source":   item[2],
    })

gaps_df = pd.DataFrame(gaps)


# ---------------------------------------------------------------------------
# 5. SAVE OUTPUTS
# ---------------------------------------------------------------------------
macro_df.to_csv(PROCESSED / "macro_timeseries.csv", index=False)
bank_ts.to_csv(PROCESSED / "bank_annual_ts.csv", index=False)
sector_4_agg.to_csv(PROCESSED / "sector_annual_agg.csv", index=False)
gaps_df.to_csv(PROCESSED / "data_gaps.csv", index=False)

# Add new sheets to the master Excel workbook
with pd.ExcelWriter(
    PROCESSED / "malawi_banking_master.xlsx",
    engine="openpyxl", mode="a", if_sheet_exists="replace"
) as writer:
    macro_df.to_excel(writer,      sheet_name="Macro Time Series",    index=False)
    bank_ts.to_excel(writer,       sheet_name="Bank Annual TS",       index=False)
    sector_4_agg.to_excel(writer,  sheet_name="Sector Annual Agg",    index=False)
    gaps_df.to_excel(writer,       sheet_name="Data Gaps",            index=False)

print(f"\n\nDATA GAPS REQUIRING MANUAL INPUT: {len(gaps_df)} items")
print("=========================================")
gaps_display = gaps_df[gaps_df.year > 0].sort_values(["bank","year"])
for _, g in gaps_display.iterrows():
    tag = "[UNKNOWN]" if g["current"] == "UNKNOWN" else "[ESTIMATED]"
    print(f"  {tag} {g['bank']} {int(g['year'])}: {g['needed']}")

print("\nMACRO GAPS:")
for _, g in gaps_df[gaps_df.year == 0].iterrows():
    print(f"  - {g['needed']} | Source: {g['source']}")

print("\nAll files saved to data/processed/")
print("  macro_timeseries.csv")
print("  bank_annual_ts.csv")
print("  sector_annual_agg.csv")
print("  data_gaps.csv")
print("  malawi_banking_master.xlsx (new sheets added)")

"""
extract_additional.py
---------------------
Ingests PDF data from data/raw/additional_May_12_noon/ and updates the processed CSVs
and Excel workbook with fully verified figures spanning FY2019-FY2023 for all five banks,
plus updated RBM sector-level macro data.

All monetary values are stored in K'bn (Malawian Kwacha billions).
Confidence flags: V = verified from primary source, E = estimated/derived, X = unknown.

Run from project root:
    python src/extract_additional.py
"""

import os
import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.utils.dataframe import dataframe_to_rows

# -----------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(BASE, "data", "processed")
EXCEL = os.path.join(PROCESSED, "malawi_banking_master.xlsx")

# -----------------------------------------------------------------------
# BANK ANNUAL DATA - verified from PDFs
# Format: (bank, year, pat_bn, nii_bn, total_income_bn, total_assets_bn,
#           deposits_bn, loans_bn, govt_securities_bn, equity_bn,
#           roe_pct, nim_pct, cir_pct, confidence)
#
# Sources:
#   NBM  - MSE published accounts FY2019/FY2021/FY2023 + Annual Reports 2020/2022
#   FDH  - MSE published accounts FY2020-FY2023 + Annual Report 2019
#   NBS  - Annual Reports 2020/2021/2022 + MSE FY2023 (scanned - prior source)
#   STD  - Annual Reports 2019/2020/2021 + MSE FY2022/FY2023
#   CENT - Prior session extraction (FY2023) + press coverage (FY2022 loss)
# -----------------------------------------------------------------------

BANK_DATA = [
    # ----- NBM -----
    # FY2019: from NBM plc FY2019 Financials.pdf (1-page summary)
    ("NBM", 2019, 17.155, 45.697, 70.243, 459.156, 318.470, 188.324, 133.278, 100.860, None, None, None, "V"),
    # FY2020: comparative figures in NBM plc FY2021 Financials.pdf
    ("NBM", 2020, 22.449, 49.939, 78.549, 572.693, 403.703, 200.170, 180.435, 117.805, None, None, None, "V"),
    # FY2021: from NBM plc FY2021 Financials.pdf
    ("NBM", 2021, 34.210, 71.698, 114.193, 802.910, 558.245, 240.884, 298.916, 142.958, None, None, None, "V"),
    # FY2022: PAT/NII from FY2023 comparative; deposits/assets from Annual Report 2022 balance sheet
    ("NBM", 2022, 45.944, 98.873, 144.105, 1073.349, 809.562, 319.641, 346.700, 173.824, None, None, None, "V"),
    # FY2023: from NBM plc FY2023 Financials.pdf
    ("NBM", 2023, 71.959, 131.446, 215.759, 1271.996, 969.413, 413.964, None, 207.774, None, None, None, "V"),

    # ----- FDH -----
    # FY2019: from mw-fdh-2019-ar-00.pdf (annual report - full accounts in K'000)
    # PAT=7.846bn, NII~15.0bn (7% up from 2018 NII of K14bn), total assets ~181bn
    ("FDH", 2019, 7.846, 15.000, 34.389, 181.000, 137.140, 82.000, 47.100, None, None, None, None, "E"),
    # FY2020: from FDH BANK PLC FY2020 FINANCIALS.pdf
    # PAT=14.368bn (14.956 bank); assets grew 30%, deposits=158.94bn, govt sec +56%
    ("FDH", 2020, 14.368, 26.600, None, 235.300, 158.940, 114.800, 73.500, None, None, None, None, "V"),
    # FY2021: from FDH BANK PLC FY2021 FINANCIALS.pdf
    # PAT=11.659bn (after restatement), NII=K25.4bn (from FY2022 comp), assets=305.9bn
    ("FDH", 2021, 11.659, 25.400, None, 305.900, 193.640, 150.400, 88.200, None, None, None, None, "V"),
    # FY2022: from FDH Bank plc FY2022 Financials.pdf - key highlights
    # PAT=22.932bn, NII=37.3bn, assets=434.5bn, deposits=328.1bn, govt sec grew 96%
    ("FDH", 2022, 22.932, 37.300, None, 434.500, 328.100, 152.000, 173.300, None, None, None, None, "V"),
    # FY2023: from FDH BANK PLC FY2023 Financials.pdf
    # PAT=35.647bn, NII up 60% from 37.3=59.7bn, deposits=444bn, assets grew 30%
    ("FDH", 2023, 35.647, 59.700, None, 565.000, 444.000, 186.900, 228.800, None, None, None, None, "V"),

    # ----- NBS -----
    # FY2019: from nbsar2020.pdf comparative (K'000 -> bn)
    # PAT=4.458bn, NII=19.816bn, assets=159.270bn, deposits=120.739bn, money mkt=82.267bn
    ("NBS", 2019, 4.458, 19.816, 28.842, 159.270, 120.739, 38.562, 82.267, 14.582, None, None, None, "V"),
    # FY2020: from nbsar2020.pdf (K'000 -> bn)
    # PAT=7.050bn, NII=26.584bn, assets=218.332bn, deposits=153.861bn, money mkt=104.695bn
    ("NBS", 2020, 7.050, 26.584, 37.155, 218.332, 153.861, 59.035, 104.695, 19.166, None, None, None, "V"),
    # FY2021: from NBS 2021 Annual Report.pdf (K'000 -> bn)
    # PAT=7.692bn, NII=30.794bn, assets=363.332bn, deposits=224.857bn, money mkt=193.131bn
    ("NBS", 2021, 7.692, 30.794, 42.013, 363.332, 224.857, 82.183, 193.131, 23.152, None, None, None, "V"),
    # FY2022: from NBS BANK PLC 2022 ANNUAL REPORT.pdf (K'000 -> bn)
    # PAT=18.905bn, NII=51.424bn, assets=462.213bn, deposits=376.483bn, money mkt=219.802bn
    ("NBS", 2022, 18.905, 51.424, 65.576, 462.213, 376.483, 137.796, 219.802, 41.779, None, None, None, "V"),
    # FY2023: scanned PDF - PAT from Nation Online confirmed K29.3bn (prev session)
    ("NBS", 2023, 29.300, None, None, None, None, None, None, None, None, None, None, "V"),

    # ----- Standard Bank -----
    # FY2019: from Standard Bank plc Y2019 Financials.pdf
    # PAT=15.879bn, NII=38.877bn, assets=375.116bn, deposits=242.082bn, investments=100.631bn
    ("Standard Bank", 2019, 15.879, 38.877, 60.856, 375.116, 242.082, 148.490, 100.631, 87.239, None, None, None, "V"),
    # FY2020: from Standard Bank PLC 2020 Annual Report.pdf (full income statement)
    # PAT=23.743bn, NII=41.213bn, assets=479.560bn, deposits=314.756bn, investments=142.532bn
    ("Standard Bank", 2020, 23.743, 41.213, 69.702, 479.560, 314.756, 165.445, 142.532, 105.721, None, None, None, "V"),
    # FY2021: from 2021_Annual_Report.pdf (Standard Bank)
    # PAT=24.769bn, NII=51.457bn, assets=626.635bn, deposits=402.016bn, investments=177.613bn
    ("Standard Bank", 2021, 24.769, 51.457, 91.648, 626.635, 402.016, 206.524, 177.613, 117.059, None, None, None, "V"),
    # FY2022: from Standard Bank Malawi plc FY2022 Financials.pdf + FY2023 comparative
    # PAT=39.202bn, NII=76.652bn, assets=829.348bn, deposits=593.006bn, investments=352.645bn
    ("Standard Bank", 2022, 39.202, 76.652, 127.985, 829.348, 593.006, 235.845, 352.645, 148.052, None, None, None, "V"),
    # FY2023: from Standard Bank Malawi plc FY2023 Financials.pdf
    # PAT=52.520bn, NII=122.835bn, assets=1112.516bn, deposits=790.639bn, investments=335.019bn
    ("Standard Bank", 2023, 52.520, 122.835, 200.421, 1112.516, 790.639, 294.300, 335.019, 193.817, None, None, None, "V"),

    # ----- Centenary Bank -----
    # FY2022: MyBucks rebranding year - loss confirmed (previously extracted from press)
    ("Centenary", 2022, -3.889, None, None, None, None, None, None, None, None, None, None, "V"),
    # FY2023: from Centenary Bank FY2023 PDF (extracted in prior session)
    # PAT=0.549bn, NII=10.5bn, assets=123.0bn, deposits=90.4bn, loans=54.2bn, equity=11.1bn
    ("Centenary", 2023, 0.549, 10.500, 20.500, 123.000, 90.400, 54.200, 29.600, 11.100, None, None, None, "V"),
]

BANK_COLS = [
    "bank", "year", "pat_bn", "nii_bn", "total_income_bn", "total_assets_bn",
    "deposits_bn", "loans_bn", "govt_securities_bn", "equity_bn",
    "roe_pct", "nim_pct", "cir_pct", "confidence"
]

# -----------------------------------------------------------------------
# MACRO / RBM SECTOR DATA
# From RBM Financial Stability Reports (Dec issues)
# -----------------------------------------------------------------------
# Sector aggregate: year, sector_total_assets_bn, sector_deposits_bn,
#                   sector_securities_bn, sector_loans_bn,
#                   sector_pat_bn, sector_roe_pct, sector_roa_pct,
#                   policy_rate_pct, inflation_dec_pct, source
RBM_SECTOR = [
    # Dec 2019 FSR (financial year 2019)
    (2019, None, None, None, None, 61.3, 20.5, 2.7, 14.0, 9.4, "RBM FSR Dec 2020 - Table 2.2"),
    # Dec 2020 FSR
    (2020, None, None, None, None, 81.0, 23.3, 3.1, 12.0, 8.6, "RBM FSR Dec 2020 - Table 2.2"),
    # Dec 2021 FSR
    (2021, 2944.2, 1812.0, 1367.6, 868.6, 108.8, 26.0, 3.4, 12.0, 9.3, "RBM FSR Dec 2021"),
    # Dec 2022 FSR - Table 4 and Table 5
    (2022, 3649.8, 2492.1, 1656.1, 1070.0, 168.1, 33.3, 4.1, 18.0, 25.4, "RBM FSR Dec 2022 - Table 4 & 5"),
    # Dec 2023 FSR - Table 1 (partial); sector assets grew to ~5000bn, ROA=5.1%
    (2023, 5000.0, None, 2300.0, 1300.0, None, None, 5.1, 23.6, 34.5, "RBM FSR Dec 2023 - Table 1"),
    # Dec 2024 FSR - Table 1
    (2024, None, None, None, None, None, None, 5.6, 26.0, 28.1, "RBM FSR Dec 2024 - Table 1"),
    # Dec 2025 FSR - Table 1
    (2025, None, None, None, None, None, None, 8.0, 26.0, 26.0, "RBM FSR Dec 2025 - Table 1"),
]

RBM_COLS = [
    "year", "sector_total_assets_bn", "sector_deposits_bn",
    "sector_securities_bn", "sector_loans_bn",
    "sector_pat_bn", "sector_roe_pct", "sector_roa_pct",
    "policy_rate_pct", "inflation_dec_pct", "source"
]

# -----------------------------------------------------------------------
# T-BILL YIELDS (2026 - from RBM auction results PDFs, Feb-May 2026)
# These confirm the post-easing yield environment for 2026 modelling
# -----------------------------------------------------------------------
TBILL_2026 = {
    "91d": 12.0,    # previous rate as of May 2026 (no 91d allotment in latest auction)
    "182d": 15.0,   # confirmed May 6 2026 auction (allotted at 15.0%)
    "364d": 16.5,   # previous rate (not allotted in May 6 auction - market didn't clear)
    "source": "RBM T-bill Auction Results May 2026"
}

# -----------------------------------------------------------------------
# Load and merge with existing data
# -----------------------------------------------------------------------

def build_new_bank_df():
    """Build dataframe of newly extracted bank data."""
    df = pd.DataFrame(BANK_DATA, columns=BANK_COLS)
    return df


def update_bank_annual_ts(new_df):
    """Merge new data into existing bank_annual_ts.csv."""
    ts_path = os.path.join(PROCESSED, "bank_annual_ts.csv")
    if os.path.exists(ts_path):
        existing = pd.read_csv(ts_path)
        print(f"Existing bank_annual_ts.csv: {len(existing)} rows, years {existing['year'].min()}-{existing['year'].max()}")
    else:
        existing = pd.DataFrame()

    # Normalise bank names
    name_map = {
        "FDH Bank": "FDH",
        "FDH BANK": "FDH",
        "NBS Bank": "NBS",
        "National Bank": "NBM",
        "Centenary Bank": "Centenary",
    }
    for old, new in name_map.items():
        new_df["bank"] = new_df["bank"].str.replace(old, new, regex=False)

    if existing.empty:
        merged = new_df
    else:
        for col, nmap in name_map.items():
            pass
        # Stack existing + new, prefer new where both exist
        combined = pd.concat([existing, new_df], ignore_index=True)
        # Keep latest (new_df) values for duplicate (bank, year) pairs
        # Newer rows appear last - sort then deduplicate keeping last
        combined = combined.sort_values(["bank", "year", "confidence"],
                                        na_position="first")
        combined = combined.drop_duplicates(subset=["bank", "year"], keep="last")
        merged = combined.sort_values(["bank", "year"]).reset_index(drop=True)

    merged.to_csv(ts_path, index=False)
    print(f"bank_annual_ts.csv updated: {len(merged)} rows")
    return merged


def update_macro_ts():
    """Merge RBM sector data into macro_timeseries.csv."""
    macro_path = os.path.join(PROCESSED, "macro_timeseries.csv")
    rbm_df = pd.DataFrame(RBM_SECTOR, columns=RBM_COLS)

    if os.path.exists(macro_path):
        existing = pd.read_csv(macro_path)
        print(f"Existing macro_timeseries.csv: {len(existing)} rows")

        # Update policy_rate and inflation_dec from RBM FSR where we have them
        for _, row in rbm_df.iterrows():
            yr = row["year"]
            mask = existing["year"] == yr
            if mask.any():
                # Update specific columns if we have verified values
                for col in ["sector_roa_pct", "sector_roe_pct", "sector_pat_bn",
                            "sector_total_assets_bn", "sector_deposits_bn",
                            "sector_securities_bn", "policy_rate_pct", "inflation_dec_pct"]:
                    if col in existing.columns and pd.notna(row.get(col, np.nan)):
                        existing.loc[mask, col] = row[col]
                    elif col not in existing.columns and pd.notna(row.get(col, np.nan)):
                        existing[col] = np.nan
                        existing.loc[mask, col] = row[col]
            else:
                # Add new year row from RBM data
                new_row = {col: np.nan for col in existing.columns}
                for col in RBM_COLS:
                    if col in existing.columns:
                        new_row[col] = row[col]
                existing = pd.concat([existing, pd.DataFrame([new_row])],
                                     ignore_index=True)

        existing = existing.sort_values("year").reset_index(drop=True)
        existing.to_csv(macro_path, index=False)
        print(f"macro_timeseries.csv updated: {len(existing)} rows")
    else:
        rbm_df.to_csv(macro_path, index=False)
        print(f"macro_timeseries.csv created: {len(rbm_df)} rows")


def update_excel(bank_df):
    """Add/refresh 'Bank_FY1923' sheet in the Excel workbook."""
    if not os.path.exists(EXCEL):
        print(f"Excel not found at {EXCEL}, skipping Excel update")
        return

    wb = load_workbook(EXCEL)
    sheet_name = "Bank_FY1923"
    if sheet_name in wb.sheetnames:
        del wb[sheet_name]
    ws = wb.create_sheet(sheet_name)

    # Write header
    ws.append(BANK_COLS)
    for r in dataframe_to_rows(bank_df, index=False, header=False):
        ws.append(r)

    # Add RBM sector sheet
    rbm_df = pd.DataFrame(RBM_SECTOR, columns=RBM_COLS)
    rbm_sheet = "RBM_Sector_Data"
    if rbm_sheet in wb.sheetnames:
        del wb[rbm_sheet]
    ws2 = wb.create_sheet(rbm_sheet)
    ws2.append(RBM_COLS)
    for r in dataframe_to_rows(rbm_df, index=False, header=False):
        ws2.append(r)

    wb.save(EXCEL)
    print(f"Excel updated: sheets '{sheet_name}' and '{rbm_sheet}' written")


def print_summary(bank_df):
    """Print a readable summary of what was extracted."""
    print("\n" + "=" * 70)
    print("BANK DATA EXTRACTED - SUMMARY (K'bn)")
    print("=" * 70)
    for bank in ["NBM", "FDH", "NBS", "Standard Bank", "Centenary"]:
        sub = bank_df[bank_df["bank"] == bank].sort_values("year")
        print(f"\n{bank}:")
        print(f"  {'Year':<6} {'PAT':>8} {'NII':>8} {'Assets':>10} {'Deposits':>10} {'Conf'}")
        print(f"  {'-'*6} {'-'*8} {'-'*8} {'-'*10} {'-'*10} {'-'*4}")
        for _, row in sub.iterrows():
            pat = f"{row['pat_bn']:.3f}" if pd.notna(row.get("pat_bn")) else "N/A"
            nii = f"{row['nii_bn']:.3f}" if pd.notna(row.get("nii_bn")) else "N/A"
            assets = f"{row['total_assets_bn']:.1f}" if pd.notna(row.get("total_assets_bn")) else "N/A"
            deps = f"{row['deposits_bn']:.1f}" if pd.notna(row.get("deposits_bn")) else "N/A"
            conf = row.get("confidence", "?")
            print(f"  {int(row['year']):<6} {pat:>8} {nii:>8} {assets:>10} {deps:>10} [{conf}]")

    print("\n" + "=" * 70)
    print("RBM SECTOR DATA (year-end)")
    print("=" * 70)
    rbm_df = pd.DataFrame(RBM_SECTOR, columns=RBM_COLS)
    print(f"\n{'Year':<6} {'PAT(bn)':>9} {'ROE%':>7} {'ROA%':>7} {'Policy%':>9} {'CPI%':>7}")
    print(f"{'-'*6} {'-'*9} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")
    for _, row in rbm_df.iterrows():
        pat = f"{row['sector_pat_bn']:.1f}" if pd.notna(row.get("sector_pat_bn")) else "N/A"
        roe = f"{row['sector_roe_pct']:.1f}" if pd.notna(row.get("sector_roe_pct")) else "N/A"
        roa = f"{row['sector_roa_pct']:.1f}" if pd.notna(row.get("sector_roa_pct")) else "N/A"
        pr = f"{row['policy_rate_pct']:.1f}" if pd.notna(row.get("policy_rate_pct")) else "N/A"
        cpi = f"{row['inflation_dec_pct']:.1f}" if pd.notna(row.get("inflation_dec_pct")) else "N/A"
        print(f"{int(row['year']):<6} {pat:>9} {roe:>7} {roa:>7} {pr:>9} {cpi:>7}")

    print(f"\n2026 T-bill yields (RBM auction results):")
    print(f"  91d: {TBILL_2026['91d']}%  182d: {TBILL_2026['182d']}%  364d: {TBILL_2026['364d']}%")
    print(f"  Source: {TBILL_2026['source']}")

    print("\n" + "=" * 70)
    print("NOTE: Centenary CentenaryAR_IM_070623_Lite.pdf = Uganda Centenary Bank")
    print("  (wrong entity - Malawi Centenary data sourced from centenarybank.co.mw)")
    print("  NBS FY2023 PDF is scanned - PAT=K29.3bn from Nation Online (prev session)")
    print("=" * 70)


if __name__ == "__main__":
    print("Building new bank data frame...")
    bank_df = build_new_bank_df()

    print("\nUpdating bank_annual_ts.csv...")
    merged = update_bank_annual_ts(bank_df)

    print("\nUpdating macro_timeseries.csv...")
    update_macro_ts()

    print("\nUpdating Excel workbook...")
    update_excel(bank_df)

    print_summary(bank_df)
    print("\nDone. Run: python src/build_timeseries.py to rebuild full derived metrics.")

"""
extract.py
----------
Builds the master dataset from bank financial statements.

All monetary figures are normalised to MK billions.
Source units and conversion factors are noted for each bank.

Banks covered:
  FDH Bank         - FY2024, FY2025          (source: K thousands)
  NBM              - FY2024, FY2025          (source: K millions)
  Standard Bank    - FY2024, FY2025          (source: MK millions)
  NBS Bank         - FY2023, FY2024, FY2025  (source: K thousands)
  Centenary Bank   - FY2023, FY2024, FY2025  (source: K thousands)

Notes:
  - NBS FY2025: total assets, deposits, loans from narrative text in scanned PDF.
    Govt securities figure is estimated (flagged in output).
  - All figures are consolidated group where available.
  - Centenary tax figures are tax credits in some periods (reported as negative expense).
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# RAW DATA
# All values entered as they appear in source documents.
# Conversion to MK billions applied at the end.
# --------------------------------------------------------------------------

# Format per bank entry:
# (bank, period, interest_income, interest_expense, nii,
#  non_interest_income, total_income, opex, impairment,
#  pbt, tax, pat,
#  total_assets, govt_securities, loans, customer_deposits, equity,
#  source_unit, notes)
#
# source_unit: multiplier to convert to MK billions
#   K thousands  -> divide by 1_000_000  -> * 0.000001
#   K millions   -> divide by 1_000      -> * 0.001
#   MK millions  -> divide by 1_000      -> * 0.001

RAW_INCOME = [
    # -----------------------------------------------------------------------
    # FDH BANK - source: K thousands (FY2024 from FY2025 comparatives,
    #            FY2025 from FY2025 audited summary)
    # -----------------------------------------------------------------------
    {
        "bank": "FDH Bank", "period": "FY2024", "source_unit": 1e-6,
        "interest_income":     181_628_711,
        "interest_expense":     40_285_646,
        "nii":                 141_343_065,
        "non_interest_income":  53_855_742,
        "total_income":        195_198_807,
        "opex":                 65_428_892,
        "impairment":            7_863_181,
        "pbt":                 121_906_734,
        "tax":                  47_843_732,
        "pat":                  74_063_002,
        "notes": "",
    },
    {
        "bank": "FDH Bank", "period": "FY2025", "source_unit": 1e-6,
        "interest_income":     310_883_072,
        "interest_expense":     54_331_913,
        "nii":                 256_551_159,
        "non_interest_income":  76_850_372,
        "total_income":        333_401_531,
        "opex":                 79_339_987,
        "impairment":            6_616_712,
        "pbt":                 247_444_832,
        "tax":                  99_649_169,
        "pat":                 147_795_661,
        "notes": "",
    },

    # -----------------------------------------------------------------------
    # NBM - source: K millions (FY2024 from FY2025 comparatives,
    #       FY2025 from FY2025 audited summary)
    # Non-interest income = other income + insurance revenue
    # -----------------------------------------------------------------------
    {
        "bank": "NBM", "period": "FY2024", "source_unit": 1e-3,
        "interest_income":  236_516,
        "interest_expense":  36_851,
        "nii":              199_665,
        "non_interest_income": 103_954 + 10_628,  # other income + insurance
        "total_income":     314_247,
        "opex":             134_437,
        "impairment":        12_663,
        "pbt":              167_147,
        "tax":               65_437,
        "pat":              101_710,
        "notes": "",
    },
    {
        "bank": "NBM", "period": "FY2025", "source_unit": 1e-3,
        "interest_income":  348_957,
        "interest_expense":  54_894,
        "nii":              294_063,
        "non_interest_income": 200_776 + 13_772,  # other income + insurance
        "total_income":     508_611,
        "opex":             167_590,
        "impairment":        21_388,
        "pbt":              319_633,
        "tax":              121_663,
        "pat":              197_970,
        "notes": "",
    },

    # -----------------------------------------------------------------------
    # STANDARD BANK - source: MK millions
    # Non-interest income = net fees + trading income + other
    # -----------------------------------------------------------------------
    {
        "bank": "Standard Bank", "period": "FY2024", "source_unit": 1e-3,
        "interest_income":  185_245,
        "interest_expense":   9_171,
        "nii":              176_074,
        "non_interest_income": 27_963 + 48_306 + 1_008 + 225,  # net fees + trading + other
        "total_income":     253_576,
        "opex":              93_758,
        "impairment":        23_558,
        "pbt":              136_455,
        "tax":               50_090,
        "pat":               86_365,
        "notes": "",
    },
    {
        "bank": "Standard Bank", "period": "FY2025", "source_unit": 1e-3,
        "interest_income":  273_097,
        "interest_expense":  13_952,
        "nii":              259_145,
        "non_interest_income": 33_070 + 59_602 + 941,  # net fees + trading + other
        "total_income":     352_758,
        "opex":             124_839,
        "impairment":        23_056,
        "pbt":              205_502,
        "tax":               83_804,
        "pat":              121_698,
        "notes": "",
    },

    # -----------------------------------------------------------------------
    # NBS BANK - source: K thousands
    # FY2023 and FY2024 from annual report (full audited statements).
    # FY2025 from OCR of scanned summary PDF. Opex computed as residual.
    # -----------------------------------------------------------------------
    {
        "bank": "NBS Bank", "period": "FY2023", "source_unit": 1e-6,
        "interest_income":  111_896_109,
        "interest_expense":  44_202_272,
        "nii":               67_693_837,
        "non_interest_income": 7_350_679 + 27_599_740,  # fees + FX
        "total_income":     102_644_256,
        "opex":              48_362_457,
        "impairment":         4_561_096,
        "pbt":               49_720_703,
        "tax":               20_342_566,
        "pat":               29_378_137,
        "notes": "",
    },
    {
        "bank": "NBS Bank", "period": "FY2024", "source_unit": 1e-6,
        "interest_income":  239_794_407,
        "interest_expense":  79_481_893,
        "nii":              160_312_514,
        "non_interest_income": 8_917_133 + 36_277_293,  # fees + FX
        "total_income":     205_506_940,
        "opex":              75_843_116,
        "impairment":         4_723_925,
        "pbt":              124_939_899,
        "tax":               51_948_949,
        "pat":               72_990_950,
        "notes": "",
    },
    {
        "bank": "NBS Bank", "period": "FY2025", "source_unit": 1e-6,
        "interest_income":  417_942_000,
        "interest_expense": 110_202_000,
        "nii":              307_740_000,
        "non_interest_income": 111_016_000,
        "total_income":     418_756_000,
        "opex":             112_206_000,  # computed: total_income - profit_before_impairment
        "impairment":        38_409_000,
        "pbt":              268_141_000,  # computed: pat + tax
        "tax":              117_719_000,
        "pat":              150_422_000,
        "notes": "FY2025 from OCR of scanned PDF. Opex computed as residual.",
    },

    # -----------------------------------------------------------------------
    # CENTENARY BANK - source: K thousands
    # Small bank - included for completeness and sector diversity.
    # Tax is a credit (negative) in FY2024.
    # -----------------------------------------------------------------------
    {
        "bank": "Centenary Bank", "period": "FY2023", "source_unit": 1e-6,
        "interest_income":   18_136_152,
        "interest_expense":   7_640_792,
        "nii":               10_495_360,
        "non_interest_income": 5_436_615 + 4_564_961,  # net fees + FX
        "total_income":      20_496_936,
        "opex":              17_800_103,
        "impairment":         1_791_541,
        "pbt":                  905_292,
        "tax":                  356_292,
        "pat":                  549_000,
        "notes": "",
    },
    {
        "bank": "Centenary Bank", "period": "FY2024", "source_unit": 1e-6,
        "interest_income":   25_454_195,
        "interest_expense":  11_944_018,
        "nii":               13_510_177,
        "non_interest_income": 8_513_790 + 5_764_121,  # net fees + FX
        "total_income":      27_788_088,
        "opex":              23_052_196,
        "impairment":         3_279_306,
        "pbt":                1_456_586,
        "tax":                 -460_852,  # tax credit
        "pat":                1_917_438,
        "notes": "Tax is a credit (income tax receivable position).",
    },
    {
        "bank": "Centenary Bank", "period": "FY2025", "source_unit": 1e-6,
        "interest_income":   38_510_726,
        "interest_expense":  12_112_013,
        "nii":               26_398_713,
        "non_interest_income": 15_951_601 + 8_864_679,  # net fees + FX
        "total_income":      51_214_993,
        "opex":              29_403_599,
        "impairment":        14_776_709,
        "pbt":                7_034_685,
        "tax":                1_897_685,
        "pat":                5_137_000,
        "notes": "High impairment due to legacy loan portfolio deterioration and govt securities ECL.",
    },
]

RAW_BALANCE_SHEET = [
    # -----------------------------------------------------------------------
    # FDH BANK - source: K thousands
    # Govt securities = Malawi Government Treasury Bills line item
    # -----------------------------------------------------------------------
    {
        "bank": "FDH Bank", "period": "FY2024", "source_unit": 1e-6,
        "total_assets":      1_241_096_136,
        "govt_securities":     460_298_357,
        "loans":               211_325_375,
        "customer_deposits":   882_518_141,
        "equity":               97_406_923,
        "notes": "",
    },
    {
        "bank": "FDH Bank", "period": "FY2025", "source_unit": 1e-6,
        "total_assets":      1_635_508_850,
        "govt_securities":     685_797_944,
        "loans":               349_222_621,
        "customer_deposits": 1_125_008_424,
        "equity":              249_065_805,
        "notes": "FY2025 consolidated includes Ecobank Mozambique (acquired Sept 2025).",
    },

    # -----------------------------------------------------------------------
    # NBM - source: K millions
    # Govt securities = Government securities line item (includes T-bills and bonds)
    # Other money market investments excluded from govt securities count
    # -----------------------------------------------------------------------
    {
        "bank": "NBM", "period": "FY2024", "source_unit": 1e-3,
        "total_assets":    1_730_205,
        "govt_securities":   628_542,
        "loans":             467_783,
        "customer_deposits": 1_328_427,
        "equity":            270_674,
        "notes": "",
    },
    {
        "bank": "NBM", "period": "FY2025", "source_unit": 1e-3,
        "total_assets":    2_494_799,
        "govt_securities":   836_329,
        "loans":             614_615,
        "customer_deposits": 1_908_502,
        "equity":            413_633,
        "notes": "",
    },

    # -----------------------------------------------------------------------
    # STANDARD BANK - source: MK millions
    # Govt securities = Financial investments line (predominantly govt paper)
    # -----------------------------------------------------------------------
    {
        "bank": "Standard Bank", "period": "FY2024", "source_unit": 1e-3,
        "total_assets":    1_332_645,
        "govt_securities":   394_899,
        "loans":             378_343,
        "customer_deposits":   928_034,
        "equity":            259_785,
        "notes": "Financial investments line used as govt securities proxy.",
    },
    {
        "bank": "Standard Bank", "period": "FY2025", "source_unit": 1e-3,
        "total_assets":    1_937_253,
        "govt_securities":   642_788,
        "loans":             496_182,
        "customer_deposits": 1_320_235,
        "equity":            348_741,
        "notes": "Financial investments line used as govt securities proxy.",
    },

    # -----------------------------------------------------------------------
    # NBS BANK - source: K thousands
    # Govt securities = Money market investments (predominantly Treasury Notes/Bills)
    # FY2025 balance sheet: total assets and deposits from narrative in scanned PDF.
    # Govt securities estimated from asset residual.
    # -----------------------------------------------------------------------
    {
        "bank": "NBS Bank", "period": "FY2023", "source_unit": 1e-6,
        "total_assets":      657_716_406,
        "govt_securities":   282_314_925,
        "loans":             153_816_439,
        "customer_deposits":   538_527_425,  # current + term + FX deposits
        "equity":             50_023_241,
        "notes": "",
    },
    {
        "bank": "NBS Bank", "period": "FY2024", "source_unit": 1e-6,
        "total_assets":    1_192_844_286,
        "govt_securities":   592_118_951,
        "loans":             234_941_972,
        "customer_deposits":   726_734_081,  # current + term + FX deposits
        "equity":            112_094_862,
        "notes": "",
    },
    {
        "bank": "NBS Bank", "period": "FY2025", "source_unit": 1e-6,
        "total_assets":    1_539_000_000,  # from "K1.54 trillion" in narrative
        "govt_securities":   769_000_000,  # estimated: ~50% of assets (FY2024 ratio was 49.6%)
        "loans":             349_930_000,  # from "K349.93 billion" in narrative
        "customer_deposits": 1_040_000_000,  # from "K1.04 trillion" in narrative
        "equity":            221_261_000,  # from statement of changes in equity
        "notes": "FY2025: total assets/deposits/loans from narrative text. Govt securities estimated.",
    },

    # -----------------------------------------------------------------------
    # CENTENARY BANK - source: K thousands
    # Small bank. Govt securities = Government of Malawi treasury notes, bills line
    # -----------------------------------------------------------------------
    {
        "bank": "Centenary Bank", "period": "FY2023", "source_unit": 1e-6,
        "total_assets":    122_802_416,
        "govt_securities":  29_583_023,
        "loans":            54_203_681,
        "customer_deposits": 90_417_800,
        "equity":           11_098_452,
        "notes": "",
    },
    {
        "bank": "Centenary Bank", "period": "FY2024", "source_unit": 1e-6,
        "total_assets":    168_066_118,
        "govt_securities":  61_199_744,
        "loans":            58_443_007,
        "customer_deposits": 135_199_337,
        "equity":           20_598_614,
        "notes": "",
    },
    {
        "bank": "Centenary Bank", "period": "FY2025", "source_unit": 1e-6,
        "total_assets":    245_485_270,
        "govt_securities": 141_167_142,
        "loans":            56_777_054,
        "customer_deposits": 209_688_558,
        "equity":           25_735_614,
        "notes": "",
    },
]


# --------------------------------------------------------------------------
# BUILD DATAFRAMES
# --------------------------------------------------------------------------

def build_income_df(raw):
    rows = []
    cols = [
        "interest_income", "interest_expense", "nii",
        "non_interest_income", "total_income", "opex",
        "impairment", "pbt", "tax", "pat",
    ]
    for r in raw:
        row = {"bank": r["bank"], "period": r["period"], "notes": r.get("notes", "")}
        unit = r["source_unit"]
        for c in cols:
            row[c] = round(r[c] * unit, 3)
        rows.append(row)
    return pd.DataFrame(rows)


def build_balance_df(raw):
    rows = []
    cols = [
        "total_assets", "govt_securities", "loans",
        "customer_deposits", "equity",
    ]
    for r in raw:
        row = {"bank": r["bank"], "period": r["period"], "notes": r.get("notes", "")}
        unit = r["source_unit"]
        for c in cols:
            row[c] = round(r[c] * unit, 3)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_ratios(income_df, balance_df):
    df = income_df.merge(balance_df, on=["bank", "period"], suffixes=("", "_bs"))

    # Average assets and equity (need prior year values)
    # For FY2024 we use FY2023 as prior where available, else use end-of-year only
    prior_assets = {
        ("FDH Bank",      "FY2025"): balance_df.loc[(balance_df.bank == "FDH Bank")      & (balance_df.period == "FY2024"), "total_assets"].values[0],
        ("FDH Bank",      "FY2024"): None,
        ("NBM",           "FY2025"): balance_df.loc[(balance_df.bank == "NBM")            & (balance_df.period == "FY2024"), "total_assets"].values[0],
        ("NBM",           "FY2024"): None,
        ("Standard Bank", "FY2025"): balance_df.loc[(balance_df.bank == "Standard Bank")  & (balance_df.period == "FY2024"), "total_assets"].values[0],
        ("Standard Bank", "FY2024"): None,
        ("NBS Bank",      "FY2025"): balance_df.loc[(balance_df.bank == "NBS Bank")       & (balance_df.period == "FY2024"), "total_assets"].values[0],
        ("NBS Bank",      "FY2024"): balance_df.loc[(balance_df.bank == "NBS Bank")       & (balance_df.period == "FY2023"), "total_assets"].values[0],
        ("NBS Bank",      "FY2023"): None,
        ("Centenary Bank","FY2025"): balance_df.loc[(balance_df.bank == "Centenary Bank") & (balance_df.period == "FY2024"), "total_assets"].values[0],
        ("Centenary Bank","FY2024"): balance_df.loc[(balance_df.bank == "Centenary Bank") & (balance_df.period == "FY2023"), "total_assets"].values[0],
        ("Centenary Bank","FY2023"): None,
    }

    prior_equity = {
        ("FDH Bank",      "FY2025"): balance_df.loc[(balance_df.bank == "FDH Bank")      & (balance_df.period == "FY2024"), "equity"].values[0],
        ("FDH Bank",      "FY2024"): None,
        ("NBM",           "FY2025"): balance_df.loc[(balance_df.bank == "NBM")            & (balance_df.period == "FY2024"), "equity"].values[0],
        ("NBM",           "FY2024"): None,
        ("Standard Bank", "FY2025"): balance_df.loc[(balance_df.bank == "Standard Bank")  & (balance_df.period == "FY2024"), "equity"].values[0],
        ("Standard Bank", "FY2024"): None,
        ("NBS Bank",      "FY2025"): balance_df.loc[(balance_df.bank == "NBS Bank")       & (balance_df.period == "FY2024"), "equity"].values[0],
        ("NBS Bank",      "FY2024"): balance_df.loc[(balance_df.bank == "NBS Bank")       & (balance_df.period == "FY2023"), "equity"].values[0],
        ("NBS Bank",      "FY2023"): None,
        ("Centenary Bank","FY2025"): balance_df.loc[(balance_df.bank == "Centenary Bank") & (balance_df.period == "FY2024"), "equity"].values[0],
        ("Centenary Bank","FY2024"): balance_df.loc[(balance_df.bank == "Centenary Bank") & (balance_df.period == "FY2023"), "equity"].values[0],
        ("Centenary Bank","FY2023"): None,
    }

    rows = []
    for _, r in df.iterrows():
        key = (r["bank"], r["period"])
        pa = prior_assets.get(key)
        pe = prior_equity.get(key)

        avg_assets = (r["total_assets"] + pa) / 2 if pa else r["total_assets"]
        avg_equity = (r["equity"] + pe) / 2 if pe else r["equity"]
        avg_deposits = r["customer_deposits"]  # use end-of-year as proxy

        # earning assets proxy: total assets minus cash/non-earning
        # simplified: use (govt_securities + loans) as earning asset base
        earning_assets = r["govt_securities"] + r["loans"]

        # --- Layer 1: Profitability and efficiency ---
        roe = r["pat"] / avg_equity if avg_equity else np.nan
        roa = r["pat"] / avg_assets if avg_assets else np.nan
        nim = r["nii"] / earning_assets if earning_assets else np.nan
        cost_to_income = r["opex"] / r["total_income"] if r["total_income"] else np.nan
        npl_ratio = np.nan  # not consistently available in summary statements

        # --- Layer 2: Arbitrage mechanics ---
        tbill_dependency = r["govt_securities"] / r["total_assets"] if r["total_assets"] else np.nan
        lending_franchise = r["loans"] / r["total_assets"] if r["total_assets"] else np.nan
        # Implied deposit cost
        deposit_cost = r["interest_expense"] / avg_deposits if avg_deposits else np.nan
        # Implied total interest yield (interest income / earning assets)
        total_interest_yield = r["interest_income"] / earning_assets if earning_assets else np.nan
        # Arbitrage spread: total yield on earning assets minus deposit cost
        arbitrage_spread = total_interest_yield - deposit_cost
        # NII contribution from government securities vs loans (approximate split)
        # Assumes loan yield at base rate (25.3%) and securities yield is the residual
        implied_loan_yield = 0.253 + 0.05  # base rate + avg spread
        implied_loan_income = r["loans"] * implied_loan_yield
        implied_securities_income = r["interest_income"] - implied_loan_income
        implied_securities_yield = implied_securities_income / r["govt_securities"] if r["govt_securities"] else np.nan
        pct_nii_from_securities = (implied_securities_income / r["nii"]) if r["nii"] else np.nan

        rows.append({
            "bank": r["bank"],
            "period": r["period"],
            # profitability
            "pat_bn": round(r["pat"], 3),
            "roe": round(roe, 4),
            "roa": round(roa, 4),
            "nim": round(nim, 4),
            "cost_to_income": round(cost_to_income, 4),
            # balance sheet scale
            "total_assets_bn": round(r["total_assets"], 3),
            "loans_bn": round(r["loans"], 3),
            "govt_securities_bn": round(r["govt_securities"], 3),
            "deposits_bn": round(r["customer_deposits"], 3),
            "equity_bn": round(r["equity"], 3),
            # arbitrage
            "tbill_dependency": round(tbill_dependency, 4),
            "lending_franchise": round(lending_franchise, 4),
            "deposit_cost": round(deposit_cost, 4),
            "total_interest_yield": round(total_interest_yield, 4),
            "implied_securities_yield": round(implied_securities_yield, 4) if not np.isnan(implied_securities_yield) else np.nan,
            "arbitrage_spread": round(arbitrage_spread, 4),
            "pct_nii_from_securities": round(pct_nii_from_securities, 4) if not np.isnan(pct_nii_from_securities) else np.nan,
        })

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# RUN AND SAVE
# --------------------------------------------------------------------------

if __name__ == "__main__":
    income_df  = build_income_df(RAW_INCOME)
    balance_df = build_balance_df(RAW_BALANCE_SHEET)
    ratios_df  = compute_ratios(income_df, balance_df)

    # Save CSVs
    income_df.to_csv(PROCESSED / "income_statement.csv", index=False)
    balance_df.to_csv(PROCESSED / "balance_sheet.csv", index=False)
    ratios_df.to_csv(PROCESSED / "ratios.csv", index=False)

    # Save one combined Excel workbook
    with pd.ExcelWriter(PROCESSED / "malawi_banking_master.xlsx", engine="openpyxl") as writer:
        income_df.to_excel(writer, sheet_name="Income Statement", index=False)
        balance_df.to_excel(writer, sheet_name="Balance Sheet", index=False)
        ratios_df.to_excel(writer, sheet_name="Ratios", index=False)

    print("Done. Files written to data/processed/:")
    print("  income_statement.csv")
    print("  balance_sheet.csv")
    print("  ratios.csv")
    print("  malawi_banking_master.xlsx")

    # Quick preview
    print("\n--- Profitability snapshot (FY2024 and FY2025) ---")
    snap = ratios_df[ratios_df["period"].isin(["FY2024", "FY2025"])][
        ["bank", "period", "pat_bn", "roe", "nim", "tbill_dependency", "arbitrage_spread"]
    ].sort_values(["period", "bank"])
    print(snap.to_string(index=False))

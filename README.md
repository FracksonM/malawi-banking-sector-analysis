# Malawi Banking Sector Analysis

> Why did Malawian banks record their most profitable years in history during one of the worst economic periods in the country's recent memory — and what does that tell us about the structure of the banking sector?

## The Argument

Malawian banks profited from a government fiscal crisis through sovereign debt arbitrage. This project quantifies how much, identifies which banks were most exposed to that model, and models what happens to sector profitability when the macro environment normalises.

The mechanism: banks were not lending to businesses and households at scale. They were buying government treasury bills and bonds yielding 26–37%, funded by deposits costing 4–8%. A spread of 20–30 percentage points, guaranteed, risk-free, backed by the sovereign. The question is how dependent each bank was on that model — and how sustainable it is when rates eventually fall.

## Banks Covered

| Bank | FY2023 | HY2024 | FY2024 | HY2025 | FY2025 | Annual Report |
|------|--------|--------|--------|--------|--------|---------------|
| National Bank of Malawi (NBM) | — | — | ✓ | — | ✓ | ✓ 186pp |
| Standard Bank Malawi | — | ✓ | ✓ | ✓ | ✓ | ✓ 104pp |
| FDH Bank | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ 147pp |
| NBS Bank | — | ✓ | ✓ | ✓ | ✓ | ✓ 143pp |
| Centenary Bank | — | — | ✓ | — | ✓ | — |

Sector-level: RBM Financial Institutions Annual Report 2024 (51pp)

## Project Structure

```
malawi-banking-sector-analysis/
├── data/
│   ├── raw/            ← source PDFs (annual reports, summary financials)
│   └── processed/      ← extracted CSVs and structured data
├── src/
│   ├── extract.py      ← PDF → structured data pipeline
│   ├── metrics.py      ← ratio calculations (NIM, ROE, T-bill dependency, etc.)
│   └── scenarios.py    ← rate normalisation scenario models
├── app/
│   └── main.py         ← Streamlit dashboard
├── outputs/            ← charts, tables, exports
├── requirements.txt
└── README.md
```

## Analytical Agenda

**Layer 1 — What happened?**
Profitability (ROE, ROA, PAT), efficiency (cost-to-income), asset quality (NPL ratio), capital strength, and NIM for each bank across 2024 and 2025.

**Layer 2 — Why did it happen?**
T-bill dependency ratio (govt securities / total assets), decomposition of net interest income into securities vs. loans, implied yield on government securities portfolio, effective deposit cost, and the arbitrage spread.

**Layer 3 — What does it mean going forward?**
Rate normalisation scenarios: if the RBM policy rate falls from 26% to 20%, 15%, or 10%, what happens to NIM and PAT for each bank? Which banks built real lending franchises? Which are structurally exposed to rate compression?

## Key Metrics

- Net Interest Margin (NIM)
- Return on Equity (ROE) and Return on Assets (ROA)
- T-bill Dependency Ratio = Govt Securities / Total Assets
- Lending Franchise Ratio = Loans / Total Assets
- Implied Govt Securities Yield = Interest Income on Securities / Avg Securities Book
- Effective Deposit Cost = Interest Expense / Avg Customer Deposits
- Arbitrage Spread = Implied Securities Yield − Effective Deposit Cost
- Cost-to-Income Ratio
- NPL Ratio (where available)

## Setup

```bash
pip install -r requirements.txt
```

To run the dashboard:
```bash
streamlit run app/main.py
```

## Macro Context

- RBM Policy Rate: 26% (held flat throughout 2024 and 2025)
- Annual headline inflation: ~32% (2024), ~28% (2025)
- GDP growth: ~1.8% (2024), ~2.8% (2025) — well below population growth
- Exchange rate: MK1,749/USD (stable 2024–2025)
- Public debt: elevated; fiscal consolidation underway

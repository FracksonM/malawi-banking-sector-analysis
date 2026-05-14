"""
app/main.py
-----------
Streamlit dashboard - Malawi Banking Sector Analysis
FY2024 / FY2025 cross-bank comparison

Tabs:
  1. Overview      - sector KPIs and PAT growth
  2. Profitability - ROE, ROA, NIM, cost-to-income per bank
  3. Arbitrage     - T-bill dependency, lending franchise, spread anatomy
  4. Rate Scenarios - what happens when RBM cuts rates

Run: streamlit run app/main.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ---------------------------------------------------------------------------
# Page config - must be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Malawi Banking Sector",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Colour palette - consistent with visuals.py
# ---------------------------------------------------------------------------
BANK_COLOURS = {
    "NBM":            "#1a6faf",
    "Standard Bank":  "#e07b00",
    "FDH Bank":       "#2a9d4e",
    "NBS Bank":       "#c0392b",
    "Centenary Bank": "#7b5ea7",
}

PERIOD_COLOURS = {
    "FY2024": "#5b9bd5",
    "FY2025": "#e85d04",
}

SCENARIO_ORDER = [
    "Base (26%)",
    "Mild cut (22%)",
    "Moderate (18%)",
    "Significant (14%)",
    "Normalised (10%)",
]

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


@st.cache_data
def load_data():
    paths = {
        "income":    PROCESSED / "income_statement.csv",
        "balance":   PROCESSED / "balance_sheet.csv",
        "ratios":    PROCESSED / "ratios.csv",
        "scenarios": PROCESSED / "scenarios.csv",
    }
    missing = [k for k, p in paths.items() if not p.exists()]
    if missing:
        return None, None, None, None

    income    = pd.read_csv(paths["income"])
    balance   = pd.read_csv(paths["balance"])
    ratios    = pd.read_csv(paths["ratios"])
    scenarios = pd.read_csv(paths["scenarios"])

    # Convert ratio columns to percentage display where helpful
    for col in ["roe", "roa", "nim", "cost_to_income",
                "tbill_dependency", "lending_franchise",
                "deposit_cost", "implied_securities_yield",
                "arbitrage_spread", "pct_nii_from_securities"]:
        if col in ratios.columns:
            ratios[col + "_pct"] = (ratios[col] * 100).round(2)

    for col in ["delta_nii_pct", "delta_pat_pct", "baseline_roe", "new_roe",
                "tbill_dependency"]:
        if col in scenarios.columns:
            scenarios[col + "_display"] = (scenarios[col] * 100).round(1)

    return income, balance, ratios, scenarios


income, balance, ratios, scenarios = load_data()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fmt_bn(x, suffix=" bn"):
    """Format a MK billion value nicely."""
    return f"MK {x:,.1f}{suffix}"


def fmt_pct(x):
    return f"{x:.1f}%"


def sector_kpis(ratios_df, income_df, period="FY2025"):
    """Return a dict of sector-wide KPIs for the given period."""
    r = ratios_df[ratios_df.period == period]
    i = income_df[income_df.period == period]
    return {
        "num_banks":       len(r),
        "total_pat":       i["pat"].sum(),
        "total_assets":    r["total_assets_bn"].sum(),
        "total_deposits":  r["deposits_bn"].sum(),
        "total_loans":     r["loans_bn"].sum(),
        "total_securities":r["govt_securities_bn"].sum(),
        "avg_roe":         r["roe"].mean() * 100,
        "avg_nim":         r["nim"].mean() * 100,
        "avg_cir":         r["cost_to_income"].mean() * 100,
        "avg_tbill_dep":   r["tbill_dependency"].mean() * 100,
        "avg_lending_fran":r["lending_franchise"].mean() * 100,
    }


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Malawi Banking Sector")
    st.markdown("*FY2024 / FY2025 Analysis*")
    st.divider()

    if ratios is not None:
        all_banks   = sorted(ratios["bank"].unique().tolist())
        all_periods = sorted(ratios["period"].unique().tolist())

        banks   = st.multiselect("Banks",   all_banks,   default=all_banks)
        periods = st.multiselect("Period",  all_periods, default=all_periods)
    else:
        st.warning("Processed data not found. Run `src/extract.py` first.")
        banks, periods = [], []

    st.divider()
    st.markdown(
        "**Central Question**\n\n"
        "Why did Malawian banks record their most profitable years in history "
        "during one of the worst economic periods in the country's recent memory?"
    )
    st.markdown(
        "**Macro Context**\n\n"
        "- RBM policy rate: 26%\n"
        "- Inflation: 28-32%\n"
        "- GDP growth: ~2%\n"
        "- MK/USD: ~1,749\n"
        "- GDP (nominal): ~MK 14 trillion"
    )


# ---------------------------------------------------------------------------
# Guard: no data
# ---------------------------------------------------------------------------
if ratios is None:
    st.error("No processed data found. Run `python src/extract.py` to generate the data files.")
    st.stop()

# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
st.markdown("# Malawi Banking Sector Analysis")
st.markdown(
    "Five banks. Two years. One uncomfortable question: **who was actually building a bank, "
    "and who was just running a T-bill fund on depositors' money?**"
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Overview",
    "📊 Profitability",
    "🏦 T-bill Arbitrage",
    "📉 Rate Scenarios",
])


# =============================================================================
# TAB 1: OVERVIEW
# =============================================================================
with tab1:
    st.subheader("Sector at a Glance - FY2025")

    kpi25 = sector_kpis(ratios, income, "FY2025")
    kpi24 = sector_kpis(ratios, income, "FY2024")

    c1, c2, c3, c4, c5 = st.columns(5)
    pat_growth = (kpi25["total_pat"] / kpi24["total_pat"] - 1) * 100
    c1.metric("Total Sector PAT",
              fmt_bn(kpi25["total_pat"]),
              f"+{pat_growth:.0f}% vs FY2024")
    c2.metric("Avg ROE",
              fmt_pct(kpi25["avg_roe"]),
              f"{kpi25['avg_roe'] - kpi24['avg_roe']:+.1f}pp vs FY2024")
    c3.metric("Avg NIM",
              fmt_pct(kpi25["avg_nim"]),
              f"{kpi25['avg_nim'] - kpi24['avg_nim']:+.1f}pp vs FY2024")
    c4.metric("Avg T-bill Dependency",
              fmt_pct(kpi25["avg_tbill_dep"]),
              f"{kpi25['avg_tbill_dep'] - kpi24['avg_tbill_dep']:+.1f}pp vs FY2024")
    c5.metric("Avg Lending Franchise",
              fmt_pct(kpi25["avg_lending_fran"]),
              f"{kpi25['avg_lending_fran'] - kpi24['avg_lending_fran']:+.1f}pp vs FY2024")

    st.divider()

    # -- PAT growth bar chart --
    st.markdown("### Profit After Tax - FY2024 vs FY2025 (MK billions)")
    df_pat = income[income["bank"].isin(banks) & income["period"].isin(periods)].copy()
    fig_pat = px.bar(
        df_pat,
        x="bank", y="pat", color="period", barmode="group",
        color_discrete_map=PERIOD_COLOURS,
        text=df_pat["pat"].apply(lambda x: f"MK {x:.1f}bn"),
        labels={"pat": "PAT (MK bn)", "bank": "", "period": ""},
    )
    fig_pat.update_traces(textposition="outside")
    fig_pat.update_layout(
        plot_bgcolor="white",
        yaxis_title="MK billions",
        legend_title="",
        height=420,
    )
    st.plotly_chart(fig_pat, use_container_width=True)

    st.divider()

    # -- Income waterfall: sector FY2024 -> FY2025 --
    st.markdown("### How the Sector Made Its Money (FY2025, MK bn)")
    col_a, col_b = st.columns(2)

    with col_a:
        # Stacked income decomposition
        df_income25 = income[
            income["bank"].isin(banks) & (income["period"] == "FY2025")
        ].copy()
        fig_income = go.Figure()
        fig_income.add_trace(go.Bar(
            name="Net Interest Income",
            x=df_income25["bank"],
            y=df_income25["nii"],
            marker_color="#1a6faf",
        ))
        fig_income.add_trace(go.Bar(
            name="Non-Interest Income",
            x=df_income25["bank"],
            y=df_income25["non_interest_income"],
            marker_color="#e07b00",
        ))
        fig_income.update_layout(
            barmode="stack",
            title="Total Income Composition (FY2025)",
            yaxis_title="MK billions",
            plot_bgcolor="white",
            legend_title="",
            height=380,
        )
        st.plotly_chart(fig_income, use_container_width=True)

    with col_b:
        # NII vs opex vs PAT
        df_plsummary = income[
            income["bank"].isin(banks) & (income["period"] == "FY2025")
        ].copy()
        fig_pl = go.Figure()
        fig_pl.add_trace(go.Bar(
            name="NII",
            x=df_plsummary["bank"],
            y=df_plsummary["nii"],
            marker_color="#2a9d4e",
        ))
        fig_pl.add_trace(go.Bar(
            name="Opex",
            x=df_plsummary["bank"],
            y=-df_plsummary["opex"],
            marker_color="#e74c3c",
        ))
        fig_pl.add_trace(go.Bar(
            name="Impairment",
            x=df_plsummary["bank"],
            y=-df_plsummary["impairment"],
            marker_color="#f39c12",
        ))
        fig_pl.add_trace(go.Bar(
            name="PAT",
            x=df_plsummary["bank"],
            y=df_plsummary["pat"],
            marker_color="#1a6faf",
        ))
        fig_pl.update_layout(
            barmode="overlay",
            title="NII vs Costs vs PAT (FY2025)",
            yaxis_title="MK billions",
            plot_bgcolor="white",
            legend_title="",
            height=380,
        )
        st.plotly_chart(fig_pl, use_container_width=True)

    st.divider()

    # Sector balance sheet snapshot
    st.markdown("### Sector Balance Sheet Composition (FY2025, MK bn)")
    df_bal25 = balance[
        balance["bank"].isin(banks) & (balance["period"] == "FY2025")
    ].copy()

    fig_bs = go.Figure()
    fig_bs.add_trace(go.Bar(
        name="Govt Securities",
        x=df_bal25["bank"],
        y=df_bal25["govt_securities"],
        marker_color="#c0392b",
    ))
    fig_bs.add_trace(go.Bar(
        name="Loans",
        x=df_bal25["bank"],
        y=df_bal25["loans"],
        marker_color="#2a9d4e",
    ))
    fig_bs.add_trace(go.Bar(
        name="Other Assets",
        x=df_bal25["bank"],
        y=df_bal25["total_assets"] - df_bal25["govt_securities"] - df_bal25["loans"],
        marker_color="#bdc3c7",
    ))
    fig_bs.update_layout(
        barmode="stack",
        title="Asset Mix by Bank",
        yaxis_title="MK billions",
        plot_bgcolor="white",
        legend_title="",
        height=400,
    )
    st.plotly_chart(fig_bs, use_container_width=True)


# =============================================================================
# TAB 2: PROFITABILITY
# =============================================================================
with tab2:
    st.subheader("Profitability & Efficiency")

    df_r = ratios[ratios["bank"].isin(banks) & ratios["period"].isin(periods)].copy()

    # Row 1: ROE and ROA
    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            df_r, x="bank", y="roe_pct", color="period", barmode="group",
            color_discrete_map=PERIOD_COLOURS,
            title="Return on Equity (%)",
            labels={"roe_pct": "ROE (%)", "bank": "", "period": ""},
            text=df_r["roe_pct"].apply(fmt_pct),
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(plot_bgcolor="white", yaxis_title="ROE (%)", legend_title="", height=360)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            df_r, x="bank", y="roa_pct", color="period", barmode="group",
            color_discrete_map=PERIOD_COLOURS,
            title="Return on Assets (%)",
            labels={"roa_pct": "ROA (%)", "bank": "", "period": ""},
            text=df_r["roa_pct"].apply(fmt_pct),
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(plot_bgcolor="white", yaxis_title="ROA (%)", legend_title="", height=360)
        st.plotly_chart(fig, use_container_width=True)

    # Row 2: NIM and Cost-to-Income
    col3, col4 = st.columns(2)

    with col3:
        fig = px.bar(
            df_r, x="bank", y="nim_pct", color="period", barmode="group",
            color_discrete_map=PERIOD_COLOURS,
            title="Net Interest Margin (%)",
            labels={"nim_pct": "NIM (%)", "bank": "", "period": ""},
            text=df_r["nim_pct"].apply(fmt_pct),
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(plot_bgcolor="white", yaxis_title="NIM (%)", legend_title="", height=360)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        fig = px.bar(
            df_r, x="bank", y="cost_to_income_pct", color="period", barmode="group",
            color_discrete_map=PERIOD_COLOURS,
            title="Cost-to-Income Ratio (%) - lower is better",
            labels={"cost_to_income_pct": "CIR (%)", "bank": "", "period": ""},
            text=df_r["cost_to_income_pct"].apply(fmt_pct),
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(plot_bgcolor="white", yaxis_title="CIR (%)", legend_title="", height=360)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Du Pont scatter: Net Margin vs Asset Turnover, size = equity multiplier
    st.markdown("### Du Pont Decomposition - ROE Drivers (FY2025)")
    st.caption(
        "ROE = Net Profit Margin x Asset Turnover x Equity Multiplier. "
        "Bubble size = equity multiplier (leverage). "
        "Top-right corner = profitable and efficient."
    )

    df_25 = df_r[df_r["period"] == "FY2025"].copy()
    if not df_25.empty and "net_margin" not in df_25.columns:
        # Build du pont components on the fly from income + balance
        i25  = income[income["period"] == "FY2025"].set_index("bank")
        b25  = balance[balance["period"] == "FY2025"].set_index("bank")
        df_25 = df_25.set_index("bank")
        df_25["net_margin"]        = i25["pat"]          / i25["total_income"]
        df_25["asset_turnover"]    = i25["total_income"]  / b25["total_assets"]
        df_25["equity_multiplier"] = b25["total_assets"]  / b25["equity"]
        df_25 = df_25.reset_index()

    if "net_margin" in df_25.columns:
        df_25["net_margin_pct"]     = (df_25["net_margin"]     * 100).round(1)
        df_25["asset_turnover_pct"] = (df_25["asset_turnover"] * 100).round(2)

        fig_du = px.scatter(
            df_25,
            x="asset_turnover_pct",
            y="net_margin_pct",
            size="equity_multiplier",
            color="bank",
            color_discrete_map=BANK_COLOURS,
            text="bank",
            labels={
                "asset_turnover_pct": "Asset Turnover (Total Income / Total Assets, %)",
                "net_margin_pct":     "Net Profit Margin (%)",
                "equity_multiplier":  "Equity Multiplier (leverage)",
            },
            size_max=60,
            height=420,
        )
        fig_du.update_traces(textposition="top center")
        fig_du.update_layout(plot_bgcolor="white", showlegend=True)
        st.plotly_chart(fig_du, use_container_width=True)

    st.divider()

    # Clean data table
    st.markdown("### Full Metrics Table")
    display_cols = {
        "bank": "Bank",
        "period": "Period",
        "pat_bn": "PAT (MK bn)",
        "roe_pct": "ROE %",
        "roa_pct": "ROA %",
        "nim_pct": "NIM %",
        "cost_to_income_pct": "CIR %",
        "tbill_dependency_pct": "T-bill Dep %",
        "lending_franchise_pct": "Lending Fran %",
    }
    available = {k: v for k, v in display_cols.items() if k in df_r.columns}
    st.dataframe(
        df_r[list(available.keys())].rename(columns=available).set_index("Bank"),
        use_container_width=True,
    )


# =============================================================================
# TAB 3: T-BILL ARBITRAGE
# =============================================================================
with tab3:
    st.subheader("The T-bill Arbitrage")
    st.markdown(
        "Banks took deposits paying **4-8%** and recycled them into government "
        "securities yielding **26-37%**. The spread was the business. "
        "The question is: how much of each bank's profits came from this trade, "
        "and who was actually building a lending institution?"
    )
    st.divider()

    df_r = ratios[ratios["bank"].isin(banks) & ratios["period"].isin(periods)].copy()

    # -- T-bill dependency vs lending franchise --
    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            df_r.sort_values(["period", "tbill_dependency_pct"], ascending=[True, False]),
            x="bank", y="tbill_dependency_pct", color="period", barmode="group",
            color_discrete_map=PERIOD_COLOURS,
            title="T-bill Dependency (Govt Securities / Total Assets)",
            labels={"tbill_dependency_pct": "%", "bank": "", "period": ""},
            text=df_r.sort_values(["period", "tbill_dependency_pct"], ascending=[True, False])
                     ["tbill_dependency_pct"].apply(fmt_pct),
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(plot_bgcolor="white", yaxis_title="%", legend_title="", height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            df_r.sort_values(["period", "lending_franchise_pct"], ascending=[True, True]),
            x="bank", y="lending_franchise_pct", color="period", barmode="group",
            color_discrete_map=PERIOD_COLOURS,
            title="Lending Franchise (Loans / Total Assets)",
            labels={"lending_franchise_pct": "%", "bank": "", "period": ""},
            text=df_r.sort_values(["period", "lending_franchise_pct"], ascending=[True, True])
                     ["lending_franchise_pct"].apply(fmt_pct),
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(plot_bgcolor="white", yaxis_title="%", legend_title="", height=380)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -- Scatter: T-bill dependency vs ROE coloured by period, sized by PAT --
    st.markdown("### The Arbitrage Payoff: T-bill Dependency vs ROE (FY2025)")
    st.caption("Higher T-bill dependency generally meant higher ROE in a 26% rate environment.")

    df_scatter = ratios[ratios["bank"].isin(banks) & (ratios["period"] == "FY2025")].copy()
    fig_sc = px.scatter(
        df_scatter,
        x="tbill_dependency_pct",
        y="roe_pct",
        size="pat_bn",
        color="bank",
        color_discrete_map=BANK_COLOURS,
        text="bank",
        labels={
            "tbill_dependency_pct": "T-bill Dependency (%)",
            "roe_pct":              "ROE (%)",
            "pat_bn":               "PAT (MK bn)",
        },
        size_max=60,
        height=420,
    )
    fig_sc.update_traces(textposition="top center")
    fig_sc.update_layout(plot_bgcolor="white", showlegend=False)
    st.plotly_chart(fig_sc, use_container_width=True)

    st.divider()

    # -- Spread anatomy: stacked bar showing what banks earned vs what they paid --
    st.markdown("### Spread Anatomy: Securities Yield vs Deposit Cost vs Net Spread (FY2025)")
    st.caption(
        "Securities yield = implied annual return on government securities. "
        "Deposit cost = implied annual cost of funding from customers. "
        "Net spread = the pure arbitrage capture."
    )

    df_spread = ratios[ratios["bank"].isin(banks) & (ratios["period"] == "FY2025")].copy()
    df_spread = df_spread.sort_values("arbitrage_spread_pct", ascending=True)

    fig_spread = go.Figure()
    fig_spread.add_trace(go.Bar(
        name="Deposit Cost",
        x=df_spread["bank"],
        y=df_spread["deposit_cost_pct"],
        marker_color="#e74c3c",
    ))
    fig_spread.add_trace(go.Bar(
        name="Net Spread",
        x=df_spread["bank"],
        y=df_spread["arbitrage_spread_pct"],
        marker_color="#2ecc71",
    ))
    fig_spread.add_trace(go.Scatter(
        name="Securities Yield",
        x=df_spread["bank"],
        y=df_spread["implied_securities_yield_pct"],
        mode="markers",
        marker=dict(color="#1a6faf", size=12, symbol="diamond"),
    ))
    fig_spread.update_layout(
        barmode="stack",
        title="Deposit Cost + Net Spread = Implied Securities Yield",
        yaxis_title="%",
        plot_bgcolor="white",
        legend_title="",
        height=400,
    )
    st.plotly_chart(fig_spread, use_container_width=True)

    st.divider()

    # -- Pct of NII from securities --
    st.markdown("### How Much of Net Interest Income Came from Government Securities?")
    df_nii = ratios[ratios["bank"].isin(banks) & ratios["period"].isin(periods)].copy()
    fig_nii = px.bar(
        df_nii,
        x="bank", y="pct_nii_from_securities_pct", color="period", barmode="group",
        color_discrete_map=PERIOD_COLOURS,
        title="% of NII Attributable to Govt Securities",
        labels={
            "pct_nii_from_securities_pct": "%",
            "bank": "",
            "period": "",
        },
    )
    fig_nii.add_hline(y=100, line_dash="dot", line_color="red",
                      annotation_text="100% - entire NII from govt paper")
    fig_nii.update_layout(plot_bgcolor="white", yaxis_title="%", legend_title="", height=380)
    st.plotly_chart(fig_nii, use_container_width=True)

    st.divider()

    # -- Loan-to-deposit ratio --
    st.markdown("### Loan-to-Deposit Ratio (FY2025)")
    st.caption(
        "A healthy lending bank should be deploying 60-80% of deposits as loans. "
        "These numbers tell the real story of who is actually lending."
    )

    df_ltd = ratios[ratios["bank"].isin(banks) & (ratios["period"] == "FY2025")].copy()
    df_ltd["loan_to_deposit_pct"] = (df_ltd["loans_bn"] / df_ltd["deposits_bn"] * 100).round(1)

    fig_ltd = px.bar(
        df_ltd.sort_values("loan_to_deposit_pct"),
        x="bank",
        y="loan_to_deposit_pct",
        color="bank",
        color_discrete_map=BANK_COLOURS,
        title="Loan-to-Deposit Ratio (FY2025)",
        labels={"loan_to_deposit_pct": "%", "bank": ""},
        text=df_ltd.sort_values("loan_to_deposit_pct")["loan_to_deposit_pct"].apply(fmt_pct),
    )
    fig_ltd.update_traces(textposition="outside")
    fig_ltd.add_hrect(y0=60, y1=80, fillcolor="#2ecc71", opacity=0.08,
                      annotation_text="Healthy lending range (60-80%)",
                      annotation_position="top left")
    fig_ltd.update_layout(
        plot_bgcolor="white", yaxis_title="%", showlegend=False, height=400
    )
    st.plotly_chart(fig_ltd, use_container_width=True)


# =============================================================================
# TAB 4: RATE SCENARIOS
# =============================================================================
with tab4:
    st.subheader("Rate Normalisation Scenarios")
    st.markdown(
        "The RBM policy rate was **26%** through FY2025. Markets eventually normalise. "
        "When rates fall - and they will - which banks take the biggest hit, and who survives?\n\n"
        "**Model assumptions:** Securities yields reprice 1:1 with policy rate. "
        "Loan yields reprice 1:1. Deposit costs reprice at 70% of the rate move "
        "(sticky - mix of term deposits and current accounts). "
        "Deposit cost floor: 1.5%. Opex and impairments held flat."
    )
    st.divider()

    if scenarios is None:
        st.info("Run `src/scenarios.py` to generate scenario data.")
    else:
        df_sc = scenarios[scenarios["bank"].isin(banks)].copy()

        # -- PAT change % by scenario - heatmap / bar --
        st.markdown("### PAT Impact by Bank and Scenario (% change vs FY2025 baseline)")

        pivot = df_sc.pivot_table(
            index="bank", columns="scenario", values="delta_pat_pct_display"
        )[SCENARIO_ORDER].reset_index()

        fig_heat = go.Figure(data=go.Heatmap(
            z=pivot[SCENARIO_ORDER].values,
            x=SCENARIO_ORDER,
            y=pivot["bank"],
            colorscale="RdYlGn",
            zmid=0,
            text=[[f"{v:.1f}%" for v in row] for row in pivot[SCENARIO_ORDER].values],
            texttemplate="%{text}",
            textfont={"size": 13},
            colorbar=dict(title="% Change in PAT"),
        ))
        fig_heat.update_layout(
            title="PAT Change % vs Baseline | Green = less impacted, Red = more impacted",
            height=320,
            xaxis_title="Scenario (Policy Rate)",
            yaxis_title="",
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        st.divider()

        # -- Sensitivity lines: NII and PAT vs policy rate --
        col1, col2 = st.columns(2)

        with col1:
            fig_nii = px.line(
                df_sc.sort_values("policy_rate", ascending=False),
                x="policy_rate",
                y="delta_nii_pct_display",
                color="bank",
                color_discrete_map=BANK_COLOURS,
                markers=True,
                title="NII Sensitivity to Policy Rate",
                labels={
                    "policy_rate":            "Policy Rate",
                    "delta_nii_pct_display":  "Change in NII (%)",
                    "bank":                   "",
                },
            )
            fig_nii.update_xaxes(autorange="reversed", tickformat=".0%")
            fig_nii.add_hline(y=0, line_dash="dot", line_color="black")
            fig_nii.update_layout(plot_bgcolor="white", height=400, legend_title="")
            st.plotly_chart(fig_nii, use_container_width=True)

        with col2:
            fig_pat = px.line(
                df_sc.sort_values("policy_rate", ascending=False),
                x="policy_rate",
                y="delta_pat_pct_display",
                color="bank",
                color_discrete_map=BANK_COLOURS,
                markers=True,
                title="PAT Sensitivity to Policy Rate",
                labels={
                    "policy_rate":            "Policy Rate",
                    "delta_pat_pct_display":  "Change in PAT (%)",
                    "bank":                   "",
                },
            )
            fig_pat.update_xaxes(autorange="reversed", tickformat=".0%")
            fig_pat.add_hline(y=0, line_dash="dot", line_color="black")
            fig_pat.update_layout(plot_bgcolor="white", height=400, legend_title="")
            st.plotly_chart(fig_pat, use_container_width=True)

        st.divider()

        # -- New ROE under each scenario --
        st.markdown("### New ROE by Scenario (%) - what returns look like after rate cuts")

        pivot_roe = df_sc.pivot_table(
            index="bank", columns="scenario", values="new_roe_display"
        )[SCENARIO_ORDER].reset_index()

        fig_roe = go.Figure(data=go.Heatmap(
            z=pivot_roe[SCENARIO_ORDER].values,
            x=SCENARIO_ORDER,
            y=pivot_roe["bank"],
            colorscale="Blues",
            text=[[f"{v:.1f}%" for v in row] for row in pivot_roe[SCENARIO_ORDER].values],
            texttemplate="%{text}",
            textfont={"size": 13},
            colorbar=dict(title="ROE (%)"),
        ))
        fig_roe.update_layout(
            title="New ROE (%) by Scenario | Still high, but the era of easy money compresses",
            height=320,
            xaxis_title="Scenario (Policy Rate)",
            yaxis_title="",
        )
        st.plotly_chart(fig_roe, use_container_width=True)

        st.divider()

        # -- Absolute PAT under each scenario --
        st.markdown("### Absolute PAT (MK bn) Under Each Scenario")
        df_absol = df_sc[df_sc["scenario"].isin(SCENARIO_ORDER)].copy()
        df_absol["scenario"] = pd.Categorical(df_absol["scenario"], categories=SCENARIO_ORDER, ordered=True)
        df_absol = df_absol.sort_values(["bank", "scenario"])

        fig_abs = px.bar(
            df_absol,
            x="scenario",
            y="new_pat",
            color="bank",
            barmode="group",
            color_discrete_map=BANK_COLOURS,
            labels={
                "scenario": "Scenario",
                "new_pat":  "PAT (MK bn)",
                "bank":     "",
            },
            title="Absolute PAT (MK bn) by Bank Under Each Scenario",
            height=420,
        )
        fig_abs.update_layout(plot_bgcolor="white", legend_title="", xaxis_title="")
        st.plotly_chart(fig_abs, use_container_width=True)

        st.divider()

        # -- T-bill dependency context --
        st.markdown("### T-bill Dependency Context: Who Is Most Exposed to Rate Cuts?")
        st.caption(
            "The higher a bank's T-bill dependency, the more its income is tied to "
            "government paper yields - and the more it will hurt when rates fall."
        )

        df_dep = scenarios[
            (scenarios["bank"].isin(banks)) & (scenarios["scenario"] == "Base (26%)")
        ][["bank", "tbill_dependency", "baseline_roe", "baseline_pat"]].copy()
        df_dep["tbill_dep_pct"] = (df_dep["tbill_dependency"] * 100).round(1)
        df_dep["baseline_roe_pct"] = (df_dep["baseline_roe"] * 100).round(1)

        # Normalised cut impact
        base_pat = df_sc[df_sc["scenario"] == "Base (26%)"].set_index("bank")["new_pat"]
        norm_pat = df_sc[df_sc["scenario"] == "Normalised (10%)"].set_index("bank")["new_pat"]
        df_dep["normalised_pat_decline_pct"] = (
            (norm_pat / base_pat - 1) * 100
        ).round(1).values

        fig_dep_sc = px.scatter(
            df_dep,
            x="tbill_dep_pct",
            y="normalised_pat_decline_pct",
            color="bank",
            color_discrete_map=BANK_COLOURS,
            text="bank",
            size="baseline_pat",
            size_max=60,
            labels={
                "tbill_dep_pct":              "T-bill Dependency (%)",
                "normalised_pat_decline_pct": "PAT Change at 10% Rate (%)",
                "bank":                       "",
            },
            title="T-bill Dependency vs PAT Hit at 10% Policy Rate",
            height=420,
        )
        fig_dep_sc.update_traces(textposition="top center")
        fig_dep_sc.add_hline(y=0, line_dash="dot", line_color="red")
        fig_dep_sc.update_layout(plot_bgcolor="white", showlegend=False)
        st.plotly_chart(fig_dep_sc, use_container_width=True)

        st.divider()

        # Raw table
        with st.expander("Full scenario table"):
            display_sc = df_sc[[
                "bank", "scenario", "policy_rate",
                "baseline_pat", "new_pat",
                "delta_pat_bn", "delta_pat_pct_display",
                "new_roe_display", "still_profitable",
            ]].rename(columns={
                "bank":                  "Bank",
                "scenario":              "Scenario",
                "policy_rate":           "Policy Rate",
                "baseline_pat":          "Baseline PAT (MK bn)",
                "new_pat":               "New PAT (MK bn)",
                "delta_pat_bn":          "Delta PAT (MK bn)",
                "delta_pat_pct_display": "Delta PAT %",
                "new_roe_display":       "New ROE %",
                "still_profitable":      "Profitable?",
            })
            st.dataframe(display_sc.set_index("Bank"), use_container_width=True)

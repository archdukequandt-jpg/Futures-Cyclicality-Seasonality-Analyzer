from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from cyclical import (
    load_price_csv,
    monthly_return_series,
    yearly_return_series,
    monthly_return_series_for_month,
    monthly_returns_calendar,
    weekly_returns_calendar_iso,
    seasonality_summary,
    backtest_cyclical_single,
    backtest_cyclical_multiasset,
    build_period_returns,
    performance_metrics,
    returns_panel_from_folder,
    filter_panel_timeframe,
    corr_matrix,
    select_basket_greedy,
            select_basket_greedy_with_seed,
    basket_avg_pairwise_corr,
    portfolio_buy_and_hold_from_returns,
    risk_metrics_from_returns,
    drawdown_series,
)




st.set_page_config(page_title="Cyclical Commodity Seasonality", layout="wide")

st.title("Cyclical Commodity Seasonality + Simple Cyclical Strategy")
st.caption("Seasonality stats by **month-of-year** and **ISO week-of-year**, plus an educational cyclical backtest (no neural nets).")

page = st.sidebar.radio('Page', ['Seasonality & Strategy', 'Asset Basket Builder'], index=0)

st.markdown(
    """<div style="opacity:0.8; font-size:0.9em;">
    <b>Creators:</b> Ryan Childs (ryanchilds10@gmail.com) · James Quandt (archdukequandt@gmail.com) · James Belhund (jamesbelhund@gmail.com)
    </div>""",
    unsafe_allow_html=True,
)



# ---------------- Sidebar: data selection ----------------
st.sidebar.header("Data Selection")

default_folder = Path(__file__).resolve().parent
folder = st.sidebar.text_input("Commodity data folder", value=str(default_folder))
folder_path = Path(folder)

csv_files = sorted(folder_path.glob("*.csv")) if folder_path.exists() and folder_path.is_dir() else []

uploaded = st.sidebar.file_uploader("Or upload a CSV", type=["csv"])

selected_path = None
selected_paths = []
selected_label = None
if uploaded is not None:
    selected_path = uploaded
    selected_paths = [uploaded]
    selected_label = "Uploaded CSV"
    st.sidebar.success("Using uploaded CSV")
else:
    if len(csv_files) == 0:
        st.sidebar.warning("No CSV files found in the folder. Upload a CSV above or point to the correct folder.")
    else:
        labels = [p.name for p in csv_files]
        choice = st.sidebar.selectbox("Choose a commodity CSV", labels, index=0)
        selected_path = folder_path / choice
        selected_label = choice

st.sidebar.header("Columns (optional overrides)")
date_col = st.sidebar.text_input("Date column", value="Date")
price_col = st.sidebar.text_input("Price column", value="Adj Close")

st.sidebar.header("Strategy Settings")
period_mode = st.sidebar.radio("Cyclical strategy period", ["Monthly", "Weekly (ISO)"], index=0)
strategy_mode_ui = st.sidebar.radio("Strategy type", ["Long only", "Long/Short"], index=0)
rule_mode_ui = st.sidebar.radio("Rule estimation", ["Walk-forward by year (recommended)", "In-sample (optimistic)"], index=0)
avg_ret_threshold_pct = st.sidebar.number_input("Avg return threshold (%)", value=0.0, step=0.1, format="%.2f")
up_rate_threshold = st.sidebar.slider("Up-rate threshold (skew)", min_value=0.50, max_value=0.80, value=0.55, step=0.01)
weight_mode_ui = st.sidebar.radio("Portfolio weighting (multi-asset)", ["Normalize by active positions", "Equal weight all assets"], index=0)
min_obs = st.sidebar.number_input("Min observations per bucket", min_value=1, max_value=200, value=5, step=1)


def strategy_mode():
    return "long_only" if strategy_mode_ui == "Long only" else "long_short"


def rule_mode():
    return "walk_forward_by_year" if rule_mode_ui.startswith("Walk-forward") else "in_sample"


@st.cache_data(show_spinner=False)
def load_one_df(path_or_file, date_col_override: str, price_col_override: str):
    # Robust auto-guess loader
    df = load_price_csv(path_or_file)

    # If uploaded file and overrides are present, try to rebuild using them
    if hasattr(path_or_file, "read"):
        try:
            up = pd.read_csv(path_or_file)
            if date_col_override in up.columns and price_col_override in up.columns:
                up[date_col_override] = pd.to_datetime(up[date_col_override], errors="coerce")
                up = up.dropna(subset=[date_col_override]).sort_values(date_col_override).drop_duplicates(subset=[date_col_override])
                up[price_col_override] = pd.to_numeric(up[price_col_override], errors="coerce")
                up = up.dropna(subset=[price_col_override])

                df = pd.DataFrame({"date": up[date_col_override], "price": up[price_col_override]}).sort_values("date")
                df["year"] = df["date"].dt.year
                df["month"] = df["date"].dt.month
                df["month_name"] = df["date"].dt.strftime("%b")
                iso = df["date"].dt.isocalendar()
                df["iso_year"] = iso["year"].astype(int)
                df["iso_week"] = iso["week"].astype(int)
        except Exception:
            pass

    return df


@st.cache_data(show_spinner=False)
def load_many_dfs(paths, date_col_override: str, price_col_override: str):
    out = {}
    for p in paths:
        try:
            if hasattr(p, "name"):
                name = "Uploaded"
            else:
                name = Path(p).stem
            out[name] = load_one_df(p, date_col_override, price_col_override)
        except Exception:
            continue
    return out


if selected_path is None:
    st.stop()

st.sidebar.markdown("---")
st.sidebar.write(f"**Selected:** {selected_label}")

try:
    dfs = load_many_dfs(selected_paths if selected_paths else ([selected_path] if selected_path is not None else []), date_col, price_col)
    if len(dfs) == 0:
        st.error('No commodities could be loaded. Check your folder and column settings.')
        st.stop()
    active_name = st.selectbox('Active commodity for charts/stats', list(dfs.keys())) if len(dfs) > 1 else list(dfs.keys())[0]
    df = dfs[active_name]


except Exception as e:
    st.error(f"Failed to load data: {e}")
    st.stop()

# ---------------- Page routing ----------------
if page == "Asset Basket Builder":
    st.header("Asset Basket Builder")
    st.caption("Build baskets of size **k** with the **lowest** and **highest** correlations (heuristic), then evaluate **buy-and-hold** performance over a selected timeframe.")

    basis_ui = st.selectbox("Correlation basis", ["Monthly returns", "Yearly returns"], index=0)
    basis = "monthly" if basis_ui.startswith("Monthly") else "yearly"

    use_abs = st.checkbox("Use absolute correlation (recommended for diversification)", value=True)
    k = st.number_input("Number of assets in basket (k)", min_value=2, max_value=50, value=5, step=1)

    st.markdown("#### Basket constraints (optional)")
    st.caption("You can force one asset into the low-correlation basket and/or the high-correlation basket.")

    folder_for_panel = folder_path
    if not folder_for_panel.exists():
        st.error("Commodity data folder not found. Please set the correct folder path in the sidebar.")
        st.stop()

    @st.cache_data(show_spinner=False)
    def load_panel(folder_str: str, basis: str):
        return returns_panel_from_folder(folder_str, basis=basis)

    panel = load_panel(str(folder_for_panel), basis=basis)
    if panel.shape[1] < 2:
        st.error("Need at least 2 valid commodity CSVs in the folder to build baskets.")
        st.stop()

    # Timeframe selectors based on panel index
    if basis == "monthly":
        idx_vals = sorted(panel.index.astype(str).tolist())
        c1, c2 = st.columns(2)
        with c1:
            start = st.selectbox("Start month (YYYY-MM)", idx_vals, index=0)
        with c2:
            end = st.selectbox("End month (YYYY-MM)", idx_vals, index=len(idx_vals) - 1)
        periods_per_year = 12
        min_obs_default = 24
    else:
        years = sorted([int(x) for x in panel.index.tolist()])
        c1, c2 = st.columns(2)
        with c1:
            start = st.selectbox("Start year", years, index=0)
        with c2:
            end = st.selectbox("End year", years, index=len(years) - 1)
        periods_per_year = 1
        min_obs_default = 5

    panel_tf = filter_panel_timeframe(panel, start, end)

    min_obs = st.number_input("Min observations per commodity within timeframe", min_value=3, max_value=5000, value=min_obs_default, step=1)
    valid = panel_tf.count().sort_values(ascending=False)
    keep_cols = valid[valid >= int(min_obs)].index.tolist()
    panel_tf = panel_tf[keep_cols]

    if panel_tf.shape[1] < 2:
        st.warning("After filtering by timeframe/min observations, fewer than 2 commodities remain.")
        st.stop()

    st.markdown(f"**Commodities in scope:** {panel_tf.shape[1]}")

    corr_min_periods = st.number_input("Min overlapping observations (pairwise) for correlation", min_value=3, max_value=5000, value=min_obs_default, step=1)
    C = corr_matrix(panel_tf, min_periods=int(corr_min_periods))
    if C.empty:
        st.error("Correlation matrix is empty (not enough overlap). Try lowering the min overlap.")
        st.stop()

    assets_available = list(C.columns)
    c_seed1, c_seed2 = st.columns(2)
    with c_seed1:
        seed_low = st.selectbox("Force asset into LOW-correlation basket (optional)", ["(none)"] + assets_available, index=0)
    with c_seed2:
        seed_high = st.selectbox("Force asset into HIGH-correlation basket (optional)", ["(none)"] + assets_available, index=0)

    seed_low = None if seed_low == "(none)" else seed_low
    seed_high = None if seed_high == "(none)" else seed_high

    low_basket = select_basket_greedy_with_seed(C, int(k), mode="low", use_abs=use_abs, seed_asset=seed_low)
    high_basket = select_basket_greedy_with_seed(C, int(k), mode="high", use_abs=use_abs, seed_asset=seed_high)

    colL, colH = st.columns(2)
    with colL:
        st.subheader("Lowest-correlation basket")
        st.write(low_basket)
        st.write("Avg pairwise corr:", f"{basket_avg_pairwise_corr(C, low_basket, use_abs=use_abs):.3f}")
    with colH:
        st.subheader("Highest-correlation basket")
        st.write(high_basket)
        st.write("Avg pairwise corr:", f"{basket_avg_pairwise_corr(C, high_basket, use_abs=use_abs):.3f}")

    st.markdown("### Buy & Hold performance")
    st.caption("Portfolio is computed as **buy-and-hold (no rebalance)** from periodic returns. Missing returns are treated as 0 for that period (flat).")

    rf = st.number_input("Risk-free rate (annual, for Sharpe/Sortino)", min_value=0.0, max_value=0.20, value=0.0, step=0.005, format="%.3f")

    low_perf = portfolio_buy_and_hold_from_returns(panel_tf, low_basket, start=start, end=end)
    high_perf = portfolio_buy_and_hold_from_returns(panel_tf, high_basket, start=start, end=end)

    low_metrics = risk_metrics_from_returns(low_perf["portfolio_return"], periods_per_year=periods_per_year, rf=float(rf))
    high_metrics = risk_metrics_from_returns(high_perf["portfolio_return"], periods_per_year=periods_per_year, rf=float(rf))

    m1, m2 = st.columns(2)
    with m1:
        st.markdown("#### Low-corr basket metrics")
        st.json({k: (round(v, 4) if isinstance(v, float) else v) for k, v in low_metrics.items()})
    with m2:
        st.markdown("#### High-corr basket metrics")
        st.json({k: (round(v, 4) if isinstance(v, float) else v) for k, v in high_metrics.items()})

    # Equity + drawdown curves
    c1, c2 = st.columns(2)
    with c1:
        fig = plt.figure()
        plt.plot(low_perf.index, low_perf["equity"].values)
        plt.title("Low-corr basket equity (start=1.0)")
        plt.xticks(rotation=45, ha="right")
        plt.xlabel("Period")
        plt.ylabel("Equity")
        st.pyplot(fig, clear_figure=True)

        dd = drawdown_series(low_perf["equity"])
        fig = plt.figure()
        plt.plot(dd.index, dd.values)
        plt.title("Low-corr drawdown")
        plt.xticks(rotation=45, ha="right")
        plt.xlabel("Period")
        plt.ylabel("Drawdown")
        st.pyplot(fig, clear_figure=True)

    with c2:
        fig = plt.figure()
        plt.plot(high_perf.index, high_perf["equity"].values)
        plt.title("High-corr basket equity (start=1.0)")
        plt.xticks(rotation=45, ha="right")
        plt.xlabel("Period")
        plt.ylabel("Equity")
        st.pyplot(fig, clear_figure=True)

        dd = drawdown_series(high_perf["equity"])
        fig = plt.figure()
        plt.plot(dd.index, dd.values)
        plt.title("High-corr drawdown")
        plt.xticks(rotation=45, ha="right")
        plt.xlabel("Period")
        plt.ylabel("Drawdown")
        st.pyplot(fig, clear_figure=True)

    st.markdown("### Additional visualizations")

    # Return distributions
    v1, v2 = st.columns(2)
    with v1:
        fig = plt.figure()
        plt.hist(low_perf["portfolio_return"].dropna().values, bins=40)
        plt.title("Low-corr basket: period return distribution")
        plt.xlabel("Return")
        plt.ylabel("Count")
        st.pyplot(fig, clear_figure=True)

    with v2:
        fig = plt.figure()
        plt.hist(high_perf["portfolio_return"].dropna().values, bins=40)
        plt.title("High-corr basket: period return distribution")
        plt.xlabel("Return")
        plt.ylabel("Count")
        st.pyplot(fig, clear_figure=True)

    # Compare baskets on one chart
    fig = plt.figure()
    plt.plot(low_perf.index, low_perf["equity"].values, label="Low-corr basket")
    plt.plot(high_perf.index, high_perf["equity"].values, label="High-corr basket")
    plt.title("Equity comparison (start=1.0)")
    plt.xlabel("Period")
    plt.ylabel("Equity")
    plt.xticks(rotation=45, ha="right")
    plt.legend()
    st.pyplot(fig, clear_figure=True)

    # Best single asset equity over same timeframe
    single_equities = {}
    for a in panel_tf.columns:
        s = panel_tf[a].copy().fillna(0.0)
        eq = (1.0 + s).cumprod()
        eq = eq / eq.iloc[0]
        single_equities[a] = float(eq.iloc[-1])

    best_asset = max(single_equities, key=lambda k: single_equities[k]) if len(single_equities) else None
    if best_asset is not None:
        st.markdown("#### Best single-asset buy & hold (same timeframe)")
        st.write(f"Best asset: **{best_asset}** (ending equity = {single_equities[best_asset]:.3f})")
        eq_best = (1.0 + panel_tf[best_asset].fillna(0.0)).cumprod()
        eq_best = eq_best / eq_best.iloc[0]

        fig = plt.figure()
        plt.plot(eq_best.index, eq_best.values, label=f"Best single: {best_asset}")
        plt.plot(low_perf.index, low_perf["equity"].values, label="Low-corr basket")
        plt.plot(high_perf.index, high_perf["equity"].values, label="High-corr basket")
        plt.title("Baskets vs best single asset (equity)")
        plt.xlabel("Period")
        plt.ylabel("Equity")
        plt.xticks(rotation=45, ha="right")
        plt.legend()
        st.pyplot(fig, clear_figure=True)

    # Rolling correlation between baskets' period returns
    st.markdown("#### Rolling correlation between baskets")
    window = st.number_input("Rolling window (periods)", min_value=3, max_value=120, value=24 if basis == "monthly" else 5, step=1)
    rr = pd.concat([low_perf["portfolio_return"], high_perf["portfolio_return"]], axis=1)
    rr.columns = ["low", "high"]
    roll_corr = rr["low"].rolling(int(window)).corr(rr["high"])

    fig = plt.figure()
    plt.plot(roll_corr.index, roll_corr.values)
    plt.title("Rolling correlation: low vs high basket returns")
    plt.xlabel("Period")
    plt.ylabel("Correlation")
    plt.xticks(rotation=45, ha="right")
    plt.grid(True)
    st.pyplot(fig, clear_figure=True)

    st.markdown("### Correlation matrix (timeframe)")
    st.dataframe(C, use_container_width=True)

    fig = plt.figure(figsize=(10, 6))
    plt.imshow(C.abs().values if use_abs else C.values, aspect="auto")
    plt.xticks(range(len(C.columns)), C.columns, rotation=90)
    plt.yticks(range(len(C.index)), C.index)
    plt.title("Correlation matrix (absolute)" if use_abs else "Correlation matrix")
    plt.colorbar()
    st.pyplot(fig, clear_figure=True)

    with st.expander("Show raw returns panel (tail)"):
        st.dataframe(panel_tf.tail(48 if basis == "monthly" else 20), use_container_width=True)

    st.stop()
# ---------------- End Asset Basket Builder page ----------------

# ---------------- Main: price series ----------------
st.subheader("Price series")
colA, colB = st.columns([2, 1])

with colA:
    fig = plt.figure()
    plt.plot(df["date"], df["price"])
    plt.title("Price")
    plt.xlabel("Date")
    plt.ylabel("Price")
    st.pyplot(fig, clear_figure=True)

with colB:
    st.metric("Rows", f"{len(df):,}")
    st.metric("Start", str(df["date"].min().date()))
    st.metric("End", str(df["date"].max().date()))
    st.metric("Years", str(df["year"].nunique()))


# ---------------- Seasonality statistics ----------------
st.subheader("Historical seasonality statistics")

mret = monthly_returns_calendar(df)
wret = weekly_returns_calendar_iso(df)

seasonality_month = seasonality_summary(mret, key_col="month", min_obs=int(min_obs))
seasonality_month["month_name"] = pd.to_datetime(seasonality_month["month"], format="%m").dt.strftime("%b")

seasonality_week = seasonality_summary(wret, key_col="iso_week", min_obs=int(min_obs))

tab1, tab2, tab3 = st.tabs(["Monthly stats", "Weekly stats (ISO)", "Correlations (Folder)"])

with tab1:
    st.write("**Monthly return** = last trading day of month / first trading day of month − 1.")
    st.dataframe(seasonality_month, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = plt.figure()
        plt.bar(seasonality_month["month_name"], seasonality_month["avg_return"])
        plt.title("Avg monthly return by calendar month")
        plt.xlabel("Month")
        plt.ylabel("Avg return")
        st.pyplot(fig, clear_figure=True)
    with c2:
        fig = plt.figure()
        plt.bar(seasonality_month["month_name"], seasonality_month["up_rate"])
        plt.title("Empirical certainty: fraction of months up")
        plt.xlabel("Month")
        plt.ylabel("Up-rate")
        plt.ylim(0, 1)
        st.pyplot(fig, clear_figure=True)

with tab2:
    st.write("**Weekly return (ISO)** = last trading day of ISO week / first trading day of ISO week − 1.")
    st.dataframe(seasonality_week, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = plt.figure(figsize=(10, 3))
        plt.plot(seasonality_week["iso_week"], seasonality_week["avg_return"])
        plt.title("Avg weekly return by ISO week-of-year")
        plt.xlabel("ISO week")
        plt.ylabel("Avg return")
        plt.grid(True)
        st.pyplot(fig, clear_figure=True)
    with c2:
        fig = plt.figure(figsize=(10, 3))
        plt.plot(seasonality_week["iso_week"], seasonality_week["up_rate"])
        plt.title("Empirical certainty: fraction of weeks up")
        plt.xlabel("ISO week")
        plt.ylabel("Up-rate")
        plt.ylim(0, 1)
        plt.grid(True)
        st.pyplot(fig, clear_figure=True)

with tab3:
    st.write("Correlation matrices are built from **all CSV files** found in the selected commodity folder.")
    if uploaded is not None:
        st.info("Tip: correlations use the folder files. Uploading a CSV does not add it to the folder list unless you also save it there.")

    if len(csv_files) < 2:
        st.warning("Need at least 2 CSV files in the folder to compute correlations.")
    else:
        # Load all commodities and build aligned return panels
        @st.cache_data(show_spinner=False)
        def build_return_panels(file_paths):
            monthly_panel = {}
            yearly_panel = {}
            monthofyear_panels = {m: {} for m in range(1, 13)}

            for p in file_paths:
                name = Path(p).stem
                try:
                    df_i = load_price_csv(p)
                    monthly_panel[name] = monthly_return_series(df_i)
                    yearly_panel[name] = yearly_return_series(df_i)
                    for mm in range(1, 13):
                        monthofyear_panels[mm][name] = monthly_return_series_for_month(df_i, mm)
                except Exception:
                    # Skip files that fail to load
                    continue

            monthly_df = pd.DataFrame(monthly_panel)
            yearly_df = pd.DataFrame(yearly_panel)
            monthofyear_df = {mm: pd.DataFrame(monthofyear_panels[mm]) for mm in range(1, 13)}
            return monthly_df, yearly_df, monthofyear_df

        monthly_df, yearly_df, monthofyear_df = build_return_panels([str(p) for p in csv_files])

        # Filter to only commodities that successfully loaded
        if monthly_df.shape[1] < 2:
            st.warning("Fewer than 2 commodities could be loaded successfully from the folder.")
        else:
            st.markdown("#### Monthly return correlations (all months over time)")
            st.caption("Monthly returns are computed per commodity for each calendar month (Year-Month). Correlations use pairwise overlapping months.")
            min_obs_corr = st.number_input(
                "Min overlapping observations (pairwise) for correlation",
                min_value=3, max_value=2000, value=24, step=1
            )

            monthly_corr = monthly_df.corr(min_periods=int(min_obs_corr))
            st.dataframe(monthly_corr, use_container_width=True)

            fig = plt.figure(figsize=(10, 6))
            plt.imshow(monthly_corr.values, aspect="auto")
            plt.xticks(range(len(monthly_corr.columns)), monthly_corr.columns, rotation=90)
            plt.yticks(range(len(monthly_corr.index)), monthly_corr.index)
            plt.title("Correlation matrix (monthly returns)")
            plt.colorbar()
            st.pyplot(fig, clear_figure=True)

            st.markdown("#### Yearly return correlations")
            st.caption("Yearly returns are computed as last trading day of year / first trading day of year − 1.")
            yearly_corr = yearly_df.corr(min_periods=3)
            st.dataframe(yearly_corr, use_container_width=True)

            fig = plt.figure(figsize=(10, 6))
            plt.imshow(yearly_corr.values, aspect="auto")
            plt.xticks(range(len(yearly_corr.columns)), yearly_corr.columns, rotation=90)
            plt.yticks(range(len(yearly_corr.index)), yearly_corr.index)
            plt.title("Correlation matrix (yearly returns)")
            plt.colorbar()
            st.pyplot(fig, clear_figure=True)

            st.markdown("#### Correlations by calendar month-of-year")
            month_names = {i: pd.Timestamp(2000, i, 1).strftime("%b") for i in range(1, 13)}
            sel_m = st.selectbox(
                "Choose calendar month",
                list(range(1, 13)),
                format_func=lambda x: f"{x:02d} - {month_names[x]}"
            )
            df_m = monthofyear_df[int(sel_m)]
            st.caption("For the selected calendar month, each commodity contributes one return per year. Correlation is computed across years.")
            corr_m = df_m.corr(min_periods=3)
            st.dataframe(corr_m, use_container_width=True)

            fig = plt.figure(figsize=(10, 6))
            plt.imshow(corr_m.values, aspect="auto")
            plt.xticks(range(len(corr_m.columns)), corr_m.columns, rotation=90)
            plt.yticks(range(len(corr_m.index)), corr_m.index)
            plt.title(f"Correlation matrix (returns in {month_names[int(sel_m)]} across years)")
            plt.colorbar()
            st.pyplot(fig, clear_figure=True)

            st.markdown("#### Data coverage (optional)")
            with st.expander("Show aligned monthly returns panel"):
                st.dataframe(monthly_df.tail(60), use_container_width=True)
            with st.expander("Show aligned yearly returns panel"):
                st.dataframe(yearly_df.tail(30), use_container_width=True)

# ---------------- Strategy backtest ----------------


st.subheader("Cyclical strategy backtest (educational)")
st.write(
    """Rule-based strategy:
- For each bucket (month-of-year or ISO week-of-year), compute **avg return** and **up-rate** (fraction of periods with positive return).
- **Long rule:** invest only if `avg_return ≥ avg threshold` OR `up_rate ≥ up-rate threshold` (e.g., 55%).
- **Short rule (long/short mode):** short only if `avg_return ≤ -avg threshold` OR `up_rate ≤ (1 - up-rate threshold)` (e.g., 45% when threshold is 55%).
- Signals can be computed **walk-forward by year** (recommended): each year’s rules use only prior years.

Multi-asset mode:
- Each asset gets its own bucket stats + positions.
- Positions are combined into a portfolio return using your chosen weighting method.
"""
)

if period_mode == "Monthly":
    period_mode_key = "monthly"
    per_asset = {name: build_period_returns(dfi, period_mode_key) for name, dfi in dfs.items()}
    year_label = "Year"
else:
    period_mode_key = "weekly_iso"
    per_asset = {name: build_period_returns(dfi, period_mode_key) for name, dfi in dfs.items()}
    year_label = "ISO year"

avg_ret_threshold = float(avg_ret_threshold_pct) / 100.0

if len(per_asset) == 1:
    # Single-asset backtest
    name0 = list(per_asset.keys())[0]
    pr0 = per_asset[name0].copy()
    # backtest_cyclical_single expects columns: [year_col, key_col, return]
    pr0 = pr0.rename(columns={"year": "year", "key": "bucket", "return": "return"})
    equity_df, year_df = backtest_cyclical_single(
        period_returns=pr0[["year", "bucket", "return"]],
        key_col="bucket",
        year_col="year",
        strategy_mode=strategy_mode(),
        rule_mode=rule_mode(),
        avg_ret_threshold=avg_ret_threshold,
        up_rate_threshold=float(up_rate_threshold),
        min_obs=int(min_obs),
    )
else:
    # Multi-asset portfolio backtest
    weight_mode = "normalize_by_active" if weight_mode_ui.startswith("Normalize") else "equal_weight_all"
    portfolio_df, details_df, year_df = backtest_cyclical_multiasset(
        period_returns_by_asset=per_asset,
        period_mode=period_mode_key,
        strategy_mode=strategy_mode(),
        rule_mode=rule_mode(),
        avg_ret_threshold=avg_ret_threshold,
        up_rate_threshold=float(up_rate_threshold),
        min_obs=int(min_obs),
        weight_mode=weight_mode,
    )
    equity_df = portfolio_df.rename(columns={"portfolio_return": "strat_return"})

metrics = performance_metrics(equity_df)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total return", f"{metrics.get('total_return', np.nan)*100:.2f}%")
m2.metric("CAGR (approx)", f"{metrics.get('cagr_approx', np.nan)*100:.2f}%")
m3.metric("Max drawdown", f"{metrics.get('max_drawdown', np.nan)*100:.2f}%")
m4.metric("Period vol (raw)", f"{metrics.get('period_vol', np.nan):.4f}")

c1, c2 = st.columns([2, 1])
with c1:
    fig = plt.figure()
    plt.plot(equity_df["equity"].values)
    plt.title("Strategy equity curve (period-compounded)")
    plt.xlabel("Period index")
    plt.ylabel("Equity (start=1.0)")
    st.pyplot(fig, clear_figure=True)
with c2:
    st.write("Year-by-year returns")
    st.dataframe(year_df, use_container_width=True, height=380)

st.markdown("### Yearly return chart")
fig = plt.figure(figsize=(10, 3))
plt.bar(year_df.iloc[:, 0].astype(int).astype(str), year_df["year_return"])
plt.title("Strategy return by year")
plt.xlabel(year_label)
plt.ylabel("Return")
plt.xticks(rotation=60, ha="right")
st.pyplot(fig, clear_figure=True)

st.markdown("### Period-level details")
st.caption("Each row is a month or ISO week. `position` is 1 (long), 0 (cash), or -1 (short).")
st.dataframe(equity_df, use_container_width=True, height=420)

if len(per_asset) > 1:
    st.markdown("### Multi-asset details")
    st.caption("Per-period, per-asset positions/weights/contributions.")
    st.dataframe(details_df, use_container_width=True, height=420)


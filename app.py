"""
app.py - Portfolio dashboard

Interactive Streamlit front-end for the portfolio analysis originally built
in New_portfolio_2026_EN.ipynb. All computation lives in portfolio_lib.py;
this file is purely presentation (widgets, charts, layout).

Run locally with:
    streamlit run app.py
"""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import portfolio_lib as lib

st.set_page_config(page_title="Portfolio Dashboard", layout="wide", page_icon="📊")

# ---------------------------------------------------------------------
# Version check: app.py and portfolio_lib.py are updated together. If only one
# of them was replaced (or a stale copy is imported), stop with a readable
# message instead of an AttributeError deep inside a tab.
_REQUIRED_LIB_NAMES = (
    'DEFAULT_CURRENCY_MAP',
    'DEFAULT_PRICE_SCALE',
    'DEFAULT_TICKERS',
    'HEDGE_FUND_BENCHMARK',
    'HEDGE_FUND_PROXIES',
    'QUESTIONNAIRE',
    'QUESTIONNAIRE_MAX_SCORE',
    'RISK_BLEND',
    'average_risk_free_rate',
    'blend_weights',
    'build_benchmark_composite',
    'compare_profiles',
    'compute_correlation_matrix',
    'compute_returns',
    'compute_robustness',
    'compute_summary_stats',
    'detect_currency_and_scale',
    'drawdown_series',
    'equal_weights',
    'generate_period_slices',
    'get_asset_info',
    'hedge_fund_risk_table',
    'interpret_country_query',
    'load_company_profile',
    'load_fx_data',
    'load_manager_universe',
    'load_msci_world',
    'load_prices_chf',
    'load_prices_usd',
    'load_risk_free_rate',
    'manager_strategy_options',
    'manager_universe_to_csv',
    'monthly_returns_from_prices',
    'oos_portfolio_stats',
    'optimize_grid',
    'optimize_max_sharpe',
    'optimize_min_variance',
    'rebase_to_zero',
    'rebuild_profile_with_market_cap',
    'rolling_correlation',
    'rolling_equal_weight',
    'rolling_mean_variance',
    'rolling_min_variance',
    'score_to_risk_category',
    'search_managers',
    'seed_manager_universe',
)
_missing_lib = [n for n in _REQUIRED_LIB_NAMES if not hasattr(lib, n)]
if _missing_lib:
    st.error(
        "portfolio_lib.py does not match this app.py: it is out of date and lacks "
        + ", ".join(_missing_lib) + ". The file currently loaded is "
        + str(getattr(lib, "__file__", "unknown")) + ". Replace it with the latest portfolio_lib.py "
        "(saved under exactly that name, in the same folder as app.py), then restart the app. On "
        "Streamlit Cloud: commit the file to GitHub, then reboot the app from the 'Manage app' menu."
    )
    st.stop()

# ---------------------------------------------------------------------
# Single source of truth for the "default" robustness search grid, used both
# as the Optimization tab's default slider values AND by the Client tab's
# automatic robust-parameter search (cached_best_params below). Keeping
# these in one place guarantees the two tabs agree on what "most robust"
# means whenever the Optimization tab is left at its defaults - previously
# they used two different hardcoded grids and could silently disagree.
DEFAULT_WINDOW_RANGE = (60, 252)
DEFAULT_N_WINDOW_POINTS = 10
DEFAULT_REBALANCE_RANGE = (5, 126)
DEFAULT_N_REBALANCE_POINTS = 5

# ---------------------------------------------------------------------
# Cached data-loading wrappers
# ---------------------------------------------------------------------
# ttl=3600: refetch at most once per hour per unique parameter combination,
# so navigating between tabs / widgets doesn't re-hit Yahoo Finance / FRED
# every time.

@st.cache_data(ttl=3600, show_spinner="Downloading prices...")
def cached_prices(tickers, currency_map_items, price_scale_items, start_date, end_date):
    # currency_map_items / price_scale_items are tuples of pairs - Streamlit's
    # cache needs hashable arguments, so the dicts are rebuilt here.
    currency_map = dict(currency_map_items)
    price_scale = dict(price_scale_items)
    # USD is always downloaded: MSCI World and the benchmark ETFs need USDCHF
    # even if the user removed every USD-quoted ticker from the universe.
    fx = lib.load_fx_data(tuple(currency_map.values()) + ("USD",), start_date, end_date)
    prices = lib.load_prices_chf(list(tickers), currency_map, start_date, end_date,
                                 fx_data=fx, price_scale=price_scale)
    return prices, fx


@st.cache_data(ttl=3600, show_spinner="Fetching the risk-free rate...")
def cached_risk_free(start_date, end_date, index):
    return lib.load_risk_free_rate(start_date, end_date, index)


@st.cache_data(ttl=3600, show_spinner="Fetching security names and sectors...")
def cached_asset_info(tickers):
    return lib.get_asset_info(tickers)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_detect_currencies(tickers):
    """Best-effort currency detection for tickers the user typed in manually
    (not part of DEFAULT_CURRENCY_MAP)."""
    return {t: lib.detect_currency_and_scale(t) for t in tickers}


@st.cache_data(ttl=3600, show_spinner="Building the composite benchmark...")
def cached_benchmark(weights_series, currency_map, start_date, end_date):
    return lib.build_benchmark_composite(weights_series, currency_map, start_date, end_date)


@st.cache_data(ttl=3600, show_spinner="Fetching MSCI World...")
def cached_msci(start_date, end_date, fx_data):
    return lib.load_msci_world(start_date, end_date, fx_data)


@st.cache_data(ttl=3600, show_spinner="Running the rolling-window backtests...")
def cached_rolling(returns, risk_free_daily, window_size, rebalance_freq):
    rw_mv, oos_mv, _ = lib.rolling_mean_variance(returns, risk_free_daily, window_size, rebalance_freq)
    rw_eq, oos_eq, _ = lib.rolling_equal_weight(returns, risk_free_daily, window_size, rebalance_freq)
    rw_minvar, oos_minvar, _ = lib.rolling_min_variance(returns, window_size, rebalance_freq)
    return rw_mv, oos_mv, rw_eq, oos_eq, rw_minvar, oos_minvar


@st.cache_data(ttl=3600, show_spinner=False)
def cached_best_params(returns, risk_free_daily, risk_free_rate, msci_returns, strategy):
    """Find the most robust (window_size, rebalance_freq) for `strategy` by
    running the same grid-search + robustness methodology as the
    Optimization tab, using the SAME default grid as that tab's sliders
    (see DEFAULT_* constants above) - so this always agrees with what the
    Optimization tab would show for this strategy at its default settings.
    Cached so this only runs once per data pull, not on every questionnaire
    interaction."""
    max_days = len(returns)
    window_sizes = sorted(set(np.linspace(*DEFAULT_WINDOW_RANGE, DEFAULT_N_WINDOW_POINTS).astype(int)))
    rebalance_freqs = sorted(set(np.linspace(*DEFAULT_REBALANCE_RANGE, DEFAULT_N_REBALANCE_POINTS).astype(int)))
    time_frame_days_list = sorted(set(d for d in [126, 252, max_days] if d <= max_days))
    if not time_frame_days_list:
        time_frame_days_list = [max_days]

    grid = lib.optimize_grid(returns, risk_free_daily, risk_free_rate, strategy,
                              window_sizes, rebalance_freqs, time_frame_days_list,
                              benchmark_returns=msci_returns)
    robustness = lib.compute_robustness(grid)
    if robustness.empty:
        return None
    best = robustness.iloc[0]  # already sorted: highest pct_outperform, then mean_excess_return
    return int(best["window_size"]), int(best["rebalance_freq"])


@st.cache_data(ttl=3600, show_spinner="Downloading hedge fund proxies...")
def cached_hf_data(tickers, years, today_str):
    """Daily USD prices for the hedge fund proxies + the MSCI World benchmark."""
    end = pd.Timestamp(today_str)
    start = end - pd.DateOffset(years=years)
    return lib.load_prices_usd(list(tickers) + [lib.HEDGE_FUND_BENCHMARK], start, end)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_hf_risk_free(years, today_str):
    end = pd.Timestamp(today_str)
    return lib.average_risk_free_rate(end - pd.DateOffset(years=years), end)


@st.cache_data(ttl=3600, show_spinner="Fetching financial statements...")
def cached_company_profile(ticker):
    return lib.load_company_profile(ticker)


def pct(x, d=2):
    try:
        return f"{x * 100:.{d}f}%"
    except (TypeError, ValueError):
        return "-"


# ---------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------
st.sidebar.title("Settings")

tickers = st.sidebar.multiselect(
    "Universe", options=lib.DEFAULT_TICKERS, default=lib.DEFAULT_TICKERS,
    accept_new_options=True,
    help="Remove a ticker to exclude it, or type any other Yahoo Finance ticker to add it "
         "(e.g. AAPL, VOD.L, 7203.T).",
)

_custom_tickers = tuple(sorted(t for t in tickers if t not in lib.DEFAULT_CURRENCY_MAP))
if _custom_tickers:
    with st.sidebar.spinner(f"Detecting currency for {', '.join(_custom_tickers)}..."):
        _detected_currencies = cached_detect_currencies(_custom_tickers)
else:
    _detected_currencies = {}

currency_map = {
    t: lib.DEFAULT_CURRENCY_MAP.get(t, _detected_currencies.get(t, ("USD", 1.0))[0])
    for t in tickers
}
# Factor applied to the raw Yahoo price before FX conversion: e.g. 0.01 for a
# London stock quoted in pence ("GBp"). Known for the default tickers, detected
# for the ones typed in by the user.
price_scale = {t: lib.DEFAULT_PRICE_SCALE[t] for t in tickers if t in lib.DEFAULT_PRICE_SCALE}
price_scale.update({
    t: _detected_currencies[t][1]
    for t in tickers
    if t in _detected_currencies and _detected_currencies[t][1] != 1.0
})

today = datetime.today()
MIN_DATE = datetime(2025, 6, 27)
default_start = MIN_DATE   # the analysis starts on 27 June 2025 by default
date_range = st.sidebar.date_input(
    "Price history", value=(default_start, today),
    min_value=MIN_DATE, max_value=today,
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = default_start, today

st.sidebar.markdown("---")
run_button = st.sidebar.button("Run / refresh analysis", type="primary", use_container_width=True)

if not tickers:
    st.warning("Select at least one ticker in the sidebar to begin.")
    st.stop()

if "has_run" not in st.session_state:
    st.session_state.has_run = False
if run_button:
    st.session_state.has_run = True
if not st.session_state.has_run:
    st.title("📊 Portfolio Dashboard")
    st.info("Set your universe and date range in the sidebar, then click **Run / refresh analysis**.")
    st.stop()

# ---------------------------------------------------------------------
# Core pipeline (cached)
# ---------------------------------------------------------------------
try:
    prices, fx_data = cached_prices(tuple(tickers), tuple(sorted(currency_map.items())),
                                     tuple(sorted(price_scale.items())), start_date, end_date)
except Exception as e:
    st.error(f"Could not download price data: {e}")
    st.stop()

_empty_tickers = [t for t in prices.columns if prices[t].dropna().empty]
if _empty_tickers:
    st.warning(
        f"No price data found for: {', '.join(_empty_tickers)}. Check the ticker spelling on "
        f"Yahoo Finance (finance.yahoo.com) - they were kept in the universe but will show as "
        f"blank/zero everywhere below."
    )

returns = lib.compute_returns(prices)
summary_stats = lib.compute_summary_stats(returns)
risk_free_daily, risk_free_rate = cached_risk_free(start_date, end_date, tuple(prices.index))
asset_info = cached_asset_info(tuple(tickers))

st.title("📊 Portfolio Dashboard")
st.caption(f"{len(tickers)} assets • base currency CHF • {start_date} → {end_date}")

tab_assets, tab_fund, tab_construction, tab_oos, tab_optim, tab_client, tab_hf, tab_data = st.tabs(
    ["Assets", "Fundamentals", "Portfolio Construction", "Out-of-Sample", "Optimization", "Client",
     "Hedge Funds", "Raw Data"]
)

# ---------------------------------------------------------------------
# Tab 1: Assets
# ---------------------------------------------------------------------
with tab_assets:
    st.subheader("Selected assets")
    display_info = asset_info.copy()
    display_info.insert(1, "Currency", [currency_map.get(t, "-") for t in display_info.index])
    st.dataframe(display_info, use_container_width=True)

    st.subheader("Price evolution (CHF)")
    fig = px.line(prices, title=None)
    fig.update_layout(yaxis_title="Price (CHF)", legend_title="")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cumulative performance")
    cum = (1 + returns.fillna(0)).cumprod()
    fig = px.line(cum, title=None)
    fig.update_layout(yaxis_tickformat=",.0%", yaxis_title="Cumulative performance", legend_title="")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Statistics")
    fmt_stats = summary_stats.copy()
    for c in fmt_stats.columns:
        fmt_stats[c] = fmt_stats[c].map(pct)
    st.dataframe(fmt_stats, use_container_width=True)

    st.subheader("Correlation matrix")
    corr_matrix = lib.compute_correlation_matrix(returns, asset_info["Name"].to_dict())
    if corr_matrix.shape[0] < 2:
        st.info("Select at least 2 assets with price data to display a correlation matrix.")
    else:
        fig = px.imshow(
            corr_matrix, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            text_auto=".2f", aspect="auto",
        )
        fig.update_layout(height=max(500, 45 * corr_matrix.shape[0]),
                          coloraxis_colorbar=dict(title="Correlation"))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Pearson correlation of daily returns (in CHF) over the selected period. "
                   "Lower correlation between two assets means better diversification between them.")

# ---------------------------------------------------------------------
# Tab 2: Portfolio Construction (in-sample)
# ---------------------------------------------------------------------
with tab_construction:
    st.subheader("Optimized portfolios (in-sample)")

    w_mv = lib.optimize_max_sharpe(returns, risk_free_daily)
    w_minvar = lib.optimize_min_variance(returns)
    w_eq = lib.equal_weights(returns)

    weights_df = pd.DataFrame({
        "Mean-Variance": w_mv, "Min-Variance": w_minvar, "Equally-Weighted": w_eq,
    })
    weights_df.index = [asset_info.loc[t, "Name"] if t in asset_info.index else t for t in weights_df.index]

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("**Portfolio weights**")
        st.dataframe(weights_df.style.format("{:.1%}"), use_container_width=True)
    with col2:
        fig = px.bar(weights_df, barmode="group")
        fig.update_layout(yaxis_tickformat=",.0%", yaxis_title="Weight", legend_title="")
        st.plotly_chart(fig, use_container_width=True)

    port_returns = pd.DataFrame({
        "Mean-Variance": (returns * w_mv.values).sum(axis=1),
        "Min-Variance": (returns * w_minvar.values).sum(axis=1),
        "Equally-Weighted": (returns * w_eq.values).sum(axis=1),
    })

    with st.spinner("Building the composite benchmark..."):
        benchmark_composite, bench_weights = cached_benchmark(w_mv, currency_map, start_date, end_date)
    port_returns["Benchmark (composite)"] = benchmark_composite.reindex(port_returns.index).fillna(0)

    st.subheader("Performance vs. composite benchmark")
    cum_port = (1 + port_returns.fillna(0)).cumprod()
    fig = px.line(cum_port)
    fig.update_layout(yaxis_tickformat=",.0%", yaxis_title="Cumulative performance", legend_title="")
    st.plotly_chart(fig, use_container_width=True)

    port_stats = lib.compute_summary_stats(port_returns)
    sharpe = (port_stats["Annualized Return"] - risk_free_rate) / port_stats["Annualized Volatility"]
    port_stats["Sharpe Ratio"] = sharpe

    fmt_port_stats = port_stats.copy()
    for c in ["Annualized Return", "Annualized Volatility", "Daily VaR 95%", "Daily Expected Shortfall 95%"]:
        fmt_port_stats[c] = fmt_port_stats[c].map(pct)
    fmt_port_stats["Sharpe Ratio"] = fmt_port_stats["Sharpe Ratio"].map(lambda x: f"{x:.2f}")
    st.dataframe(fmt_port_stats, use_container_width=True)

    with st.expander("Composite benchmark composition"):
        st.dataframe(bench_weights.map(lambda x: f"{x:.1%}").rename("Weight"), use_container_width=True)

# ---------------------------------------------------------------------
# Tab 3: Out-of-sample rolling window
# ---------------------------------------------------------------------
with tab_oos:
    st.subheader("Out-of-sample rolling window")

    c1, c2 = st.columns(2)
    with c1:
        window_size = st.slider("Lookback window (trading days)", 60, 252, 252, step=1,
                                 help="History used to re-optimize the Mean-Variance portfolio at each rebalance.")
    with c2:
        rebalance_freq = st.slider("Rebalance frequency (trading days)", 5, 252, 21, step=1,
                                    help="21 trading days ≈ 1 month. 252 ≈ 1 year (i.e. no rebalancing within the period).")
    st.caption(f"Current setting: lookback = {window_size}d, rebalance every {rebalance_freq}d.")

    rw_mv, oos_mv, rw_eq, oos_eq, rw_minvar, oos_minvar = cached_rolling(returns, risk_free_daily, window_size, rebalance_freq)

    if oos_mv.empty and oos_eq.empty and oos_minvar.empty:
        st.warning(
            f"Not enough history yet: {len(returns)} observations available, "
            f"but the lookback window requires at least {window_size}. "
            f"Widen the date range or shorten the lookback window in the sidebar."
        )
    else:
        st.caption(
            "⚠️ Data caveat: with a limited price history, these rolling-window portfolios have only "
            "gone through a handful of rebalances so far. Treat this as an early, directional check of "
            "the mechanism rather than a statistically meaningful track record."
        )

        with st.spinner("Fetching MSCI World..."):
            msci_returns = cached_msci(start_date, end_date, fx_data)

        comp = pd.DataFrame({
            "Mean-Variance (rolling)": oos_mv,
            "Equally-Weighted (rolling)": oos_eq,
            "Min-Variance (rolling)": oos_minvar,
            "MSCI World": msci_returns.reindex(oos_mv.index if not oos_mv.empty else oos_eq.index),
        })
        cum_oos = lib.rebase_to_zero(comp)

        st.markdown("**Out-of-sample portfolios vs MSCI World** (rebased to 0% at inception)")
        fig = px.line(cum_oos)
        fig.update_layout(yaxis_tickformat=",.0%", yaxis_title="Cumulative performance", legend_title="")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Out-of-sample portfolio statistics**")
        var_method_label = st.radio(
            "Monthly VaR / Expected Shortfall method",
            ["Square-root-of-time (from daily history)", "Overlapping 21-day returns"],
            horizontal=True, key="oos_var_method",
            help="Square-root-of-time scales the daily distribution to one month (21 trading days) and "
                 "works on short histories. Overlapping 21-day returns reads the 5% tail of rolling "
                 "monthly returns directly (no scaling assumption) but needs at least ~40 days.",
        )
        var_method = "overlapping" if var_method_label.startswith("Overlapping") else "sqrt_time"
        oos_stats = lib.oos_portfolio_stats(comp, risk_free_rate, method=var_method)
        st.session_state["oos_stats"] = oos_stats

        if oos_stats.empty:
            st.info("Not enough out-of-sample observations to compute statistics.")
        else:
            st.dataframe(
                oos_stats.style.format({
                    "Observations (days)": "{:.0f}", "Annualized Return": "{:.2%}",
                    "Annualized Variance": "{:.4f}", "Annualized Volatility": "{:.2%}",
                    "Monthly VaR 95%": "{:.2%}", "Monthly Expected Shortfall 95%": "{:.2%}",
                    "Sharpe Ratio": "{:.2f}",
                }, na_rep="n/a"),
                use_container_width=True,
            )
            _n_days = int(oos_stats["Observations (days)"].min())
            if _n_days < 60:
                st.warning(
                    f"Only {_n_days} days of out-of-sample history: annualized figures and the 5% tail "
                    f"(VaR / Expected Shortfall) are very noisy. Read them as indicative."
                )
            if oos_stats["Monthly VaR 95%"].isna().any():
                st.info("The overlapping-returns method needs at least ~40 days of history: switch to "
                        "square-root-of-time or widen the date range.")
            st.caption(
                "Daily out-of-sample returns, annualized linearly: return = mean x 252, variance = daily "
                "variance x 252 (volatility = its square root). Sharpe = (annualized return - average US "
                "3-month T-bill rate over the loaded period) / annualized volatility. 'Monthly' means 21 "
                "trading days; VaR and Expected Shortfall are returns at the 95% level (negative = loss), "
                "ES being the average return in the worst 5% of cases. MSCI World is shown over the same "
                "dates for reference."
            )

        st.markdown("**Evolution of out-of-sample weights**")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.caption("Mean-Variance (rolling)")
            w = rw_mv.dropna().rename(columns=lambda t: asset_info.loc[t, "Name"] if t in asset_info.index else t)
            if not w.empty:
                fig = px.line(w)
                fig.update_layout(yaxis_tickformat=",.0%", yaxis_title="Weight", legend_title="",
                                   height=350, legend=dict(font=dict(size=8)))
                st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.caption("Equally-Weighted (rolling)")
            w = rw_eq.dropna().rename(columns=lambda t: asset_info.loc[t, "Name"] if t in asset_info.index else t)
            if not w.empty:
                fig = px.line(w)
                fig.update_layout(yaxis_tickformat=",.0%", yaxis_title="Weight", legend_title="",
                                   height=350, legend=dict(font=dict(size=8)))
                st.plotly_chart(fig, use_container_width=True)
        with col3:
            st.caption("Min-Variance (rolling)")
            w = rw_minvar.dropna().rename(columns=lambda t: asset_info.loc[t, "Name"] if t in asset_info.index else t)
            if not w.empty:
                fig = px.line(w)
                fig.update_layout(yaxis_tickformat=",.0%", yaxis_title="Weight", legend_title="",
                                   height=350, legend=dict(font=dict(size=8)))
                st.plotly_chart(fig, use_container_width=True)

        if not rw_mv.dropna().empty:
            st.markdown("**Latest weights breakdown - Mean-Variance (rolling)**")
            latest = rw_mv.dropna().iloc[-1].sort_values(ascending=False)
            latest.index = [asset_info.loc[t, "Name"] if t in asset_info.index else t for t in latest.index]

            c1, c2 = st.columns(2)
            with c1:
                sector_w = {}
                for t, w in rw_mv.dropna().iloc[-1].items():
                    s = asset_info.loc[t, "Sector"] if t in asset_info.index else "Not classified"
                    s = s if s and s != "-" else "Not classified"
                    sector_w[s] = sector_w.get(s, 0.0) + w
                fig = px.pie(values=list(sector_w.values()), names=list(sector_w.keys()), title="By sector")
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                ccy_w = {}
                for t, w in rw_mv.dropna().iloc[-1].items():
                    c = currency_map.get(t, "Not classified")
                    ccy_w[c] = ccy_w.get(c, 0.0) + w
                fig = px.pie(values=list(ccy_w.values()), names=list(ccy_w.keys()), title="By currency")
                st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------
# Tab 4: Parameter optimization (window size x rebalance freq x time frame)
# ---------------------------------------------------------------------
with tab_optim:
    st.subheader("Optimize lookback window & rebalance frequency")
    st.caption(
        "Grid search over the rolling-window strategy's two parameters, repeated across several "
        "time frames sliced from the price history already loaded in the sidebar (no additional "
        "download). Each point in the 3D chart below is one backtest, colored by how much it "
        "outperformed (green) or underperformed (red) MSCI World over the exact same realized dates. "
        "Below the chart, a robustness view checks which (window, rebalance) combinations beat MSCI "
        "World consistently across time frames, rather than in just one."
    )

    strategy = st.selectbox("Strategy to optimize", ["Mean-Variance", "Min-Variance", "Equally-Weighted"])

    c1, c2 = st.columns(2)
    with c1:
        window_range = st.slider("Window size range (trading days)", 60, 252, DEFAULT_WINDOW_RANGE, step=1)
        n_window_points = st.slider("Number of window sizes to test", 2, 20, DEFAULT_N_WINDOW_POINTS)
    with c2:
        rebalance_range = st.slider("Rebalance frequency range (trading days)", 5, 252, DEFAULT_REBALANCE_RANGE, step=1)
        n_rebalance_points = st.slider("Number of rebalance frequencies to test", 2, 10, DEFAULT_N_REBALANCE_POINTS)

    max_days_available = len(returns)
    time_frame_options = {
        "3 months": 63, "6 months": 126, "9 months": 189,
        "12 months": 252, "Full period loaded": max_days_available,
    }
    time_frame_options = {k: v for k, v in time_frame_options.items() if v <= max_days_available or k == "Full period loaded"}
    selected_time_frames = st.multiselect(
        "Time frames to test",
        options=list(time_frame_options.keys()),
        default=[k for k in ["6 months", "12 months", "Full period loaded"] if k in time_frame_options],
        help="Each length is tested across every non-overlapping period of that length available in the "
             "loaded price history (e.g. '3 months' tests every distinct 3-month period, not just the "
             "latest one) - this is what makes the robustness check below meaningful.",
    )

    window_sizes = sorted(set(np.linspace(window_range[0], window_range[1], n_window_points).astype(int)))
    rebalance_freqs = sorted(set(np.linspace(rebalance_range[0], rebalance_range[1], n_rebalance_points).astype(int)))
    time_frame_days = sorted(set(time_frame_options[k] for k in selected_time_frames))

    if time_frame_days:
        period_preview = lib.generate_period_slices(returns, risk_free_daily, time_frame_days)
        periods_per_tf = {}
        for p in period_preview:
            periods_per_tf[p["time_frame_days"]] = p["n_periods"]
        label_by_days = {v: k for k, v in time_frame_options.items()}
        preview_lines = ", ".join(
            f"{label_by_days.get(d, f'{d}d')}: {n} non-overlapping period(s)"
            for d, n in sorted(periods_per_tf.items())
        )
        st.caption(f"Periods generated per time frame — {preview_lines}.")
        n_total_periods = len(period_preview)
    else:
        n_total_periods = 0

    n_combos = len(window_sizes) * len(rebalance_freqs) * n_total_periods
    st.caption(f"This will run {n_combos} backtests ({n_total_periods} periods × "
               f"{len(window_sizes)} window sizes × {len(rebalance_freqs)} rebalance frequencies). "
               f"Larger grids take longer.")
    if n_combos > 300:
        st.warning(
            "This is a large grid and may take a while to run. Consider reducing the number of "
            "window sizes / rebalance frequencies tested, or the number of time frames selected."
        )

    if st.button("Run optimization", type="primary"):
        if n_combos == 0:
            st.warning("Select at least one time frame above.")
        else:
            with st.spinner("Fetching MSCI World for the benchmark comparison..."):
                msci_returns_optim = cached_msci(start_date, end_date, fx_data)
            progress_bar = st.progress(0.0)
            grid = lib.optimize_grid(
                returns, risk_free_daily, risk_free_rate, strategy,
                window_sizes, rebalance_freqs, time_frame_days,
                benchmark_returns=msci_returns_optim,
                progress_callback=progress_bar.progress,
            )
            progress_bar.empty()
            st.session_state["optim_grid"] = grid
            st.session_state["optim_strategy"] = strategy

    if "optim_grid" in st.session_state:
        grid = st.session_state["optim_grid"]
        valid = grid.dropna(subset=["Excess Return vs Benchmark"])

        if valid.empty:
            st.warning(
                "No combination produced a valid result - every window size was longer than the "
                "time frame tested, or there weren't enough overlapping dates with MSCI World. "
                "Reduce the window size range or add a longer time frame."
            )
        else:
            time_frame_labels = {v: k for k, v in time_frame_options.items()}
            valid = valid.copy()
            valid["Time frame"] = valid["time_frame_days"].map(lambda d: time_frame_labels.get(d, f"{d}d"))
            valid["Period"] = valid.apply(
                lambda r: f"{r['Time frame']} ({r['period_index'] + 1}/{r['n_periods']}): "
                          f"{r['period_start'].strftime('%d.%m.%Y')} → {r['period_end'].strftime('%d.%m.%Y')}",
                axis=1,
            )

            only_outperform = st.checkbox("Show only combinations that outperform MSCI World", value=False)
            plot_data = valid[valid["Outperforms"]] if only_outperform else valid

            n_out = int(valid["Outperforms"].sum())
            st.caption(f"{n_out} / {len(valid)} (window, rebalance, period) combinations outperform MSCI World.")

            if plot_data.empty:
                st.warning("No combination outperforms MSCI World in this grid - try a wider parameter range.")
            else:
                st.markdown(f"**3D parameter surface — {st.session_state['optim_strategy']} vs MSCI World** "
                            "(rebalance frequency × lookback window × time frame, colored by excess annualized "
                            "return; each time-frame length shows one point per non-overlapping period tested)")
                max_abs_excess = max(abs(plot_data["Excess Return vs Benchmark"].min()),
                                      abs(plot_data["Excess Return vs Benchmark"].max()), 1e-6)
                fig3d = go.Figure(data=[go.Scatter3d(
                    x=plot_data["rebalance_freq"], y=plot_data["window_size"], z=plot_data["time_frame_days"],
                    mode="markers",
                    marker=dict(
                        size=6, color=plot_data["Excess Return vs Benchmark"], colorscale="RdYlGn",
                        cmin=-max_abs_excess, cmax=max_abs_excess,
                        colorbar=dict(title="Excess return<br>vs MSCI World"), showscale=True,
                    ),
                    text=[f"Rebalance: {r}d<br>Window: {w}d<br>{period}<br>"
                          f"Excess vs MSCI World: {ex:+.2%}<br>Strategy: {ar:.2%}<br>MSCI World: {br:.2%}<br>"
                          f"Sharpe: {s:.2f}"
                          for r, w, period, ex, ar, br, s in zip(
                              plot_data["rebalance_freq"], plot_data["window_size"], plot_data["Period"],
                              plot_data["Excess Return vs Benchmark"], plot_data["Annualized Return"],
                              plot_data["Benchmark Annualized Return"], plot_data["Sharpe Ratio"])],
                    hoverinfo="text",
                )])
                fig3d.update_layout(
                    scene=dict(
                        xaxis_title="Rebalance frequency (days)",
                        yaxis_title="Lookback window (days)",
                        zaxis_title="Time frame (trading days)",
                    ),
                    height=650, margin=dict(l=0, r=0, b=0, t=30),
                )
                st.plotly_chart(fig3d, use_container_width=True)

                best = valid.loc[valid["Excess Return vs Benchmark"].idxmax()]
                st.success(
                    f"Best single combination vs MSCI World: window = {int(best['window_size'])}d, "
                    f"rebalance = {int(best['rebalance_freq'])}d, period = {best['Period']} "
                    f"→ excess return {best['Excess Return vs Benchmark']:+.2%} "
                    f"(strategy {best['Annualized Return']:.2%} vs MSCI World "
                    f"{best['Benchmark Annualized Return']:.2%}, Sharpe {best['Sharpe Ratio']:.2f}). "
                    f"See the robustness view below for combinations that perform well consistently, "
                    f"not just in this one period."
                )

                with st.expander("Full grid results (one row per window, rebalance, and individual period)"):
                    display_grid = valid[["Period", "window_size", "rebalance_freq",
                                           "Annualized Return", "Benchmark Annualized Return",
                                           "Excess Return vs Benchmark", "Outperforms",
                                           "Annualized Volatility", "Sharpe Ratio", "n_obs"]]
                    display_grid = display_grid.rename(columns={"window_size": "Window (days)",
                                                                  "rebalance_freq": "Rebalance (days)"})
                    display_grid = display_grid.sort_values("Excess Return vs Benchmark", ascending=False)
                    st.dataframe(
                        display_grid.style.format({
                            "Annualized Return": "{:.2%}", "Benchmark Annualized Return": "{:.2%}",
                            "Excess Return vs Benchmark": "{:+.2%}", "Annualized Volatility": "{:.2%}",
                            "Sharpe Ratio": "{:.2f}",
                        }),
                        use_container_width=True,
                    )
                st.caption(
                    "⚠️ Reminder: with a limited price history, many of these backtests only cover a "
                    "handful of rebalances. Treat outperformance here as a directional signal, not a "
                    "robust result - re-running this once more price history has accumulated is "
                    "recommended before acting on it."
                )

                st.markdown("---")
                st.markdown("### Robustness across time frames")
                st.caption(
                    "For each (rolling window, rebalance frequency) pair, this collapses the time-frame "
                    "axis of the grid above into a single robustness score: in how many of the tested "
                    "time frames did this combination beat MSCI World? A combination that only wins in "
                    "one time frame is more likely to be a lucky fit than a genuinely good rule."
                )

                robustness = lib.compute_robustness(grid)
                if robustness.empty or robustness["n_timeframes_tested"].max() < 2:
                    st.info(
                        "Only one period was tested in total (e.g. you selected only 'Full period loaded'). "
                        "Select at least one time frame shorter than the full period above and re-run the "
                        "optimization to get multiple non-overlapping periods to assess robustness across."
                    )
                else:
                    heat = robustness.pivot(index="window_size", columns="rebalance_freq", values="pct_outperform")
                    fig_heat = px.imshow(
                        heat, color_continuous_scale="RdYlGn", zmin=0, zmax=1, aspect="auto",
                        labels=dict(x="Rebalance frequency (days)", y="Lookback window (days)",
                                    color="% time frames<br>outperformed"),
                        text_auto=".0%",
                    )
                    fig_heat.update_layout(height=450)
                    st.plotly_chart(fig_heat, use_container_width=True)

                    n_fully_robust = int(robustness["fully_robust"].sum())
                    st.caption(
                        f"{n_fully_robust} / {len(robustness)} combinations beat MSCI World in "
                        f"**every** time frame tested (dark green cells above, 100%)."
                    )

                    if n_fully_robust > 0:
                        best_robust = robustness[robustness["fully_robust"]].sort_values(
                            "mean_excess_return", ascending=False
                        ).iloc[0]
                        st.success(
                            f"Most robust combination: window = {int(best_robust['window_size'])}d, "
                            f"rebalance = {int(best_robust['rebalance_freq'])}d → beats MSCI World in "
                            f"all {int(best_robust['n_timeframes_tested'])} time frames tested "
                            f"(excess return: worst {best_robust['worst_excess_return']:+.2%}, "
                            f"mean {best_robust['mean_excess_return']:+.2%}, "
                            f"best {best_robust['best_excess_return']:+.2%})."
                        )
                    else:
                        st.warning(
                            "No combination beats MSCI World in every time frame tested with the current "
                            "grid - widen the parameter ranges or reduce the number of time frames."
                        )

                    with st.expander("Full robustness ranking"):
                        display_robust = robustness.rename(columns={
                            "window_size": "Window (days)", "rebalance_freq": "Rebalance (days)",
                            "n_timeframes_tested": "Time frames tested",
                            "n_timeframes_outperform": "Time frames outperformed",
                            "pct_outperform": "% outperformed",
                            "mean_excess_return": "Mean excess return",
                            "worst_excess_return": "Worst-case excess return",
                            "best_excess_return": "Best-case excess return",
                            "mean_sharpe": "Mean Sharpe",
                            "fully_robust": "Fully robust",
                        })
                        st.dataframe(
                            display_robust.style.format({
                                "% outperformed": "{:.0%}", "Mean excess return": "{:+.2%}",
                                "Worst-case excess return": "{:+.2%}", "Best-case excess return": "{:+.2%}",
                                "Mean Sharpe": "{:.2f}",
                            }),
                            use_container_width=True,
                        )

# ---------------------------------------------------------------------
# Tab 4: Raw data / export
# ---------------------------------------------------------------------
with tab_client:
    st.subheader("Client risk profiling")
    st.caption(
        "Complete the suitability questionnaire below to determine the client's risk category and "
        "the resulting blend between the Minimum-Variance and Mean-Variance portfolios. Both "
        "portfolios use their most robust rolling-window / rebalancing-frequency combination and "
        "their LATEST out-of-sample weights - i.e. what each strategy would hold today if it had "
        "been run live, not a backward-looking in-sample fit. The robustness search always uses the "
        "Optimization tab's *default* grid (window 60-252d, rebalance 5-126d, 6/12 months + full "
        "period) - if you change the sliders on that tab, results shown there may differ from this "
        "tab, which always uses the same reproducible default."
    )

    with st.form("client_questionnaire"):
        answers = []
        current_theme = None
        for i, q in enumerate(lib.QUESTIONNAIRE):
            if q["theme"] != current_theme:
                st.markdown(f"**{q['theme']}**")
                current_theme = q["theme"]
            labels = [opt[0] for opt in q["options"]]
            choice = st.radio(q["question"], labels, index=None, key=f"client_q_{i}")
            answers.append((q, choice))

        st.markdown("**Investment amount**")
        capital_amount = st.number_input(
            "Amount to invest (CHF, for reference only - does not affect the risk score)",
            min_value=0, value=500000, step=10000,
        )

        submitted = st.form_submit_button("Calculate risk profile & build portfolio", type="primary")

    if submitted:
        if any(choice is None for _, choice in answers):
            st.warning("Please answer every question before submitting.")
        else:
            score = sum(dict(q["options"])[choice] for q, choice in answers)
            st.session_state["client_score"] = score
            st.session_state["client_category"] = lib.score_to_risk_category(score)
            st.session_state["client_capital"] = capital_amount

    if "client_category" in st.session_state:
        category = st.session_state["client_category"]
        score = st.session_state["client_score"]
        capital_amount = st.session_state["client_capital"]
        w_minvar_ratio, w_meanvar_ratio = lib.RISK_BLEND[category]

        st.markdown("---")
        st.markdown(f"### Result: **{category}**")
        st.caption(f"Questionnaire score: {score} / {lib.QUESTIONNAIRE_MAX_SCORE}")
        st.info(
            f"Recommended allocation: **{w_minvar_ratio:.0%} Minimum-Variance** portfolio + "
            f"**{w_meanvar_ratio:.0%} Mean-Variance** portfolio."
        )

        with st.spinner("Finding the most robust parameters for each strategy..."):
            msci_returns_client = cached_msci(start_date, end_date, fx_data)
            best_mv = cached_best_params(returns, risk_free_daily, risk_free_rate, msci_returns_client, "Mean-Variance")
            best_minvar = cached_best_params(returns, risk_free_daily, risk_free_rate, msci_returns_client, "Min-Variance")

        if best_mv is None or best_minvar is None:
            st.error(
                "Could not determine robust parameters with the current price history - try widening "
                "the date range in the sidebar."
            )
        else:
            mv_window, mv_rebal = best_mv
            minvar_window, minvar_rebal = best_minvar

            with st.expander("Parameters used (most robust per strategy)"):
                st.write(f"Mean-Variance: lookback window = {mv_window} days, rebalance every {mv_rebal} days")
                st.write(f"Min-Variance: lookback window = {minvar_window} days, rebalance every {minvar_rebal} days")

            rw_mv_final, oos_mv_final, _ = lib.rolling_mean_variance(returns, risk_free_daily, mv_window, mv_rebal)
            rw_minvar_final, oos_minvar_final, _ = lib.rolling_min_variance(returns, minvar_window, minvar_rebal)

            if rw_mv_final.dropna().empty or rw_minvar_final.dropna().empty:
                st.error(
                    "Not enough out-of-sample history yet to build a live portfolio with these "
                    "parameters - try widening the date range in the sidebar."
                )
            else:
                latest_mv = rw_mv_final.dropna().iloc[-1]
                latest_minvar = rw_minvar_final.dropna().iloc[-1]
                combined_weights = lib.blend_weights(latest_minvar, latest_mv, category)

                display_weights = combined_weights.rename(
                    index=lambda t: asset_info.loc[t, "Name"] if t in asset_info.index else t
                ).sort_values(ascending=False)

                st.markdown("### Recommended portfolio")
                col1, col2 = st.columns([1, 1])
                with col1:
                    st.dataframe(display_weights.map(lambda x: f"{x:.1%}").rename("Weight"),
                                 use_container_width=True)
                    if capital_amount:
                        st.caption("Indicative allocation in CHF:")
                        st.dataframe(
                            (display_weights * capital_amount).map(lambda x: f"{x:,.0f} CHF").rename("Amount"),
                            use_container_width=True,
                        )
                with col2:
                    fig = px.pie(values=display_weights.values, names=display_weights.index,
                                 title="Combined portfolio weights")
                    st.plotly_chart(fig, use_container_width=True)

                st.markdown("### Diversification")
                c1, c2 = st.columns(2)
                with c1:
                    sector_w = {}
                    for t, w in combined_weights.items():
                        s = asset_info.loc[t, "Sector"] if t in asset_info.index else "Not classified"
                        s = s if s and s != "-" else "Not classified"
                        sector_w[s] = sector_w.get(s, 0.0) + w
                    fig = px.pie(values=list(sector_w.values()), names=list(sector_w.keys()), title="By sector")
                    st.plotly_chart(fig, use_container_width=True)
                with c2:
                    ccy_w = {}
                    for t, w in combined_weights.items():
                        c = currency_map.get(t, "Not classified")
                        ccy_w[c] = ccy_w.get(c, 0.0) + w
                    fig = px.pie(values=list(ccy_w.values()), names=list(ccy_w.keys()), title="By currency")
                    st.plotly_chart(fig, use_container_width=True)

                common_idx = oos_mv_final.index.intersection(oos_minvar_final.index)
                if len(common_idx) > 5:
                    combined_oos = (w_minvar_ratio * oos_minvar_final.loc[common_idx]
                                     + w_meanvar_ratio * oos_mv_final.loc[common_idx])
                    comp = pd.DataFrame({
                        "Your portfolio": combined_oos,
                        "MSCI World": msci_returns_client.reindex(common_idx),
                    })
                    cum = lib.rebase_to_zero(comp)
                    st.markdown("### Recent out-of-sample performance (illustrative)")
                    # ADD: make the actual start date explicit, rather than leaving the user to
                    # infer it from the chart. The combined series can only start once BOTH
                    # strategies have enough lookback history - i.e. at the longer of the two
                    # windows - which is exactly what the index intersection above enforces.
                    longer_window = max(mv_window, minvar_window)
                    longer_strategy = "Min-Variance" if minvar_window >= mv_window else "Mean-Variance"
                    st.caption(
                        f"Combined performance starts on **{common_idx[0].strftime('%d.%m.%Y')}** "
                        f"({longer_window} trading days into the loaded history) - the point where "
                        f"BOTH strategies have enough lookback data, driven by {longer_strategy}'s "
                        f"{longer_window}-day window (the longer of the two)."
                    )
                    fig = px.line(cum)
                    fig.update_layout(yaxis_tickformat=",.0%", yaxis_title="Cumulative performance",
                                       legend_title="")
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption(
                        "⚠️ Based on a limited out-of-sample history - illustrative only, not a "
                        "guarantee of future performance."
                    )
                else:
                    longer_window = max(mv_window, minvar_window)
                    st.info(
                        f"Not enough overlapping out-of-sample history yet to chart combined "
                        f"performance: the longer of the two lookback windows "
                        f"({longer_window} days) leaves too few trading days after it within the "
                        f"loaded price history. Widen the date range in the sidebar to see this chart."
                    )

# ---------------------------------------------------------------------
# Tab: Fundamentals (bottom-up company analysis)
# ---------------------------------------------------------------------
def _fmt_x(v, d=1):
    return "n/a" if v is None or pd.isna(v) else f"{v:.{d}f}x"


def _fmt_pct(v, d=1):
    return "n/a" if v is None or pd.isna(v) else f"{v:.{d}%}"


_PCT_RATIOS = ["Gross Margin", "EBIT Margin", "EBITDA Margin", "Net Margin", "FCF Margin", "ROE", "ROA",
               "ROIC", "Revenue Growth", "EBIT Growth", "Net Income Growth", "FCF Conversion", "Accruals"]

with tab_fund:
    st.subheader("Company fundamentals (bottom-up)")
    st.caption(
        "Ratios and quality scores are recomputed from Yahoo Finance's annual financial statements "
        "(typically about four years). The data is not point-in-time and can be restated or incomplete, so "
        "this is a research aid, not a source of truth - and it is deliberately kept out of the backtests, "
        "which it would bias with look-ahead."
    )
    fund_choice = st.selectbox(
        "Company", options=list(tickers), accept_new_options=True, key="fund_ticker",
        help="A company of your universe, or type any Yahoo Finance ticker.",
    )
    fund_ticker = (fund_choice or "").strip().upper()
    profile = cached_company_profile(fund_ticker) if fund_ticker else None

    if profile is not None and profile["available"] and profile["market_cap_statement_ccy"] is None:
        _cap_ccy = profile["statement_currency"] or profile["listing_currency"] or "statement currency"
        manual_cap = st.number_input(
            f"Market cap override (billions, {_cap_ccy})", min_value=0.0, value=0.0, step=1.0,
            key=f"fund_mc_override_{fund_ticker}",
            help="Yahoo returned no market cap for this stock. Type it yourself, in the currency of the "
                 "financial statements, to compute the valuation multiples. Leave at 0 to ignore.",
        )
        if manual_cap > 0:
            profile = lib.rebuild_profile_with_market_cap(profile, manual_cap * 1e9)

    if profile is not None:
        st.session_state["fund_profile"] = profile
        for w in profile["warnings"]:
            (st.info if "converted" in w else st.warning)(w)
        if not profile["available"]:
            st.info(profile["message"])
        else:
            std, ratios, val = profile["std"], profile["ratios"], profile["valuation"]
            ccy = profile["statement_currency"] or profile["listing_currency"] or ""
            years = list(std.index.year.astype(str))
            st.markdown(f"### {profile['name']} ({profile['ticker']})")
            st.caption(
                f"{profile['sector'] or 'Sector n/a'} - {profile['industry'] or 'industry n/a'} | statements in "
                f"{ccy or 'n/a'}, latest fiscal year ended {std.index[-1]:%d %b %Y}. Multiples use that fiscal "
                f"year (up to 12-15 months old) and today's market cap (source: "
                f"{profile.get('market_cap_source') or 'n/a'})."
            )
            mc = profile["market_cap_statement_ccy"]
            headline = [
                (f"Market cap ({ccy or 'n/a'}, bn)", "n/a" if mc is None else f"{mc / 1e9:,.1f}"),
                ("P/E", _fmt_x(val["P/E"])), ("EV/EBITDA", _fmt_x(val["EV/EBITDA"])),
                ("FCF yield", _fmt_pct(val["FCF Yield"])), ("ROIC", _fmt_pct(ratios["ROIC"].iloc[-1])),
                ("Net debt / EBITDA", _fmt_x(ratios["Net Debt / EBITDA"].iloc[-1])),
            ]
            for col, (label, value) in zip(st.columns(6), headline):
                with col:
                    st.metric(label, value)

            with st.expander("Valuation multiples"):
                st.dataframe(pd.DataFrame({"Value": {
                    "P/E": _fmt_x(val["P/E"]), "P/B": _fmt_x(val["P/B"]), "P/S": _fmt_x(val["P/S"]),
                    "EV/EBITDA": _fmt_x(val["EV/EBITDA"]), "EV/EBIT": _fmt_x(val["EV/EBIT"]),
                    "Earnings yield (EBIT/EV)": _fmt_pct(val["Earnings Yield (EBIT/EV)"]),
                    "FCF yield": _fmt_pct(val["FCF Yield"]),
                    "Dividend yield (trailing)": _fmt_pct(val["Dividend Yield"]),
                }}), use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                fig = go.Figure()
                fig.add_bar(x=years, y=std["Revenue"] / 1e6, name="Revenue")
                fig.add_bar(x=years, y=std["NetIncome"] / 1e6, name="Net income")
                fig.update_layout(barmode="group", title="Revenue and net income",
                                  yaxis_title=f"{ccy} millions", legend_title="")
                fig.update_xaxes(type="category")
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                margins = ratios[["Gross Margin", "EBIT Margin", "Net Margin", "FCF Margin"]].copy()
                margins.index = years
                fig = px.line(margins, markers=True, title="Margins")
                fig.update_layout(yaxis_tickformat=".0%", legend_title="", xaxis_title="")
                fig.update_xaxes(type="category")
                st.plotly_chart(fig, use_container_width=True)
            c3, c4 = st.columns(2)
            with c3:
                roc = ratios[["ROE", "ROIC", "ROA"]].copy()
                roc.index = years
                fig = px.line(roc, markers=True, title="Returns on equity, invested capital and assets")
                fig.update_layout(yaxis_tickformat=".0%", legend_title="", xaxis_title="")
                fig.update_xaxes(type="category")
                st.plotly_chart(fig, use_container_width=True)
            with c4:
                fig = go.Figure()
                fig.add_bar(x=years, y=std["OperatingCashFlow"] / 1e6, name="Operating cash flow")
                fig.add_bar(x=years, y=std["FreeCashFlow"] / 1e6, name="Free cash flow")
                fig.add_bar(x=years, y=std["NetIncome"] / 1e6, name="Net income")
                fig.update_layout(barmode="group", title="Cash flow vs earnings",
                                  yaxis_title=f"{ccy} millions", legend_title="")
                fig.update_xaxes(type="category")
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Quality and risk scores")
            s1, s2, s3 = st.columns(3)
            with s1:
                pio = profile["piotroski"]
                st.metric("Piotroski F-score", f"{pio['score']} / {pio['available']}" if pio["available"] else "n/a")
                st.caption("Nine pass/fail tests of profitability, balance-sheet strength and efficiency, last "
                           "year vs the year before. 8-9 is strong, 0-2 weak.")
                tests = pio["tests"].copy()
                tests["Result"] = tests["Result"].map(
                    lambda v: "✓ pass" if v is True else "✗ fail" if v is False else "n/a")
                st.dataframe(tests[["Test", "Result"]], use_container_width=True, hide_index=True)
            with s2:
                alt = profile["altman"]
                z2, zone2 = alt["Z''"], alt["Zone''"]
                st.metric("Altman Z'' (non-manufacturers)", "n/a" if pd.isna(z2) else f"{z2:.2f} ({zone2})")
                z1, zone1 = alt["Z"], alt["Zone"]
                st.caption("Distress-risk score: above 2.6 safe, below 1.1 distress. Original Altman Z "
                           "(manufacturers; above 2.99 safe, below 1.81 distress): "
                           + ("n/a" if pd.isna(z1) else f"{z1:.2f} ({zone1})") + ".")
            with s3:
                ben = profile["beneish"]
                st.metric("Beneish M-score", "n/a" if pd.isna(ben["M"]) else f"{ben['M']:.2f}")
                if pd.isna(ben["M"]):
                    st.caption("Not computed - missing inputs: " + ", ".join(ben["missing"]) + ".")
                elif ben["flag"]:
                    st.caption("Above -1.78: warning sign of possible earnings manipulation (a screen, not proof).")
                else:
                    st.caption("Below -1.78: no earnings-manipulation warning.")
                mf = profile["magic"]
                st.caption(f"Greenblatt Magic Formula inputs - earnings yield: {_fmt_pct(mf['Earnings Yield'])}, "
                           f"return on capital: {_fmt_pct(mf['Return on Capital'])} (ranked in the comparison below).")

            with st.expander("All ratios by fiscal year"):
                shown = ratios.T.astype(object)
                for name in shown.index:
                    fmt_fn = _fmt_pct if name in _PCT_RATIOS else _fmt_x
                    shown.loc[name] = [fmt_fn(v, 1 if name in _PCT_RATIOS else 2) for v in ratios[name]]
                shown.columns = years
                st.dataframe(shown, use_container_width=True)

    st.markdown("---")
    st.markdown("### Compare the companies of your universe")
    if st.button("Load / refresh the comparison", key="fund_compare_btn"):
        st.session_state["fund_compare_ran"] = True
    if st.session_state.get("fund_compare_ran"):
        with st.spinner("Fetching the statements of every company..."):
            profs = {t: cached_company_profile(t) for t in tickers}
        comp_df = lib.compare_profiles(profs)
        st.session_state["fund_comparison"] = comp_df
        skipped = [t for t, p in profs.items() if not p["available"]]
        if skipped:
            st.caption("No financial statements (funds, ETFs or missing data): " + ", ".join(skipped))
        if comp_df.empty:
            st.info("No company with financial statements in the current universe.")
        else:
            cols = ["Name", "Sector", "P/E", "EV/EBITDA", "FCF Yield", "Earnings Yield (EBIT/EV)", "ROIC",
                    "EBIT Margin", "Revenue CAGR", "Net Debt / EBITDA", "Piotroski F-Score", "Altman Zone''",
                    "Beneish M", "Magic Formula Rank"]
            display = comp_df[cols].rename(columns={"Altman Zone''": "Altman Z'' zone"})
            st.dataframe(
                display.style.format({
                    "P/E": "{:.1f}x", "EV/EBITDA": "{:.1f}x", "FCF Yield": "{:.1%}",
                    "Earnings Yield (EBIT/EV)": "{:.1%}", "ROIC": "{:.1%}", "EBIT Margin": "{:.1%}",
                    "Revenue CAGR": "{:.1%}", "Net Debt / EBITDA": "{:.1f}x", "Piotroski F-Score": "{:.0f}",
                    "Beneish M": "{:.2f}", "Magic Formula Rank": "{:.0f}",
                }, na_rep="n/a"),
                use_container_width=True,
            )
            plot_df = comp_df.dropna(subset=["Earnings Yield (EBIT/EV)", "ROIC"])
            if len(plot_df) >= 2:
                plot_df = plot_df.reset_index().rename(columns={"index": "Ticker"})
                fig = px.scatter(plot_df, x="Earnings Yield (EBIT/EV)", y="ROIC", text="Ticker",
                                 hover_name="Name", title="Quality vs cheapness (top right = high ROIC and high "
                                                          "earnings yield)")
                fig.update_traces(textposition="top center")
                fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%")
                st.plotly_chart(fig, use_container_width=True)
            st.caption("The Magic Formula rank adds each company's rank on earnings yield and on return on "
                       "capital (1 = best) within this set only. All figures are currency-free ratios, so "
                       "companies listed in different currencies can be compared.")

# ---------------------------------------------------------------------
# Tab: Hedge funds (liquid proxies, monthly analytics)
# ---------------------------------------------------------------------
with tab_hf:
    sub_search, sub_proxies = st.tabs(["Manager search", "Proxy analytics"])

    with sub_search:
        st.subheader("Hedge fund manager search")
        st.caption(
            "Screen hedge fund managers by strategy, country of the manager and minimum size. The built-in "
            "sample is the 20 largest managers by hedge fund assets (see 'About this data'); for a real "
            "screening, upload your own universe (e.g. a Preqin, HFR or eVestment export, or an internal "
            "database) with the same columns."
        )

        uploaded = st.file_uploader(
            "Use your own manager universe (CSV)", type=["csv"], key="mgr_upload",
            help="Required columns: Manager, Strategies (several separated by | or ;), HQ Country, "
                 "AUM (USD m). Optional: HQ City, AUM as of, Source, Notes. English or French headers.",
        )
        universe = lib.seed_manager_universe()
        universe_label = f"Built-in sample: the {len(universe)} largest hedge fund managers (30 Jun 2025)."
        if uploaded is not None:
            try:
                universe = lib.load_manager_universe(uploaded)
                universe_label = f"Your file '{uploaded.name}': {len(universe)} managers."
            except ValueError as exc:
                st.error(f"{exc} The built-in sample is used instead.")
        st.caption(universe_label)

        f1, f2, f3 = st.columns([2, 2, 3])
        with f1:
            chosen_strategies = st.multiselect(
                "Strategy", options=lib.manager_strategy_options(universe), default=[],
                placeholder="All strategies", key="mgr_strategy",
                help="A manager is kept if it carries at least one of the selected strategies.",
            )
        with f2:
            country_query = st.text_input(
                "Manager country (free text)", value="", key="mgr_country",
                placeholder="e.g. UK, Switzerland, États-Unis",
                help="Country of the manager's headquarters. English or French names and codes (UK, "
                     "Suisse, USA...) work; separate several countries with commas.",
            )
        with f3:
            _max_aum = universe["AUM (USD m)"].max()
            _slider_max = int(-(-_max_aum // 5000) * 5000) if pd.notna(_max_aum) and _max_aum > 0 else 5000
            min_aum = st.slider(
                "Minimum hedge fund size (USD million)", 0, _slider_max, 0,
                step=500 if _slider_max >= 20000 else 50, key="mgr_min_aum",
            )

        results = lib.search_managers(universe, chosen_strategies, country_query, min_aum)
        st.session_state["mgr_results"] = results

        interpreted = lib.interpret_country_query(country_query)
        if interpreted:
            st.caption("Country filter read as: " + ", ".join(
                canon if canon else f"'{raw}' (partial name match)" for raw, canon in interpreted))

        st.markdown(f"**{len(results)} of {len(universe)} managers match**")
        if results.empty:
            st.info(
                "No manager matches these criteria. Relax a filter - and remember that the built-in sample "
                "only contains the 20 largest managers (all above USD 30bn), based in the US and the UK. "
                "Upload a broader universe to screen smaller or other-country managers."
            )
        else:
            shown = pd.DataFrame({
                "Manager": results["Manager"],
                "Primary strategy": results["Primary Strategy"],
                "All strategies": results["Strategies"].map("; ".join),
                "HQ city": results["HQ City"],
                "HQ country": results["HQ Country"],
                "AUM (USD m)": results["AUM (USD m)"],
                "AUM as of": results["AUM as of"],
                "Notes": results["Notes"],
            })
            st.dataframe(shown.style.format({"AUM (USD m)": "{:,.0f}"}, na_rep="n/a"),
                         use_container_width=True, hide_index=True)
            sources = sorted(set(results["Source"]) - {""})
            if sources:
                st.caption("Source: " + " | ".join(sources))

            fig = px.bar(results.head(15).iloc[::-1], x="AUM (USD m)", y="Manager", orientation="h",
                         color="Primary Strategy", title="Largest matches by hedge fund assets")
            fig.update_layout(legend_title="Primary strategy", yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)

            st.download_button(
                "Download these results (CSV)", lib.manager_universe_to_csv(results),
                file_name="hedge_fund_manager_search.csv", mime="text/csv", key="mgr_download",
            )

        st.download_button(
            "Download the current universe (CSV) - use it as a template for your own",
            lib.manager_universe_to_csv(universe),
            file_name="hedge_fund_manager_universe.csv", mime="text/csv", key="mgr_template",
        )

        with st.expander("About this data - please read"):
            st.markdown(
                "- **Source of the built-in sample:** the 20 largest hedge fund managers by net hedge fund "
                "assets, With Intelligence 'Billion Dollar Club' at 30 June 2025, as published on "
                "altss.com/rankings/largest-hedge-funds. Only these 20 managers are included: all are above "
                "USD 30bn and based in the US or the UK, so the size filter starts high and there are no "
                "Swiss, European or mid-size managers.\n"
                "- **Size** is the manager's hedge fund assets, not the size of one particular fund. Four "
                "rows (BlackRock, Goldman Sachs AM, Wellington, PIMCO) are the hedge fund sleeve of a much "
                "larger long-only firm. Providers measure assets differently (net vs regulatory), so "
                "figures differ between sources.\n"
                "- **Strategies** are an indicative classification assigned from the style description in "
                "the source (HFR-style taxonomy: Equity Hedge, Event Driven, Global Macro, Relative Value, "
                "Multi-Strategy, Managed Futures / CTA, Quantitative / Systematic, Credit). They are not an "
                "official provider tag.\n"
                "- **No performance data and no recommendation:** this is a screening tool, not a ranking of "
                "quality. A file you upload is processed in memory for your session only and is not saved "
                "by this app."
            )

    with sub_proxies:
        st.subheader("Hedge fund strategies (liquid proxies)")
        st.caption(
            "Yahoo Finance does not list private hedge funds. The vehicles below are listed companies and "
            "liquid-alternative funds that follow the same strategies, used as PROXIES: they carry their own "
            "fees and daily liquidity, so they approximate - not replicate - the private funds. Everything is "
            "computed on MONTHLY returns, in USD (the native currency of the proxies, which isolates strategy "
            "behaviour from CHF FX noise), against MSCI World."
        )

        strategy_labels = dict(lib.HEDGE_FUND_PROXIES)
        hf_tickers_raw = st.multiselect(
            "Vehicles", options=list(strategy_labels), default=list(strategy_labels),
            accept_new_options=True, key="hf_universe",
            help="One liquid proxy per strategy by default. Type any other Yahoo Finance ticker to add it.",
        )
        hf_tickers = list(dict.fromkeys(t.strip().upper() for t in hf_tickers_raw if t.strip()))
        hf_years = st.slider(
            "History (years)", 3, 15, 10, key="hf_years",
            help="The analysis uses the period common to all vehicles, so it is capped by the youngest one.",
        )
        if st.button("Run hedge fund analysis", type="primary", key="hf_run"):
            st.session_state["hf_ran"] = True

        if st.session_state.get("hf_ran"):
            if not hf_tickers:
                st.warning("Select at least one vehicle.")
            else:
                _today = datetime.today()
                _today_str = _today.strftime("%Y-%m-%d")
                hf_prices, hf_meta, hf_dropped = cached_hf_data(tuple(hf_tickers), hf_years, _today_str)
                if hf_dropped:
                    st.warning("Excluded: " + "; ".join(f"{t} ({why})" for t, why in hf_dropped.items()))

                bench_t = lib.HEDGE_FUND_BENCHMARK
                if bench_t not in hf_prices.columns:
                    st.error("Could not download the MSCI World benchmark (URTH) - cannot compute the statistics.")
                else:
                    monthly_all = lib.monthly_returns_from_prices(hf_prices, asof=_today)
                    first_valid = monthly_all.apply(lambda s: s.first_valid_index())
                    monthly = monthly_all.dropna(how="any")
                    usable = [t for t in hf_tickers if t in monthly.columns]

                    if not usable or len(monthly) < 12:
                        st.warning(
                            "Not enough common monthly history (at least 12 months needed). Remove the "
                            "youngest vehicle or shorten the history."
                        )
                    else:
                        youngest = first_valid[usable].idxmax()
                        st.caption(
                            f"Common period: {monthly.index[0]:%b %Y} → {monthly.index[-1]:%b %Y} "
                            f"({len(monthly)} months), limited by {youngest} (the youngest vehicle)."
                        )

                        bench_label = "MSCI World (URTH)"
                        bench = monthly[bench_t]
                        labels = {t: f"{t} - {strategy_labels.get(t, 'Custom')}" for t in usable}
                        funds = monthly[usable].rename(columns=labels)
                        perf = funds.copy()
                        perf[bench_label] = bench

                        rf = cached_hf_risk_free(hf_years, _today_str)
                        if rf is None:
                            rf = 0.0
                            st.caption("FRED could not be reached: the risk-free rate is set to 0% for "
                                       "Sharpe, Sortino and alpha.")
                        table = lib.hedge_fund_risk_table(funds, bench, rf)
                        st.session_state["hf_risk_table"] = table

                        with st.expander("Vehicles and currency conversion"):
                            hf_info = cached_asset_info(tuple(usable))
                            veh = pd.DataFrame({
                                "Name": [hf_info.loc[t, "Name"] if t in hf_info.index else t for t in usable],
                                "Strategy": [strategy_labels.get(t, "Custom") for t in usable],
                                "Quote currency": [hf_meta[t][0] for t in usable],
                                "Price factor": [hf_meta[t][1] for t in usable],
                            }, index=usable)
                            st.dataframe(veh, use_container_width=True)
                            st.caption("Price factor 0.01 = quoted in a minor unit (pence): converted to the "
                                       "major unit before the USD conversion.")

                        st.markdown("### Cumulative performance")
                        fig = px.line(lib.rebase_to_zero(perf))
                        fig.update_layout(yaxis_tickformat=",.0%", yaxis_title="Cumulative performance",
                                          legend_title="")
                        st.plotly_chart(fig, use_container_width=True)

                        st.markdown("### Risk and return statistics")
                        fmt = {
                            "Months": "{:.0f}", "Ann. Return (CAGR)": "{:.2%}", "Ann. Volatility": "{:.2%}",
                            "Sharpe Ratio": "{:.2f}", "Sortino Ratio": "{:.2f}", "Max Drawdown": "{:.2%}",
                            "Longest Drawdown (months)": "{:.0f}", "Calmar Ratio": "{:.2f}",
                            "Skewness": "{:.2f}", "Excess Kurtosis": "{:.2f}",
                            "Modified VaR 95% (1m)": "{:.2%}", "Beta vs Benchmark": "{:.2f}",
                            "Alpha (ann.)": "{:.2%}", "Correlation vs Benchmark": "{:.2f}",
                            "Upside Capture": "{:.0%}", "Downside Capture": "{:.0%}",
                            "Autocorrelation (lag 1)": "{:.2f}", "Unsmoothed Volatility": "{:.2%}",
                        }
                        shown = table.T.astype(object)
                        for metric, f in fmt.items():
                            if metric in shown.index:
                                shown.loc[metric] = [f.format(v) if pd.notna(v) else "-" for v in table[metric]]
                        st.dataframe(shown, use_container_width=True)
                        st.caption(
                            "Benchmark = MSCI World. Sharpe/Sortino use the average US 3-month T-bill yield. "
                            "Modified VaR is the Cornish-Fisher VaR: it adjusts the 95% loss for skewness and "
                            "fat tails, which a normal VaR ignores. Capture ratios compare the fund's average "
                            "return with MSCI World's in the months MSCI World was up / down."
                        )

                        st.markdown("### Drawdowns")
                        dd = pd.DataFrame({c: lib.drawdown_series(perf[c]) for c in perf.columns})
                        fig = px.line(dd)
                        fig.update_layout(yaxis_tickformat=",.0%", yaxis_title="Drawdown", legend_title="")
                        st.plotly_chart(fig, use_container_width=True)

                        st.markdown("### Return smoothing check")
                        smooth = table[["Autocorrelation (lag 1)", "Ann. Volatility", "Unsmoothed Volatility"]].copy()
                        smooth["Volatility understated by"] = smooth["Unsmoothed Volatility"] / smooth["Ann. Volatility"] - 1
                        st.dataframe(
                            smooth.style.format({
                                "Autocorrelation (lag 1)": "{:.2f}", "Ann. Volatility": "{:.2%}",
                                "Unsmoothed Volatility": "{:.2%}", "Volatility understated by": "{:+.0%}",
                            }),
                            use_container_width=True,
                        )
                        flagged = [c for c in table.index if table.loc[c, "Autocorrelation (lag 1)"] > 0.2]
                        if flagged:
                            st.warning(
                                "Possible return smoothing (lag-1 autocorrelation above 0.2) for: "
                                + ", ".join(flagged) + ". Reported volatility probably understates the true "
                                "risk, and Sharpe ratios and mean-variance weights built on it will look too good."
                            )
                        else:
                            st.info(
                                "No strong smoothing in these listed, daily-liquid proxies - expected. Private "
                                "hedge fund NAVs are usually far more smoothed: run this same test on their "
                                "reported monthly returns before trusting their volatility or Sharpe ratio."
                            )

                        st.markdown("### Diversification")
                        c1, c2 = st.columns(2)
                        with c1:
                            corr_hf = lib.compute_correlation_matrix(perf)
                            fig = px.imshow(corr_hf, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                            text_auto=".2f", aspect="auto", title="Correlation of monthly returns")
                            st.plotly_chart(fig, use_container_width=True)
                        with c2:
                            if len(monthly) >= 24:
                                roll = pd.DataFrame({c: lib.rolling_correlation(funds[c], bench, 12)
                                                     for c in funds.columns}).dropna(how="all")
                                fig = px.line(roll, title="12-month rolling correlation with MSCI World")
                                fig.update_layout(yaxis_title="Correlation", legend_title="")
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.info("At least 24 months are needed for a 12-month rolling correlation.")

                        st.download_button(
                            "Download monthly returns (CSV)", perf.to_csv().encode("utf-8"),
                            file_name="hedge_fund_proxies_monthly_returns.csv", mime="text/csv",
                        )
                        st.caption(
                            "Limits: these are proxies with their own fees and daily liquidity. PSH.L is a listed "
                            "company that can trade at a discount or premium to its NAV, so its price returns are "
                            "more equity-like than the underlying fund. Only past returns, over the common period "
                            "shown above."
                        )

with tab_data:
    st.subheader("Daily returns (CHF)")
    st.dataframe(returns, use_container_width=True)
    st.download_button(
        "Download returns as CSV", returns.to_csv().encode("utf-8"),
        file_name="returns.csv", mime="text/csv",
    )

    st.subheader("Prices (CHF)")
    st.dataframe(prices, use_container_width=True)
    st.download_button(
        "Download prices as CSV", prices.to_csv().encode("utf-8"),
        file_name="prices_chf.csv", mime="text/csv",
    )

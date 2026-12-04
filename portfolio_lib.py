"""
portfolio_lib.py

Core computation layer for the portfolio dashboard, extracted from the
original analysis notebook (New_portfolio_2026_EN.ipynb). Every function
here is pure (data in -> data out): no plotting, no printing, no Streamlit
calls. This is what makes it reusable both by the Streamlit app and by the
original PDF report generator.

All prices/returns are expressed in CHF unless noted otherwise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf
import pandas_datareader as web
from scipy.optimize import minimize

DEFAULT_TICKERS = [
    'CRM', 'HOLN.SW', 'LLY', 'NESN.SW', 'CTPNV.AS', '5JS.SI',
    'AMRZ', 'ASCN.SW', 'TPXE.PA', 'ECL', 'HYG', '0P00000BKL','LU2573967036-USD.LU',
    'DGE.L',
]

DEFAULT_CURRENCY_MAP = {
    'CRM': 'USD', 'HOLN.SW': 'CHF', 'LLY': 'USD', 'NESN.SW': 'CHF',
    'CTPNV.AS': 'EUR', '5JS.SI': 'SGD', 'AMRZ': 'USD', 'ASCN.SW': 'CHF',
    'TPXE.PA': 'EUR', 'ECL': 'USD', 'HYG': 'USD', '0P00000BKL': 'USD','LU2573967036-USD.LU' : 'USD',
    'DGE.L': 'GBP',
}

# Default tickers that Yahoo quotes in a minor currency unit: factor applied
# to the raw price to get back to the major unit (DGE.L is quoted in pence).
DEFAULT_PRICE_SCALE = {'DGE.L': 0.01}

BENCHMARK_BY_CURRENCY = {
    'USD': 'SPY', 'CHF': 'CSSMI.SW', 'EUR': 'EXS1.DE', 'SGD': 'ES3.SI',
    'GBP': 'ISF.L',  # iShares Core FTSE 100 UCITS ETF (GBP, quoted in pence)
}
# TPXE.PA is an EUR-listed ETF tracking the Japanese TOPIX - mapped to itself
# rather than bucketed with other EUR names (see notebook Part 3 for the
# full rationale).
BENCHMARK_OVERRIDES = {
    'TPXE.PA': ('TPXE.PA', 'EUR'),
}

TYPE_LABELS = {
    'EQUITY': 'Equity', 'ETF': 'ETF', 'MUTUALFUND': 'Fund',
    'INDEX': 'Index', 'CURRENCY': 'Currency', 'CRYPTOCURRENCY': 'Crypto',
}
SECTOR_OVERRIDES = {
    'TPXE.PA': 'TOPIX index',
    '0P00000BKL': 'Short Term Money Market',
    'LU2573967036-USD.LU' : 'Emerging Markets'
}


# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------

def _to_series(x):
    """yf.download(...)['Close'] can return a Series or a 1-column
    DataFrame depending on context - normalize to a Series."""
    if isinstance(x, pd.DataFrame):
        return x.iloc[:, 0]
    return x


# Yahoo quotes some listings in a minor currency unit (e.g. London stocks in
# pence, "GBp"). Naively upper-casing "GBp" -> "GBP" would treat pence as
# pounds and make the price 100x too high, so these are mapped to the ISO
# currency plus the factor needed to get back to the major unit.
CURRENCY_ALIASES = {
    'GBp': ('GBP', 0.01), 'GBX': ('GBP', 0.01),
    'ZAc': ('ZAR', 0.01), 'ILA': ('ILS', 0.01),
}


def split_currency_code(raw):
    """Map a Yahoo currency code to (ISO currency, price scale factor)."""
    if not raw:
        return None, 1.0
    if raw in CURRENCY_ALIASES:
        return CURRENCY_ALIASES[raw]
    return str(raw).upper(), 1.0


def detect_currency_and_scale(ticker):
    """Best-effort (ISO currency, price scale) for a ticker not in
    DEFAULT_CURRENCY_MAP (i.e. one the user typed in manually), via yfinance
    metadata. Falls back to ('USD', 1.0) if detection fails - the price will
    still load, just sanity-check the FX conversion for that ticker."""
    try:
        info = yf.Ticker(ticker).info
        iso, scale = split_currency_code(info.get('currency'))
        if iso:
            return iso, scale
    except Exception:
        pass
    return 'USD', 1.0


def detect_currency(ticker):
    """ISO currency only (kept for backward compatibility)."""
    return detect_currency_and_scale(ticker)[0]


def load_fx_data(currencies, start_date, end_date):
    """Download FX rates vs CHF for every currency in `currencies` (CHF
    itself is skipped, no conversion needed)."""
    needed = sorted(set(currencies) - {'CHF'})
    if not needed:
        return pd.DataFrame()
    pairs = [c + 'CHF=X' for c in needed]
    data = yf.download(pairs, start=start_date, end=end_date, auto_adjust=True)['Close']
    if isinstance(data, pd.Series):
        data = data.to_frame(name=pairs[0])
    return data


def load_prices_chf(tickers, currency_map, start_date, end_date, fx_data=None, price_scale=None):
    """Download adjusted (dividend-inclusive) prices for `tickers` and
    convert them to CHF using `currency_map`. `price_scale` optionally maps
    ticker -> factor applied BEFORE the FX conversion (e.g. 0.01 for a
    London stock quoted in pence). Returns are unaffected by a constant
    factor; it matters for price levels shown in the app."""
    prices = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)['Close']
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])
    if price_scale:
        prices = prices.copy()
        for t, factor in price_scale.items():
            if t in prices.columns and factor != 1.0:
                prices[t] = prices[t] * factor

    if fx_data is None:
        fx_data = load_fx_data(currency_map.values(), start_date, end_date)

    prices_chf = prices.copy()
    for t in tickers:
        ccy = currency_map.get(t, 'CHF')
        if ccy == 'CHF':
            continue
        fx_pair = ccy + 'CHF=X'
        if fx_pair in fx_data.columns:
            prices_chf[t] = prices[t] * fx_data[fx_pair].reindex(prices.index).ffill()

    return prices_chf.ffill()


def load_risk_free_rate(start_date, end_date, price_index):
    """US 3-month T-bill rate (FRED DTB3), aligned to `price_index` and
    annualized on a 252-trading-day basis."""
    raw = web.DataReader('DTB3', 'fred', start=start_date, end=end_date)
    daily = raw / (100 * 252)
    daily.columns = ['RF']
    daily = daily.reindex(price_index, method='ffill').bfill()
    annual_rate = float((1 + daily['RF'].mean()) ** 252 - 1)
    return daily, annual_rate


def get_asset_info(tickers):
    """Real security name, asset type and sector for each ticker."""
    rows = []
    for t in tickers:
        try:
            info = yf.Ticker(t).info
        except Exception:
            info = {}

        name = info.get('longName') or info.get('shortName') or t

        if t in SECTOR_OVERRIDES:
            quote_type = 'ETF' if t == 'TPXE.PA' else 'MUTUALFUND'
            asset_type = TYPE_LABELS.get(quote_type, quote_type)
            sector = SECTOR_OVERRIDES[t]
        else:
            quote_type = info.get('quoteType', '-')
            asset_type = TYPE_LABELS.get(quote_type, quote_type if quote_type else '-')
            if quote_type == 'EQUITY':
                sector = info.get('sector', '-') or '-'
            else:
                sector = info.get('category') or info.get('fundFamily') or '-'

        rows.append({'Ticker': t, 'Name': name, 'Type': asset_type, 'Sector': sector})

    return pd.DataFrame(rows).set_index('Ticker')


# ---------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------

def compute_returns(prices_chf):
    return prices_chf.pct_change()


def compute_summary_stats(returns):
    """Annualized return/vol + daily VaR/ES 95%, one row per column."""
    ann_return = returns.mean() * 252
    ann_vol = returns.std() * np.sqrt(252)
    var95 = returns.quantile(0.05)
    es95 = returns[returns < var95].mean()
    out = pd.concat([ann_return, ann_vol, var95, es95], axis=1)
    out.columns = ['Annualized Return', 'Annualized Volatility', 'Daily VaR 95%', 'Daily Expected Shortfall 95%']
    return out


def compute_correlation_matrix(returns, labels=None):
    """Pearson correlation matrix of daily returns. Assets with no return
    data at all (e.g. a mistyped ticker) are dropped rather than producing a
    row/column of NaN. `labels` optionally maps ticker -> display name, used
    to relabel both axes (e.g. real security names instead of tickers)."""
    clean = returns.dropna(axis=1, how="all")
    corr = clean.corr()
    if labels:
        names = [labels.get(t, t) for t in corr.columns]
        corr.index = names
        corr.columns = names
    return corr


# ---------------------------------------------------------------------
# Portfolio construction (in-sample)
# ---------------------------------------------------------------------

def portfolio_performance(weights, mean_returns, cov_matrix):
    ret = np.dot(weights, mean_returns)
    risk = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return ret, risk


def optimize_max_sharpe(returns, risk_free_daily):
    """Excess-return Sharpe maximization (daily), same method as the notebook."""
    excess_returns = returns.iloc[1:].sub(risk_free_daily['RF'].iloc[1:], axis=0)
    mean_excess = excess_returns.mean()
    cov = excess_returns.cov()
    n = len(mean_excess)

    def neg_sharpe(w):
        r, s = portfolio_performance(w, mean_excess.values, cov.values)
        return -r / s

    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0, 1) for _ in range(n))
    x0 = np.array([1. / n] * n)
    result = minimize(neg_sharpe, x0, method='SLSQP', bounds=bounds, constraints=constraints)
    return pd.Series(result.x, index=returns.columns)


def optimize_min_variance(returns):
    n = returns.shape[1]
    cov = returns.cov()

    def vol(w):
        return np.sqrt(np.dot(w.T, np.dot(cov, w)) * 252)

    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0, 1) for _ in range(n))
    x0 = np.array([1. / n] * n)
    result = minimize(vol, x0, method='SLSQP', bounds=bounds, constraints=constraints)
    return pd.Series(result.x, index=returns.columns)


def equal_weights(returns):
    n = returns.shape[1]
    return pd.Series([1. / n] * n, index=returns.columns)


def build_benchmark_composite(weights_series, currency_map, start_date, end_date):
    """Composite benchmark: liquid ETFs weighted by the Mean-Variance
    portfolio's actual per-security exposure (see notebook Part 3)."""
    bench_weights, bench_currency = {}, {}
    for ticker, w in weights_series.items():
        if ticker in BENCHMARK_OVERRIDES:
            bt, ccy = BENCHMARK_OVERRIDES[ticker]
        else:
            ccy = currency_map.get(ticker)
            bt = BENCHMARK_BY_CURRENCY.get(ccy)
        if bt is None:
            continue
        bench_weights[bt] = bench_weights.get(bt, 0.0) + w
        bench_currency[bt] = ccy

    bench_weights = pd.Series(bench_weights).sort_values(ascending=False)
    bench_tickers = list(bench_weights.index)

    bench_prices = yf.download(bench_tickers, start=start_date, end=end_date, auto_adjust=True)['Close']
    if isinstance(bench_prices, pd.Series):
        bench_prices = bench_prices.to_frame(name=bench_tickers[0])

    fx_data = load_fx_data(bench_currency.values(), start_date, end_date)
    bench_prices_chf = bench_prices.copy()
    for t in bench_tickers:
        ccy = bench_currency[t]
        if ccy == 'CHF':
            continue
        fx_pair = ccy + 'CHF=X'
        if fx_pair in fx_data.columns:
            bench_prices_chf[t] = bench_prices[t] * fx_data[fx_pair].reindex(bench_prices.index)

    bench_returns = bench_prices_chf.pct_change()
    composite = pd.Series(0.0, index=bench_returns.index)
    total_w = bench_weights.sum()
    for t, w in bench_weights.items():
        if t in bench_returns.columns:
            composite = composite.add(bench_returns[t].fillna(0) * w, fill_value=0)
    if total_w > 0:
        composite = composite / total_w
    composite.name = 'Benchmark (composite)'
    return composite, bench_weights


def load_msci_world(start_date, end_date, fx_data):
    prices = _to_series(yf.download('URTH', start=start_date, end=end_date, auto_adjust=True)['Close'])
    prices_chf = prices * fx_data['USDCHF=X'].reindex(prices.index)
    return prices_chf.pct_change()


# ---------------------------------------------------------------------
# Out-of-sample rolling window portfolios (invest at rebalance, then drift)
# ---------------------------------------------------------------------

def _drift_walk(returns, risk_free_daily, window_size, rebalance_freq, mode):
    """Shared engine for the three rolling-window strategies.
    mode='mean_variance' re-optimizes (max Sharpe) at each rebalance date;
    mode='min_variance' re-optimizes (min variance) at each rebalance date;
    mode='equal_weight' simply resets to 1/N at each rebalance date.
    Between rebalances, weights drift with each asset's daily return
    (buy-and-hold, self-financed) - no daily rebalancing.
    risk_free_daily is only used (and required) when mode='mean_variance'.
    """
    n_obs = len(returns)
    tickers = returns.columns
    rolling_weights = pd.DataFrame(index=returns.index, columns=tickers, dtype=float)
    oos_returns = pd.Series(index=returns.index, dtype=float)

    if n_obs <= window_size:
        return rolling_weights, pd.Series(dtype=float), []

    n_assets = len(tickers)
    current_weights = np.array([1. / n_assets] * n_assets)
    rebalance_dates = list(range(window_size, n_obs, rebalance_freq))

    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0, 1) for _ in range(n_assets))

    for k, i in enumerate(rebalance_dates):
        if mode == 'mean_variance':
            window_data = returns.iloc[i - window_size:i]
            window_rf = risk_free_daily.iloc[i - window_size:i]
            excess = window_data.sub(window_rf['RF'], axis=0)
            mean_excess = excess.mean()
            cov = excess.cov()

            def neg_sharpe(w, mean_excess=mean_excess, cov=cov):
                r, s = portfolio_performance(w, mean_excess.values, cov.values)
                return -r / s

            result = minimize(neg_sharpe, current_weights, method='SLSQP',
                               bounds=bounds, constraints=constraints)
            if result.success:
                current_weights = result.x
            drifted = current_weights.copy()
        elif mode == 'min_variance':
            # No expected-return estimation needed here (unlike mean_variance
            # above) - only the covariance matrix, which is generally more
            # stable to estimate out-of-sample than expected returns.
            window_data = returns.iloc[i - window_size:i]
            cov = window_data.cov()

            def port_vol(w, cov=cov):
                return np.sqrt(np.dot(w.T, np.dot(cov, w)))

            result = minimize(port_vol, current_weights, method='SLSQP',
                               bounds=bounds, constraints=constraints)
            if result.success:
                current_weights = result.x
            drifted = current_weights.copy()
        else:  # equal_weight
            drifted = np.array([1. / n_assets] * n_assets)

        next_i = rebalance_dates[k + 1] if k + 1 < len(rebalance_dates) else n_obs
        for day in range(i, next_i):
            day_returns = returns.iloc[day].values
            oos_returns.iloc[day] = np.dot(drifted, day_returns)
            rolling_weights.iloc[day] = drifted
            grown = drifted * (1 + day_returns)
            total_grown = grown.sum()
            if total_grown > 0:
                drifted = grown / total_grown

    return rolling_weights, oos_returns.dropna(), rebalance_dates


def rolling_mean_variance(returns, risk_free_daily, window_size=252, rebalance_freq=21):
    return _drift_walk(returns, risk_free_daily, window_size, rebalance_freq, mode='mean_variance')


def rolling_equal_weight(returns, risk_free_daily, window_size=252, rebalance_freq=21):
    return _drift_walk(returns, risk_free_daily, window_size, rebalance_freq, mode='equal_weight')


def rolling_min_variance(returns, window_size=252, rebalance_freq=21):
    """Minimum-variance rolling window: at each rebalance date, re-optimize
    to minimize portfolio variance over the trailing window (no expected-
    return estimation needed), then let weights drift until the next
    rebalance - same drift mechanism as the other two rolling strategies."""
    return _drift_walk(returns, None, window_size, rebalance_freq, mode='min_variance')


def rebase_to_zero(returns_df):
    """Prepend a synthetic day-zero baseline (=1.0, i.e. 0%) one calendar day
    before the first observation, so every column starts at the same point
    when plotted as a cumulative-performance chart."""
    cumulative = (1 + returns_df).cumprod()
    if cumulative.empty:
        return cumulative
    baseline_date = cumulative.index[0] - pd.Timedelta(days=1)
    baseline_row = pd.DataFrame([[1.0] * cumulative.shape[1]], columns=cumulative.columns, index=[baseline_date])
    return pd.concat([baseline_row, cumulative]).ffill()


# ---------------------------------------------------------------------
# Parameter optimization: window_size x rebalance_freq x time_frame grid
# ---------------------------------------------------------------------

def run_rolling_strategy(returns, risk_free_daily, strategy, window_size, rebalance_freq):
    """Dispatch to the matching rolling-window strategy and return only the
    realized out-of-sample daily return series."""
    if strategy == "Mean-Variance":
        _, oos, _ = rolling_mean_variance(returns, risk_free_daily, window_size, rebalance_freq)
    elif strategy == "Min-Variance":
        _, oos, _ = rolling_min_variance(returns, window_size, rebalance_freq)
    elif strategy == "Equally-Weighted":
        _, oos, _ = rolling_equal_weight(returns, risk_free_daily, window_size, rebalance_freq)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return oos


def evaluate_oos(oos_returns, risk_free_rate, benchmark_returns=None):
    """Annualized return/vol/Sharpe of a realized out-of-sample return series.
    If `benchmark_returns` is given, also computes the benchmark's annualized
    return over the EXACT SAME dates as `oos_returns` (not the full time
    frame slice, since the strategy has no realized return before its first
    rebalance), and the resulting excess return / outperformance flag."""
    if oos_returns is None or oos_returns.empty:
        metrics = {"Annualized Return": np.nan, "Annualized Volatility": np.nan,
                   "Sharpe Ratio": np.nan, "n_obs": 0}
        if benchmark_returns is not None:
            metrics.update({"Benchmark Annualized Return": np.nan,
                             "Excess Return vs Benchmark": np.nan, "Outperforms": False})
        return metrics

    ann_return = oos_returns.mean() * 252
    ann_vol = oos_returns.std() * np.sqrt(252)
    sharpe = (ann_return - risk_free_rate) / ann_vol if ann_vol > 0 else np.nan
    metrics = {"Annualized Return": ann_return, "Annualized Volatility": ann_vol,
               "Sharpe Ratio": sharpe, "n_obs": len(oos_returns)}

    if benchmark_returns is not None:
        common_idx = oos_returns.index.intersection(benchmark_returns.dropna().index)
        if len(common_idx) > 5:
            bench_ann_return = benchmark_returns.loc[common_idx].mean() * 252
            excess = ann_return - bench_ann_return
            metrics["Benchmark Annualized Return"] = bench_ann_return
            metrics["Excess Return vs Benchmark"] = excess
            metrics["Outperforms"] = bool(excess > 0)
        else:
            metrics["Benchmark Annualized Return"] = np.nan
            metrics["Excess Return vs Benchmark"] = np.nan
            metrics["Outperforms"] = False

    return metrics


def generate_period_slices(returns, risk_free_daily, time_frame_days_list):
    """For each requested time-frame LENGTH (in trading days), chop the full
    `returns` history into several consecutive, NON-OVERLAPPING periods of
    that length, covering the whole sample from its start forward - instead
    of just the single most recent period. This is what lets "3 months", for
    example, be tested across every distinct 3-month period available rather
    than only the latest one, for a genuine robustness check.

    A time frame equal to (or longer than) the full sample naturally yields
    a single period covering everything.

    Returns a list of dicts, one per period, each with: time_frame_days,
    period_index (0-based, in chronological order), n_periods (how many
    periods this time-frame length produced in total), returns_slice,
    risk_free_slice, period_start, period_end.
    """
    n_total = len(returns)
    slices = []
    for tf_days in sorted(set(int(min(d, n_total)) for d in time_frame_days_list if d > 0)):
        n_periods = max(n_total // tf_days, 1)
        for k in range(n_periods):
            start, end = k * tf_days, k * tf_days + tf_days
            r_slice = returns.iloc[start:end]
            rf_slice = risk_free_daily.iloc[start:end]
            slices.append({
                "time_frame_days": tf_days,
                "period_index": k,
                "n_periods": n_periods,
                "returns_slice": r_slice,
                "risk_free_slice": rf_slice,
                "period_start": r_slice.index[0],
                "period_end": r_slice.index[-1],
            })
    return slices


def optimize_grid(returns, risk_free_daily, risk_free_rate, strategy,
                   window_sizes, rebalance_freqs, time_frame_days_list,
                   benchmark_returns=None, progress_callback=None):
    """Grid search over (window_size, rebalance_freq) for a given
    rolling-window strategy, tested across every non-overlapping period that
    fits within the already-loaded `returns` / `risk_free_daily` history for
    each requested time-frame length (see `generate_period_slices`) - this
    does not fetch any additional price history beyond what the caller
    already has.

    If `benchmark_returns` is provided (e.g. MSCI World daily returns), each
    row also gets the benchmark's annualized return over the same realized
    out-of-sample dates, the resulting excess return, and an "Outperforms"
    boolean flag.

    Returns a long-format DataFrame, one row per (window_size, rebalance_freq,
    period) combination, with columns: window_size, rebalance_freq,
    time_frame_days, period_index, n_periods, period_start, period_end,
    Annualized Return, Annualized Volatility, Sharpe Ratio, n_obs[,
    Benchmark Annualized Return, Excess Return vs Benchmark, Outperforms].
    """
    period_slices = generate_period_slices(returns, risk_free_daily, time_frame_days_list)

    rows = []
    total = max(len(window_sizes) * len(rebalance_freqs) * len(period_slices), 1)
    done = 0

    for period in period_slices:
        returns_slice = period["returns_slice"]
        rf_slice = period["risk_free_slice"]

        for ws in window_sizes:
            for rb in rebalance_freqs:
                if ws >= len(returns_slice):
                    metrics = {"Annualized Return": np.nan, "Annualized Volatility": np.nan,
                               "Sharpe Ratio": np.nan, "n_obs": 0}
                    if benchmark_returns is not None:
                        metrics.update({"Benchmark Annualized Return": np.nan,
                                         "Excess Return vs Benchmark": np.nan, "Outperforms": False})
                else:
                    oos = run_rolling_strategy(returns_slice, rf_slice, strategy, ws, rb)
                    metrics = evaluate_oos(oos, risk_free_rate, benchmark_returns=benchmark_returns)
                rows.append({
                    "window_size": ws, "rebalance_freq": rb,
                    "time_frame_days": period["time_frame_days"],
                    "period_index": period["period_index"],
                    "n_periods": period["n_periods"],
                    "period_start": period["period_start"],
                    "period_end": period["period_end"],
                    **metrics,
                })
                done += 1
                if progress_callback:
                    progress_callback(done / total)

    return pd.DataFrame(rows)


def compute_robustness(grid):
    """Aggregate a long-format optimize_grid() result across time frames, for
    each (window_size, rebalance_freq) combination, to assess how
    consistently it beats the benchmark across the different time frames
    tested - i.e. a robustness check rather than a single-period result.

    Requires `grid` to have been produced with a `benchmark_returns` argument
    (so it has 'Outperforms' / 'Excess Return vs Benchmark' columns).

    Returns one row per (window_size, rebalance_freq) with:
    - n_timeframes_tested / n_timeframes_outperform / pct_outperform
    - mean / worst / best excess return across the tested time frames
    - mean_sharpe
    - fully_robust: True if it outperforms the benchmark in EVERY time frame
      tested (equivalent to worst_excess_return > 0)
    """
    cols = ["window_size", "rebalance_freq", "n_timeframes_tested", "n_timeframes_outperform",
            "pct_outperform", "mean_excess_return", "worst_excess_return", "best_excess_return",
            "mean_sharpe", "fully_robust"]
    if "Outperforms" not in grid.columns:
        raise ValueError("grid must be produced with optimize_grid(..., benchmark_returns=...) "
                          "to compute robustness (missing 'Outperforms' column).")

    valid = grid.dropna(subset=["Excess Return vs Benchmark"])
    if valid.empty:
        return pd.DataFrame(columns=cols)

    grouped = valid.groupby(["window_size", "rebalance_freq"])
    out = grouped.agg(
        n_timeframes_tested=("Outperforms", "size"),
        n_timeframes_outperform=("Outperforms", "sum"),
        mean_excess_return=("Excess Return vs Benchmark", "mean"),
        worst_excess_return=("Excess Return vs Benchmark", "min"),
        best_excess_return=("Excess Return vs Benchmark", "max"),
        mean_sharpe=("Sharpe Ratio", "mean"),
    ).reset_index()
    out["pct_outperform"] = out["n_timeframes_outperform"] / out["n_timeframes_tested"]
    out["fully_robust"] = out["n_timeframes_outperform"] == out["n_timeframes_tested"]
    return out.sort_values(["pct_outperform", "mean_excess_return"], ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------
# Client risk profiling (suitability questionnaire)
# ---------------------------------------------------------------------

# Each question is worth 0-3 points. 10 questions -> max score 30.
# Themes, in order: Investment Horizon, Capital to Invest, Product Knowledge,
# Family Situation, Financial Situation.
QUESTIONNAIRE = [
    {
        "theme": "Investment Horizon",
        "question": "What is your investment horizon for this capital?",
        "options": [
            ("Less than 2 years", 0),
            ("2 to 5 years", 1),
            ("5 to 10 years", 2),
            ("More than 10 years", 3),
        ],
    },
    {
        "theme": "Investment Horizon",
        "question": "How likely is it that you would need to access this capital earlier than planned?",
        "options": [
            ("Very likely", 0),
            ("Possible but unlikely", 1),
            ("Unlikely", 2),
            ("Very unlikely", 3),
        ],
    },
    {
        "theme": "Capital to Invest",
        "question": "What share of your total net worth does this investment amount represent?",
        "options": [
            ("More than 75%", 0),
            ("50% to 75%", 1),
            ("25% to 50%", 2),
            ("Less than 25%", 3),
        ],
    },
    {
        "theme": "Capital to Invest",
        "question": "Do you expect to make significant additional contributions or withdrawals in the "
                    "next few years?",
        "options": [
            ("Large withdrawals expected", 0),
            ("Occasional withdrawals possible", 1),
            ("Neither expected", 2),
            ("Regular additional contributions expected", 3),
        ],
    },
    {
        "theme": "Product Knowledge",
        "question": "How would you describe your knowledge of financial products?",
        "options": [
            ("Beginner (never invested before)", 0),
            ("Basic (savings accounts, bonds)", 1),
            ("Intermediate (equities, mutual funds, ETFs)", 2),
            ("Advanced (derivatives, structured products, alternatives)", 3),
        ],
    },
    {
        "theme": "Product Knowledge",
        "question": "Have you previously invested in more complex products (derivatives, structured "
                    "products, private equity)?",
        "options": [
            ("Never", 0),
            ("Once or twice", 1),
            ("Occasionally", 2),
            ("Regularly", 3),
        ],
    },
    {
        "theme": "Family Situation",
        "question": "Do you have dependents whose financial needs you must provide for (children, "
                    "parents, etc.)?",
        "options": [
            ("Yes, several", 0),
            ("Yes, one", 1),
            ("No, but expected in the medium term", 2),
            ("No", 3),
        ],
    },
    {
        "theme": "Family Situation",
        "question": "Is a major change in your family situation expected in the coming years (marriage, "
                    "divorce, inheritance, etc.)?",
        "options": [
            ("Major change expected", 0),
            ("Possible change", 1),
            ("Stable situation", 3),
        ],
    },
    {
        "theme": "Financial Situation",
        "question": "How would you describe the stability of your income relative to your expenses?",
        "options": [
            ("Irregular income, close to or below expenses", 0),
            ("Stable income, slightly above expenses", 1),
            ("Stable and comfortable income", 2),
            ("High income, well above expenses", 3),
        ],
    },
    {
        "theme": "Financial Situation",
        "question": "If your portfolio lost 20% of its value in one year, what would you do?",
        "options": [
            ("Sell everything immediately to avoid further losses", 0),
            ("Sell part of the portfolio", 1),
            ("Do nothing and wait for a recovery", 2),
            ("Invest more to take advantage of lower prices", 3),
        ],
    },
]

QUESTIONNAIRE_MAX_SCORE = sum(max(pts for _, pts in q["options"]) for q in QUESTIONNAIRE)

RISK_CATEGORIES = ["Very Low Risk", "Low Risk", "Medium Risk", "High Risk", "Very High Risk"]

# (weight on Min-Variance portfolio, weight on Mean-Variance portfolio)
RISK_BLEND = {
    "Very Low Risk": (1.00, 0.00),
    "Low Risk": (0.80, 0.20),
    "Medium Risk": (0.50, 0.50),
    "High Risk": (0.20, 0.80),
    "Very High Risk": (0.00, 1.00),
}


def score_to_risk_category(score, max_score=QUESTIONNAIRE_MAX_SCORE):
    """Map a total questionnaire score to one of the 5 risk categories,
    splitting the [0, max_score] range into 5 equal buckets."""
    fraction = score / max_score if max_score else 0
    if fraction <= 0.2:
        return "Very Low Risk"
    elif fraction <= 0.4:
        return "Low Risk"
    elif fraction <= 0.6:
        return "Medium Risk"
    elif fraction <= 0.8:
        return "High Risk"
    else:
        return "Very High Risk"


def blend_weights(min_var_weights, mean_var_weights, risk_category):
    """Combine the two strategies' latest out-of-sample weights according to
    the target risk category's blend ratio. Both inputs must be indexed by
    the same tickers."""
    w_minvar, w_meanvar = RISK_BLEND[risk_category]
    combined = w_minvar * min_var_weights + w_meanvar * mean_var_weights.reindex(min_var_weights.index).fillna(0)
    return combined


# ---------------------------------------------------------------------
# Hedge fund analytics (monthly returns, non-normal risk, smoothing)
# ---------------------------------------------------------------------
from scipy.stats import norm as _norm, skew as _skew, kurtosis as _kurtosis  # noqa: E402

# Liquid, Yahoo-listed PROXIES for four hedge fund strategies. These are NOT
# the private hedge funds themselves: they carry their own fees and offer
# daily liquidity, so they only approximate the behaviour of the strategy.
HEDGE_FUND_PROXIES = {
    'FTLS': 'Equity Hedge',
    'PSH.L': 'Value / Activist',
    'AEDNX': 'Event Driven',
    'QAI': 'Multi-Strategy',
}
HEDGE_FUND_BENCHMARK = 'URTH'  # iShares MSCI World ETF (USD)


def load_prices_usd(tickers, start_date, end_date):
    """Adjusted daily prices converted to USD, the native currency of most
    hedge fund proxies (this isolates strategy behaviour from CHF FX noise).
    Minor-unit quotes (pence...) are rescaled first. Returns
    (prices_usd, meta, dropped) where meta maps ticker -> (currency, scale)
    and dropped maps ticker -> reason it could not be used."""
    tickers = list(tickers)
    raw = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)['Close']
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(name=tickers[0])
    raw = raw.reindex(columns=tickers)

    meta = {t: detect_currency_and_scale(t) for t in tickers}
    fx_ccys = sorted({ccy for ccy, _ in meta.values()} - {'USD'})
    fx = pd.DataFrame(index=raw.index)
    if fx_ccys:
        pairs = [c + 'USD=X' for c in fx_ccys]
        fx = yf.download(pairs, start=start_date, end=end_date, auto_adjust=True)['Close']
        if isinstance(fx, pd.Series):
            fx = fx.to_frame(name=pairs[0])

    prices, dropped = {}, {}
    for t in tickers:
        ccy, scale = meta[t]
        s = raw[t] * scale
        if s.dropna().empty:
            dropped[t] = "no price data found on Yahoo (check the symbol)"
            continue
        if ccy != 'USD':
            pair = ccy + 'USD=X'
            if pair not in fx.columns or fx[pair].dropna().empty:
                dropped[t] = f"FX rate {pair} unavailable on Yahoo"
                continue
            s = s * fx[pair].reindex(s.index).ffill()
        prices[t] = s
    return pd.DataFrame(prices), meta, dropped


def monthly_returns_from_prices(prices, asof=None):
    """Month-end to month-end simple returns. If `asof` falls inside a month
    that has not finished yet, that incomplete month is dropped."""
    p = prices.copy()
    p.index = pd.to_datetime(p.index)
    p = p.sort_index().dropna(how='all')
    monthly = p.groupby(p.index.to_period('M')).last()
    monthly.index = monthly.index.to_timestamp(how='end').normalize()
    rets = monthly / monthly.shift(1) - 1.0
    if asof is not None and len(rets):
        asof = pd.Timestamp(asof)
        if rets.index[-1].to_period('M') == asof.to_period('M') and asof.day < asof.days_in_month:
            rets = rets.iloc[:-1]
    return rets.iloc[1:]


def drawdown_series(returns):
    """Running drawdown from the previous peak of cumulative wealth (the
    starting capital counts as the first peak)."""
    r = returns.dropna()
    wealth = (1 + r).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    return wealth / peak - 1.0


def longest_drawdown_months(returns):
    """Longest run of consecutive periods spent below the previous peak."""
    longest = run = 0
    for v in drawdown_series(returns).values:
        run = run + 1 if v < 0 else 0
        longest = max(longest, run)
    return longest


def cornish_fisher_var(returns, alpha=0.05):
    """Modified (Cornish-Fisher) VaR: the quantile of a return distribution
    adjusted for its skewness and excess kurtosis. Returned as a (negative)
    return, like the other VaR figures in this app."""
    r = returns.dropna()
    if len(r) < 8:
        return np.nan
    z = _norm.ppf(alpha)
    s = _skew(r, bias=False)
    k = _kurtosis(r, fisher=True, bias=False)
    z_cf = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * (s**2) / 36
    return r.mean() + z_cf * r.std(ddof=1)


def capture_ratios(returns, benchmark):
    """(upside capture, downside capture): the fund's geometric average
    return divided by the benchmark's, over the months the benchmark was up /
    down. A good hedge fund captures little of the downside."""
    df = pd.concat([returns, benchmark], axis=1, join='inner').dropna()
    df.columns = ['r', 'b']

    def _capture(mask):
        n = int(mask.sum())
        if n == 0:
            return np.nan
        g_r = (1 + df.loc[mask, 'r']).prod() ** (1 / n) - 1
        g_b = (1 + df.loc[mask, 'b']).prod() ** (1 / n) - 1
        return g_r / g_b if g_b != 0 else np.nan

    return _capture(df['b'] > 0), _capture(df['b'] < 0)


def unsmooth_returns(returns, rho=None):
    """Geltner unsmoothing. Illiquid or stale-priced assets report smoothed
    returns (positive lag-1 autocorrelation), which understates volatility
    and inflates the Sharpe ratio. With r_obs[t] = (1-rho)*r_true[t] +
    rho*r_obs[t-1], the true return is (r_obs[t] - rho*r_obs[t-1]) / (1-rho).
    `rho` defaults to the lag-1 autocorrelation, clipped to [0, 0.95].
    Returns (unsmoothed_returns, rho_used)."""
    r = returns.dropna()
    if rho is None:
        rho = r.autocorr(lag=1)
    rho = 0.0 if pd.isna(rho) else float(np.clip(rho, 0.0, 0.95))
    if rho == 0.0:
        return r.copy(), 0.0
    return ((r - rho * r.shift(1)) / (1 - rho)).dropna(), rho


def rolling_correlation(returns, benchmark, window=12):
    """Rolling correlation of a return series with a benchmark."""
    return returns.rolling(window).corr(benchmark)


def hedge_fund_risk_table(monthly_returns, benchmark=None, rf_annual=0.0):
    """One row per fund with the risk statistics that matter for hedge funds
    - drawdowns, downside risk and tail shape, capture ratios, equity beta,
    and a check for return smoothing - on top of the usual return / vol /
    Sharpe. `monthly_returns` is a DataFrame of monthly simple returns and
    `benchmark` an optional monthly return Series (e.g. MSCI World)."""
    rf_m = (1 + rf_annual) ** (1 / 12) - 1
    rows = {}
    for col in monthly_returns.columns:
        r = monthly_returns[col].dropna()
        n = len(r)
        if n < 3:
            continue
        years = n / 12
        cagr = (1 + r).prod() ** (1 / years) - 1
        vol = r.std(ddof=1) * np.sqrt(12)
        sharpe = (r.mean() - rf_m) * 12 / vol if vol > 0 else np.nan
        downside = np.sqrt(np.mean(np.minimum(r - rf_m, 0.0) ** 2)) * np.sqrt(12)
        sortino = (r.mean() - rf_m) * 12 / downside if downside > 0 else np.nan
        mdd = drawdown_series(r).min()
        rho = r.autocorr(lag=1)
        unsmoothed, _ = unsmooth_returns(r)

        beta = alpha = corr = up_cap = down_cap = np.nan
        if benchmark is not None:
            joined = pd.concat([r, benchmark], axis=1, join='inner').dropna()
            if len(joined) >= 3:
                rr, bb = joined.iloc[:, 0], joined.iloc[:, 1]
                var_b = bb.var(ddof=1)
                beta = rr.cov(bb) / var_b if var_b > 0 else np.nan
                alpha = ((rr.mean() - rf_m) - beta * (bb.mean() - rf_m)) * 12
                corr = rr.corr(bb)
                up_cap, down_cap = capture_ratios(rr, bb)

        rows[col] = {
            'Months': n,
            'Ann. Return (CAGR)': cagr,
            'Ann. Volatility': vol,
            'Sharpe Ratio': sharpe,
            'Sortino Ratio': sortino,
            'Max Drawdown': mdd,
            'Longest Drawdown (months)': longest_drawdown_months(r),
            'Calmar Ratio': cagr / abs(mdd) if mdd < 0 else np.nan,
            'Skewness': _skew(r, bias=False),
            'Excess Kurtosis': _kurtosis(r, fisher=True, bias=False),
            'Modified VaR 95% (1m)': cornish_fisher_var(r),
            'Beta vs Benchmark': beta,
            'Alpha (ann.)': alpha,
            'Correlation vs Benchmark': corr,
            'Upside Capture': up_cap,
            'Downside Capture': down_cap,
            'Autocorrelation (lag 1)': rho,
            'Unsmoothed Volatility': unsmoothed.std(ddof=1) * np.sqrt(12),
        }
    return pd.DataFrame(rows).T


def average_risk_free_rate(start_date, end_date):
    """Average annual US 3-month T-bill yield (FRED DTB3) over the period, as
    a decimal. Returns None if FRED cannot be reached."""
    try:
        raw = web.DataReader('DTB3', 'fred', start=start_date, end=end_date)
        value = float(raw.iloc[:, 0].dropna().mean() / 100)
        return None if pd.isna(value) else value
    except Exception:
        return None


# ---------------------------------------------------------------------
# Hedge fund manager search (screener over a manager universe)
# ---------------------------------------------------------------------
import io as _io  # noqa: E402
import re as _re  # noqa: E402
import unicodedata as _unicodedata  # noqa: E402

# Strategy taxonomy used by the screener (HFR-style). A manager can carry
# several tags; the first one is its primary strategy.
MANAGER_STRATEGIES = [
    "Equity Hedge", "Event Driven", "Global Macro", "Relative Value",
    "Multi-Strategy", "Managed Futures / CTA", "Quantitative / Systematic", "Credit",
]
MANAGER_REQUIRED_COLUMNS = ["Manager", "Strategies", "HQ Country", "AUM (USD m)"]
MANAGER_OPTIONAL_COLUMNS = ["HQ City", "AUM as of", "Source", "Notes"]


def normalize_text(text):
    """Lower-case, accent-free, punctuation-free text ("États-Unis" -> "etats unis")."""
    s = _unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return _re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


_STRATEGY_ALIASES_RAW = {
    "Equity Hedge": ["equity long short", "long short equity", "equity l s", "fundamental long short",
                     "long short", "equity market neutral"],
    "Event Driven": ["merger arbitrage", "merger arb", "risk arbitrage", "distressed", "special situations",
                     "activist", "activism"],
    "Global Macro": ["macro", "discretionary macro"],
    "Relative Value": ["fixed income arbitrage", "convertible arbitrage", "volatility arbitrage"],
    "Multi-Strategy": ["multi strategy", "multistrategy", "multi manager"],
    "Managed Futures / CTA": ["managed futures", "cta", "trend following", "commodity trading advisor"],
    "Quantitative / Systematic": ["quantitative", "quant", "systematic", "statistical arbitrage", "stat arb"],
    "Credit": ["structured credit", "fixed income", "direct lending"],
}
_STRATEGY_LOOKUP = {
    normalize_text(alias): canon
    for canon, aliases in _STRATEGY_ALIASES_RAW.items() for alias in [canon] + aliases
}


def canonical_strategy(tag):
    """Map a free-text strategy label to the taxonomy; an unknown label is kept as is."""
    tag = str(tag).strip()
    if not tag or tag.lower() == "nan":
        return None
    return _STRATEGY_LOOKUP.get(normalize_text(tag), tag)


def parse_strategies(cell):
    """List of canonical strategies from a cell ('A | B', 'A; B' or a list); order kept."""
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    parts = list(cell) if isinstance(cell, (list, tuple)) else _re.split(r"[;|\n]", str(cell))
    out = []
    for p in parts:
        c = canonical_strategy(p)
        if c and c not in out:
            out.append(c)
    return out


_COUNTRY_ALIASES_RAW = {
    "United States": ["us", "usa", "u s", "u s a", "united states of america", "etats unis", "america", "amerique"],
    "United Kingdom": ["uk", "u k", "gb", "great britain", "britain", "grande bretagne", "royaume uni",
                       "angleterre", "england", "scotland", "ecosse"],
    "Switzerland": ["ch", "suisse", "schweiz", "svizzera", "swiss"],
    "France": ["fr"],
    "Germany": ["de", "allemagne", "deutschland"],
    "Luxembourg": ["lu", "lux"],
    "Jersey": [], "Guernsey": [], "Monaco": [], "Liechtenstein": [], "Israel": [],
    "Cayman Islands": ["cayman", "iles caimans", "caimans"],
    "Bermuda": ["bermudes"],
    "Ireland": ["irlande", "ie"],
    "Netherlands": ["pays bas", "holland", "hollande", "nl"],
    "Italy": ["italie"], "Spain": ["espagne"], "Sweden": ["suede"], "Norway": ["norvege"],
    "Denmark": ["danemark"], "Austria": ["autriche"], "Belgium": ["belgique"],
    "Singapore": ["singapour", "sg"], "Hong Kong": ["hk"], "Japan": ["japon", "jp"],
    "China": ["chine"], "India": ["inde"], "South Korea": ["korea", "coree du sud", "coree"],
    "Australia": ["australie"], "Canada": ["ca"], "Brazil": ["bresil"],
    "United Arab Emirates": ["uae", "emirats arabes unis", "dubai", "abu dhabi"],
}
_COUNTRY_LOOKUP = {
    normalize_text(alias): canon
    for canon, aliases in _COUNTRY_ALIASES_RAW.items() for alias in [canon] + aliases
}


def canonical_country(value):
    """Canonical English country name for a free-text value ('USA', 'Suisse' ...)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return _COUNTRY_LOOKUP.get(normalize_text(value), str(value).strip())


def interpret_country_query(query):
    """[(typed term, canonical country or None)] for each comma/semicolon separated term."""
    terms = [t.strip() for t in _re.split(r"[,;\n]+", query or "") if t.strip()]
    return [(t, _COUNTRY_LOOKUP.get(normalize_text(t))) for t in terms]


def _country_mask(country_series, query):
    terms = [t for t in _re.split(r"[,;\n]+", query or "") if normalize_text(t)]
    if not terms:
        return pd.Series(True, index=country_series.index)
    norm = country_series.map(normalize_text)
    mask = pd.Series(False, index=country_series.index)
    for t in terms:
        key = normalize_text(t)
        canon = _COUNTRY_LOOKUP.get(key)
        if canon:
            mask |= norm == normalize_text(canon)
        elif len(key) >= 3:
            mask |= norm.str.contains(key, regex=False)   # partial match, e.g. "united"
        else:
            mask |= norm == key
    return mask


_COLUMN_ALIASES_RAW = {
    "Manager": ["manager", "name", "firm", "manager name", "firm name", "fund manager", "asset manager",
                "company", "nom", "gestionnaire", "societe", "societe de gestion", "nom du gestionnaire"],
    "Strategies": ["strategies", "strategy", "primary strategy", "style", "hedge fund strategy",
                   "strategie", "style de gestion"],
    "HQ Country": ["hq country", "country", "headquarters country", "domicile", "manager country",
                   "pays", "pays du siege", "pays du gestionnaire"],
    "HQ City": ["hq city", "city", "headquarters", "headquarters city", "location", "ville", "siege"],
    "AUM (USD m)": ["aum usd m", "aum usd million", "aum", "aum m", "aum millions", "aum usd mn",
                    "assets under management", "fund size usd m", "size usd m", "encours",
                    "encours usd m", "encours en millions usd", "actifs sous gestion", "taille", "taille usd m"],
    "AUM as of": ["aum as of", "as of", "aum date", "date", "date des encours"],
    "Source": ["source", "sources"],
    "Notes": ["notes", "note", "comments", "description", "remarques", "commentaires"],
}
_COLUMN_LOOKUP = {
    normalize_text(alias): canon
    for canon, aliases in _COLUMN_ALIASES_RAW.items() for alias in [canon] + aliases
}


def _parse_number(x):
    """Float from '78000', '78,000', '78 000,5', "78'000" or $78000; NaN if not a number."""
    if x is None:
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return np.nan if pd.isna(x) else float(x)
    s = str(x).strip()
    for junk in ("\u00a0", " ", "'", "$", "USD"):
        s = s.replace(junk, "")
    if not s:
        return np.nan
    if "," in s and "." in s:
        s = s.replace(",", "")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        s = (head.replace(",", "") + "." + tail) if len(tail) <= 2 else s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def standardize_manager_universe(df):
    """Rename the columns to the standard schema (tolerant to common header
    variants), parse strategies / country / AUM, and validate. Raises
    ValueError with a readable message if a required column is missing."""
    rename = {}
    for col in df.columns:
        canon = _COLUMN_LOOKUP.get(normalize_text(col))
        if canon and canon not in rename.values():
            rename[col] = canon
    out = df.rename(columns=rename)
    missing = [c for c in MANAGER_REQUIRED_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(
            f"Missing column(s): {', '.join(missing)}. Required columns: "
            f"{', '.join(MANAGER_REQUIRED_COLUMNS)} (optional: {', '.join(MANAGER_OPTIONAL_COLUMNS)}). "
            f"Columns found: {', '.join(map(str, df.columns))}."
        )
    for opt in MANAGER_OPTIONAL_COLUMNS:
        if opt not in out.columns:
            out[opt] = ""
    out = out[MANAGER_REQUIRED_COLUMNS + MANAGER_OPTIONAL_COLUMNS].dropna(subset=["Manager"]).copy()
    out["Manager"] = out["Manager"].astype(str).str.strip()
    out = out[~out["Manager"].str.lower().isin(["", "nan"])]
    out["Strategies"] = out["Strategies"].map(parse_strategies)
    out.insert(2, "Primary Strategy", out["Strategies"].map(lambda s: s[0] if s else ""))
    out["HQ Country"] = out["HQ Country"].map(canonical_country)
    out["AUM (USD m)"] = out["AUM (USD m)"].map(_parse_number)
    for c in MANAGER_OPTIONAL_COLUMNS:
        out[c] = out[c].fillna("").astype(str).str.strip()
    return out.reset_index(drop=True)


def load_manager_universe(source):
    """Read a manager universe from a CSV path or file-like object (comma- or
    semicolon-separated, UTF-8 or Latin-1) and standardize it."""
    raw = source.read() if hasattr(source, "read") else open(source, "rb").read()
    if isinstance(raw, str):
        text = raw
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    try:
        df = pd.read_csv(_io.StringIO(text))
        if df.shape[1] == 1:                       # probably a ';' separated export
            df = pd.read_csv(_io.StringIO(text), sep=None, engine="python")
    except Exception as exc:
        raise ValueError(f"Could not read the file as a CSV table ({exc}).")
    return standardize_manager_universe(df)


def manager_universe_to_csv(universe):
    """CSV bytes of a standardized universe (strategies joined with ' | ')."""
    out = universe.copy()
    out["Strategies"] = out["Strategies"].map(lambda tags: " | ".join(tags))
    cols = [c for c in MANAGER_REQUIRED_COLUMNS + MANAGER_OPTIONAL_COLUMNS if c in out.columns]
    return out[cols].to_csv(index=False).encode("utf-8")


def manager_strategy_options(universe):
    """Taxonomy first, then any extra strategy label found in the data."""
    extras = sorted({t for tags in universe["Strategies"] for t in tags} - set(MANAGER_STRATEGIES))
    return MANAGER_STRATEGIES + extras


def search_managers(universe, strategies=None, country_query="", min_aum_musd=0):
    """Screen a standardized manager universe.
    - strategies: keep managers carrying AT LEAST ONE of these tags (empty = all)
    - country_query: free text, comma separated; matches the HQ country
      through FR/EN aliases ("UK", "Suisse", "États-Unis") or a partial name
    - min_aum_musd: minimum hedge fund AUM in USD millions (unknown AUM excluded when > 0)
    Sorted by AUM, largest first."""
    mask = pd.Series(True, index=universe.index)
    if strategies:
        wanted = set(strategies)
        mask &= universe["Strategies"].map(lambda tags: bool(wanted & set(tags)))
    mask &= _country_mask(universe["HQ Country"], country_query)
    if min_aum_musd and min_aum_musd > 0:
        mask &= universe["AUM (USD m)"].fillna(-1) >= min_aum_musd
    return (universe[mask].sort_values("AUM (USD m)", ascending=False, na_position="last")
            .reset_index(drop=True))


_SEED_SOURCE = ("With Intelligence Billion Dollar Club - hedge fund AUM at 30 Jun 2025, "
                "via https://altss.com/rankings/largest-hedge-funds")
# The 20 largest hedge fund managers by NET HEDGE FUND ASSETS (USD millions),
# transcribed from the source above. Strategy tags are the app author's
# indicative classification of the style given by the source (HFR-style
# taxonomy), NOT an official provider tag. Four rows are the hedge fund
# sleeve of a much larger long-only firm (BlackRock, Goldman Sachs AM,
# Wellington, PIMCO).
SEED_MANAGER_ROWS = [
    ("Bridgewater Associates", ["Global Macro", "Quantitative / Systematic"], "Westport", "United States", 78000, "Macro and risk-parity"),
    ("AQR Capital Management", ["Quantitative / Systematic"], "Greenwich", "United States", 77600, "Systematic, factor-based"),
    ("Millennium Management", ["Multi-Strategy"], "New York", "United States", 77500, "Multi-manager platform"),
    ("Elliott Management", ["Event Driven"], "West Palm Beach", "United States", 76100, "Activist, distressed and multi-strategy"),
    ("TCI Fund Management", ["Event Driven", "Equity Hedge"], "London", "United Kingdom", 70000, "Concentrated, long-biased activist equity"),
    ("Man Group", ["Quantitative / Systematic", "Managed Futures / CTA", "Equity Hedge"], "London", "United Kingdom", 66500, "Listed manager: AHL (systematic trend), GLG (discretionary), Numeric (quant equity)"),
    ("Citadel", ["Multi-Strategy"], "Miami", "United States", 66000, "Multi-strategy"),
    ("D.E. Shaw & Co.", ["Quantitative / Systematic", "Global Macro"], "New York", "United States", 65800, "Quantitative plus discretionary macro"),
    ("Two Sigma", ["Quantitative / Systematic"], "New York", "United States", 64800, "Quantitative, data-driven"),
    ("BlackRock", ["Multi-Strategy", "Quantitative / Systematic"], "New York", "United States", 55800, "Hedge fund sleeve of a larger long-only firm (systematic and fundamental)"),
    ("Adage Capital Management", ["Equity Hedge"], "Boston", "United States", 49000, "Fundamental long/short equity"),
    ("Goldman Sachs Asset Management", ["Multi-Strategy", "Credit", "Global Macro"], "New York", "United States", 48000, "Hedge fund sleeve of a larger firm (multi-strategy, credit, macro)"),
    ("Renaissance Technologies", ["Quantitative / Systematic"], "East Setauket", "United States", 46000, "Quantitative"),
    ("Marshall Wace", ["Equity Hedge", "Quantitative / Systematic"], "London", "United Kingdom", 43000, "Equity long/short and systematic"),
    ("Point72", ["Multi-Strategy", "Equity Hedge", "Quantitative / Systematic"], "Stamford", "United States", 37700, "Multi-strategy with discretionary and systematic books"),
    ("Wellington Management", ["Multi-Strategy"], "Boston", "United States", 36400, "Hedge and alternatives sleeve of a larger long-only firm"),
    ("Viking Global Investors", ["Equity Hedge"], "Greenwich", "United States", 36000, "Fundamental long/short equity"),
    ("Davidson Kempner", ["Event Driven", "Credit"], "New York", "United States", 35600, "Credit-oriented: distressed, event-driven, merger arbitrage"),
    ("Farallon Capital", ["Event Driven", "Multi-Strategy"], "San Francisco", "United States", 35600, "Multi-strategy and event-driven"),
    ("PIMCO", ["Credit", "Global Macro", "Relative Value"], "Newport Beach", "United States", 32200, "Hedge fund sleeve of a larger fixed income firm (credit, macro, relative value)"),
]


def seed_manager_universe():
    """Built-in sample universe: the 20 largest hedge fund managers (see above)."""
    rows = [
        {"Manager": m, "Strategies": s, "HQ City": city, "HQ Country": country, "AUM (USD m)": aum,
         "AUM as of": "2025-06-30", "Source": _SEED_SOURCE, "Notes": note}
        for m, s, city, country, aum, note in SEED_MANAGER_ROWS
    ]
    return standardize_manager_universe(pd.DataFrame(rows))


# ---------------------------------------------------------------------
# Out-of-sample portfolio statistics (daily returns, 1-month VaR / ES)
# ---------------------------------------------------------------------
TRADING_DAYS_PER_MONTH = 21


def horizon_var_es(returns, horizon_days=TRADING_DAYS_PER_MONTH, alpha=0.05, method="sqrt_time"):
    """VaR and Expected Shortfall (as negative returns) over `horizon_days`
    from a series of DAILY returns. Two methods:
    - "sqrt_time": historical daily VaR / ES, with the mean scaled linearly
      and the deviation from the mean scaled by the square root of time
      (VaR_h = h*mu + sqrt(h)*(q - mu)). Works on short samples, but assumes
      independent daily returns.
    - "overlapping": historical quantile of overlapping `horizon_days`
      compounded returns. No scaling assumption, but heavily overlapping and
      needs at least ~40 days of history (NaN below).
    ES is the average of the returns at or below the VaR quantile."""
    r = returns.dropna()
    if len(r) < 2:
        return np.nan, np.nan
    h = horizon_days
    if method == "overlapping":
        if len(r) < h + 19:
            return np.nan, np.nan
        comp = np.expm1(np.log1p(r).rolling(h).sum().dropna())
        q = comp.quantile(alpha)
        return q, comp[comp <= q].mean()
    if method != "sqrt_time":
        raise ValueError(f"Unknown method: {method}")
    mu = r.mean()
    q = r.quantile(alpha)
    es = r[r <= q].mean()
    return h * mu + np.sqrt(h) * (q - mu), h * mu + np.sqrt(h) * (es - mu)


def oos_portfolio_stats(returns_df, risk_free_rate=0.0, horizon_days=TRADING_DAYS_PER_MONTH,
                        method="sqrt_time", trading_days=252):
    """Return / risk statistics for daily out-of-sample return series (one
    column per portfolio). Annualization is linear, like the rest of the
    app: return = mean x 252, variance = daily variance x 252. Sharpe =
    (annualized return - risk-free rate) / annualized volatility, where the
    risk-free rate is an annual decimal."""
    rows = {}
    for col in returns_df.columns:
        r = returns_df[col].dropna()
        if len(r) < 2:
            continue
        ann_ret = r.mean() * trading_days
        ann_var = r.var(ddof=1) * trading_days
        ann_vol = np.sqrt(ann_var)
        var_h, es_h = horizon_var_es(r, horizon_days, method=method)
        rows[col] = {
            "Observations (days)": len(r),
            "Annualized Return": ann_ret,
            "Annualized Variance": ann_var,
            "Annualized Volatility": ann_vol,
            "Monthly VaR 95%": var_h,
            "Monthly Expected Shortfall 95%": es_h,
            "Sharpe Ratio": (ann_ret - risk_free_rate) / ann_vol if ann_vol > 0 else np.nan,
        }
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------
# Company fundamentals (bottom-up): statements, ratios, quality scores
# ---------------------------------------------------------------------
# Yahoo's row labels differ between versions and companies, so every item is
# looked up through a list of candidate labels (accent/case-insensitive).
_STATEMENT_LABELS = {
    "Revenue": ("income", ["Total Revenue", "Operating Revenue", "Revenue"]),
    "GrossProfit": ("income", ["Gross Profit"]),
    "EBIT": ("income", ["Operating Income", "EBIT"]),
    "EBITDA": ("income", ["EBITDA", "Normalized EBITDA"]),
    "NetIncome": ("income", ["Net Income", "Net Income Common Stockholders",
                             "Net Income From Continuing Operation Net Minority Interest"]),
    "InterestExpense": ("income", ["Interest Expense", "Interest Expense Non Operating"]),
    "PretaxIncome": ("income", ["Pretax Income"]),
    "TaxProvision": ("income", ["Tax Provision", "Income Tax Expense"]),
    "SGA": ("income", ["Selling General And Administration", "Selling General Administrative",
                       "General And Administrative Expense"]),
    "DepAmortIncome": ("income", ["Reconciled Depreciation", "Depreciation And Amortization In Income Statement"]),
    "TotalAssets": ("balance", ["Total Assets"]),
    "CurrentAssets": ("balance", ["Current Assets", "Total Current Assets"]),
    "CurrentLiabilities": ("balance", ["Current Liabilities", "Total Current Liabilities"]),
    "TotalLiabilities": ("balance", ["Total Liabilities Net Minority Interest", "Total Liabilities"]),
    "LongTermDebt": ("balance", ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"]),
    "TotalDebt": ("balance", ["Total Debt"]),
    "Cash": ("balance", ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"]),
    "Equity": ("balance", ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"]),
    "RetainedEarnings": ("balance", ["Retained Earnings"]),
    "Receivables": ("balance", ["Accounts Receivable", "Receivables", "Net Receivable"]),
    "PPE": ("balance", ["Net PPE", "Property Plant Equipment Net"]),
    "Shares": ("balance", ["Ordinary Shares Number", "Share Issued"]),
    "OperatingCashFlow": ("cash", ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]),
    "CapEx": ("cash", ["Capital Expenditure"]),
    "FreeCashFlow": ("cash", ["Free Cash Flow"]),
    "DepAmort": ("cash", ["Depreciation And Amortization", "Depreciation Amortization Depletion", "Depreciation"]),
}
_STD_COLUMNS = list(_STATEMENT_LABELS) + [
    "NetDebt", "InvestedCapital", "WorkingCapital", "TaxRate",
]


def _pick_row(df, labels):
    """First matching row of a statement as a numeric Series (None if absent)."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    lookup = {normalize_text(i): i for i in df.index}
    for lab in labels:
        key = normalize_text(lab)
        if key in lookup:
            row = df.loc[lookup[key]]
            if isinstance(row, pd.DataFrame):          # duplicated label
                row = row.iloc[0]
            return pd.to_numeric(row, errors="coerce")
    return None


def standardize_statements(income, balance, cash, max_periods=5):
    """Yahoo statements (rows = items, columns = period ends) -> one DataFrame
    indexed by fiscal period end (oldest first) with standard column names.
    Missing items stay NaN; derived items (EBITDA, free cash flow, net debt,
    invested capital...) are filled from their components when absent."""
    frames = {"income": income, "balance": balance, "cash": cash}
    series = {}
    for key, (stmt, labels) in _STATEMENT_LABELS.items():
        s = _pick_row(frames[stmt], labels)
        if s is not None:
            s = s.copy()
            s.index = pd.to_datetime(s.index, errors="coerce")
            series[key] = s[~s.index.isna()]
    if not series:
        return pd.DataFrame()
    std = pd.DataFrame(series).sort_index()
    for col in _STD_COLUMNS:
        if col not in std.columns:
            std[col] = np.nan
    std["DepAmort"] = std["DepAmort"].fillna(std["DepAmortIncome"])
    std["EBITDA"] = std["EBITDA"].fillna(std["EBIT"] + std["DepAmort"])
    std["FreeCashFlow"] = std["FreeCashFlow"].fillna(std["OperatingCashFlow"] - std["CapEx"].abs())
    std["TotalDebt"] = std["TotalDebt"].fillna(std["LongTermDebt"])
    std["NetDebt"] = std["TotalDebt"] - std["Cash"]
    std["InvestedCapital"] = std["Equity"] + std["TotalDebt"] - std["Cash"]
    std["WorkingCapital"] = std["CurrentAssets"] - std["CurrentLiabilities"]
    tax = (std["TaxProvision"] / std["PretaxIncome"]).where(std["PretaxIncome"] > 0)
    std["TaxRate"] = tax.clip(0, 0.4).fillna(0.25)
    std = std[std[["Revenue", "TotalAssets"]].notna().any(axis=1)]
    return std.tail(max_periods)


def _safe_div(a, b):
    return a / b.where(b != 0)


def fundamental_ratios(std):
    """Per-year profitability, growth, leverage and cash-flow ratios from a
    standardized statement table. All are currency-free."""
    r = pd.DataFrame(index=std.index)
    r["Gross Margin"] = _safe_div(std["GrossProfit"], std["Revenue"])
    r["EBIT Margin"] = _safe_div(std["EBIT"], std["Revenue"])
    r["EBITDA Margin"] = _safe_div(std["EBITDA"], std["Revenue"])
    r["Net Margin"] = _safe_div(std["NetIncome"], std["Revenue"])
    r["FCF Margin"] = _safe_div(std["FreeCashFlow"], std["Revenue"])
    r["ROE"] = _safe_div(std["NetIncome"], std["Equity"].where(std["Equity"] > 0))
    r["ROA"] = _safe_div(std["NetIncome"], std["TotalAssets"])
    nopat = std["EBIT"] * (1 - std["TaxRate"])
    r["ROIC"] = _safe_div(nopat, std["InvestedCapital"].where(std["InvestedCapital"] > 0))
    for name, col in [("Revenue Growth", "Revenue"), ("EBIT Growth", "EBIT"), ("Net Income Growth", "NetIncome")]:
        prev = std[col].shift(1)
        r[name] = (std[col] / prev.where(prev > 0)) - 1
    r["Net Debt / EBITDA"] = _safe_div(std["NetDebt"], std["EBITDA"].where(std["EBITDA"] > 0))
    r["Interest Coverage"] = _safe_div(std["EBIT"], std["InterestExpense"].abs())
    r["Current Ratio"] = _safe_div(std["CurrentAssets"], std["CurrentLiabilities"])
    r["Debt / Equity"] = _safe_div(std["TotalDebt"], std["Equity"].where(std["Equity"] > 0))
    r["FCF Conversion"] = _safe_div(std["FreeCashFlow"], std["NetIncome"].where(std["NetIncome"] > 0))
    r["Asset Turnover"] = _safe_div(std["Revenue"], std["TotalAssets"])
    r["Accruals"] = _safe_div(std["NetIncome"] - std["OperatingCashFlow"], std["TotalAssets"])
    return r


def cagr(series):
    """Compound annual growth between the first and last non-null values (one
    step per period); NaN if fewer than 2 points or a non-positive endpoint."""
    s = series.dropna()
    if len(s) < 2 or s.iloc[0] <= 0 or s.iloc[-1] <= 0:
        return np.nan
    return (s.iloc[-1] / s.iloc[0]) ** (1 / (len(s) - 1)) - 1


def _ok(*values):
    return all(v is not None and not pd.isna(v) for v in values)


def _cmp(a, b, op):
    return bool(op(a, b)) if _ok(a, b) else None


def piotroski_fscore(std):
    """Piotroski F-score (0-9): nine pass/fail tests of profitability,
    balance-sheet strength and operating efficiency, last year vs the year
    before. Returns {'score', 'available', 'tests'}; a test with missing
    inputs is None and is not counted."""
    import operator as op
    group_a, group_b, group_c = "Profitability", "Leverage, liquidity, dilution", "Operating efficiency"
    if len(std) < 2:
        tests = [(n, g, None) for n, g in [
            ("Positive return on assets", group_a), ("Positive operating cash flow", group_a),
            ("Return on assets improving", group_a), ("Cash flow above net income", group_a),
            ("Long-term leverage falling", group_b), ("Current ratio improving", group_b),
            ("No new shares issued", group_b), ("Gross margin improving", group_c),
            ("Asset turnover improving", group_c)]]
    else:
        t, p = std.iloc[-1], std.iloc[-2]
        roa = lambda x: x["NetIncome"] / x["TotalAssets"] if _ok(x["TotalAssets"]) and x["TotalAssets"] > 0 else np.nan
        ltd = lambda x: x["LongTermDebt"] if _ok(x["LongTermDebt"]) else x["TotalDebt"]
        lev = lambda x: ltd(x) / x["TotalAssets"] if _ok(ltd(x), x["TotalAssets"]) and x["TotalAssets"] > 0 else np.nan
        cr = lambda x: x["CurrentAssets"] / x["CurrentLiabilities"] if _ok(x["CurrentLiabilities"]) and x["CurrentLiabilities"] > 0 else np.nan
        gm = lambda x: x["GrossProfit"] / x["Revenue"] if _ok(x["Revenue"]) and x["Revenue"] > 0 else np.nan
        at = lambda x: x["Revenue"] / x["TotalAssets"] if _ok(x["TotalAssets"]) and x["TotalAssets"] > 0 else np.nan
        tests = [
            ("Positive return on assets", group_a, _cmp(roa(t), 0, op.gt)),
            ("Positive operating cash flow", group_a, _cmp(t["OperatingCashFlow"], 0, op.gt)),
            ("Return on assets improving", group_a, _cmp(roa(t), roa(p), op.gt)),
            ("Cash flow above net income", group_a, _cmp(t["OperatingCashFlow"], t["NetIncome"], op.gt)),
            ("Long-term leverage falling", group_b, _cmp(lev(t), lev(p), op.lt)),
            ("Current ratio improving", group_b, _cmp(cr(t), cr(p), op.gt)),
            ("No new shares issued", group_b, _cmp(t["Shares"], p["Shares"] * 1.005, op.le)),
            ("Gross margin improving", group_c, _cmp(gm(t), gm(p), op.gt)),
            ("Asset turnover improving", group_c, _cmp(at(t), at(p), op.gt)),
        ]
    table = pd.DataFrame(tests, columns=["Test", "Group", "Result"])
    return {"score": int(sum(r is True for r in table["Result"])),
            "available": int(sum(r is not None for r in table["Result"])),
            "tests": table}


def altman_z_scores(std, market_cap=None):
    """Altman Z (public manufacturers; needs the market cap) and Z'' (works for
    non-manufacturers, book-value based). Zones: Z safe > 2.99, distress < 1.81;
    Z'' safe > 2.60, distress < 1.10. NOT meaningful for banks or insurers."""
    nan = np.nan
    out = {"Z": nan, "Zone": "n/a", "Z''": nan, "Zone''": "n/a", "components": {}}
    if std.empty:
        return out
    x = std.iloc[-1]
    ta = x["TotalAssets"]
    if not _ok(ta) or ta <= 0:
        return out
    x1 = x["WorkingCapital"] / ta
    x2 = x["RetainedEarnings"] / ta
    x3 = x["EBIT"] / ta
    x5 = x["Revenue"] / ta
    tl = x["TotalLiabilities"]
    x4_book = x["Equity"] / tl if _ok(tl) and tl > 0 else nan
    x4_mkt = market_cap / tl if _ok(market_cap, tl) and tl > 0 else nan
    out["components"] = {"X1 working capital / assets": x1, "X2 retained earnings / assets": x2,
                         "X3 EBIT / assets": x3, "X4 market cap / liabilities": x4_mkt,
                         "X4' book equity / liabilities": x4_book, "X5 sales / assets": x5}
    if _ok(x1, x2, x3, x4_mkt, x5):
        z = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4_mkt + 1.0 * x5
        out["Z"], out["Zone"] = z, ("Safe" if z > 2.99 else "Grey" if z >= 1.81 else "Distress")
    if _ok(x1, x2, x3, x4_book):
        zd = 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4_book
        out["Z''"], out["Zone''"] = zd, ("Safe" if zd > 2.6 else "Grey" if zd >= 1.1 else "Distress")
    return out


def beneish_m_score(std, threshold=-1.78):
    """Beneish M-score (8 variables, last year vs the year before): a screen
    for earnings manipulation. M above -1.78 is a warning sign, not proof.
    NaN (with the list of missing inputs) when an input is unavailable.
    NOT meaningful for banks or insurers."""
    out = {"M": np.nan, "flag": None, "components": {}, "missing": [], "threshold": threshold}
    if len(std) < 2:
        out["missing"] = ["needs two annual periods"]
        return out
    t, p = std.iloc[-1], std.iloc[-2]

    def ratio(a, b):
        return a / b if _ok(a, b) and b != 0 else np.nan

    gm_t, gm_p = ratio(t["GrossProfit"], t["Revenue"]), ratio(p["GrossProfit"], p["Revenue"])
    aq = lambda x: 1 - ratio(x["CurrentAssets"] + x["PPE"], x["TotalAssets"])
    dep = lambda x: ratio(x["DepAmort"], x["DepAmort"] + x["PPE"])
    lv = lambda x: ratio(x["CurrentLiabilities"] + (x["LongTermDebt"] if _ok(x["LongTermDebt"]) else x["TotalDebt"]),
                         x["TotalAssets"])
    comps = {
        "DSRI": ratio(ratio(t["Receivables"], t["Revenue"]), ratio(p["Receivables"], p["Revenue"])),
        "GMI": ratio(gm_p, gm_t),
        "AQI": ratio(aq(t), aq(p)),
        "SGI": ratio(t["Revenue"], p["Revenue"]),
        "DEPI": ratio(dep(p), dep(t)),
        "SGAI": ratio(ratio(t["SGA"], t["Revenue"]), ratio(p["SGA"], p["Revenue"])),
        "LVGI": ratio(lv(t), lv(p)),
        "TATA": ratio(t["NetIncome"] - t["OperatingCashFlow"], t["TotalAssets"]),
    }
    out["components"] = comps
    out["missing"] = [k for k, v in comps.items() if not _ok(v)]
    if not out["missing"]:
        m = (-4.84 + 0.920 * comps["DSRI"] + 0.528 * comps["GMI"] + 0.404 * comps["AQI"]
             + 0.892 * comps["SGI"] + 0.115 * comps["DEPI"] - 0.172 * comps["SGAI"]
             + 4.679 * comps["TATA"] - 0.327 * comps["LVGI"])
        out["M"], out["flag"] = m, bool(m > threshold)
    return out


def magic_formula_inputs(std, market_cap=None):
    """Greenblatt's two ratios (simplified): earnings yield = EBIT / enterprise
    value, and return on capital = EBIT / (net working capital excluding cash
    + net fixed assets)."""
    out = {"Earnings Yield": np.nan, "Return on Capital": np.nan}
    if std.empty:
        return out
    x = std.iloc[-1]
    if _ok(market_cap, x["TotalDebt"], x["Cash"], x["EBIT"]):
        ev = market_cap + x["TotalDebt"] - x["Cash"]
        if ev > 0:
            out["Earnings Yield"] = x["EBIT"] / ev
    if _ok(x["CurrentAssets"], x["Cash"], x["CurrentLiabilities"], x["PPE"], x["EBIT"]):
        capital = (x["CurrentAssets"] - x["Cash"] - x["CurrentLiabilities"]) + x["PPE"]
        if capital > 0:
            out["Return on Capital"] = x["EBIT"] / capital
    return out


def magic_formula_ranks(table):
    """Rank companies on earnings yield and return on capital (1 = best each),
    add the two ranks, and re-rank. `table` is indexed by ticker with columns
    'Earnings Yield' and 'Return on Capital'; companies missing either are
    left out (NaN)."""
    t = table[["Earnings Yield", "Return on Capital"]].dropna()
    if t.empty:
        return pd.Series(np.nan, index=table.index)
    total = t["Earnings Yield"].rank(ascending=False) + t["Return on Capital"].rank(ascending=False)
    return total.rank(method="min").reindex(table.index)


def market_cap_major_units(info):
    """Market cap in the MAJOR unit of the listing currency (pounds, not
    pence). For minor-unit listings Yahoo's market cap may be in either unit,
    so it is compared with price x shares to tell which. None if unavailable."""
    if not info:
        return None
    mc = info.get("marketCap")
    if mc is None or pd.isna(mc) or mc <= 0:
        return None
    _, scale = split_currency_code(info.get("currency"))
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    shares = info.get("sharesOutstanding")
    if scale != 1.0 and price and shares:
        implied = price * shares                      # in the minor unit (pence)
        if abs(mc / implied - 1) < 0.35:
            return float(mc) * scale
    return float(mc)


def valuation_snapshot(std, market_cap=None, dividend_yield=None):
    """Valuation multiples on the last fiscal year. `market_cap` must be in the
    SAME currency as the statements."""
    nan = np.nan
    out = {k: nan for k in ["Market Cap", "Enterprise Value", "P/E", "P/B", "P/S", "EV/EBITDA", "EV/EBIT",
                            "Earnings Yield (EBIT/EV)", "FCF Yield", "Dividend Yield"]}
    out["Dividend Yield"] = dividend_yield if _ok(dividend_yield) else nan
    if std.empty or not _ok(market_cap):
        return out
    x = std.iloc[-1]
    out["Market Cap"] = market_cap
    if _ok(x["NetIncome"]) and x["NetIncome"] > 0:
        out["P/E"] = market_cap / x["NetIncome"]
    if _ok(x["Equity"]) and x["Equity"] > 0:
        out["P/B"] = market_cap / x["Equity"]
    if _ok(x["Revenue"]) and x["Revenue"] > 0:
        out["P/S"] = market_cap / x["Revenue"]
    if _ok(x["FreeCashFlow"]):
        out["FCF Yield"] = x["FreeCashFlow"] / market_cap
    if _ok(x["TotalDebt"], x["Cash"]):
        ev = market_cap + x["TotalDebt"] - x["Cash"]
        out["Enterprise Value"] = ev
        if ev > 0:
            if _ok(x["EBITDA"]) and x["EBITDA"] > 0:
                out["EV/EBITDA"] = ev / x["EBITDA"]
            if _ok(x["EBIT"]) and x["EBIT"] > 0:
                out["EV/EBIT"] = ev / x["EBIT"]
            if _ok(x["EBIT"]):
                out["Earnings Yield (EBIT/EV)"] = x["EBIT"] / ev
    return out


import time as _time  # noqa: E402

INFO_RETRIES = 2
INFO_RETRY_DELAY = 0.6   # seconds between two attempts at Yahoo's info (set to 0 in tests)


def build_company_profile(ticker, income, balance, cash, info=None, fx_to_statement=1.0, notes=None,
                          market_cap_override=None):
    """Everything the Fundamentals tab shows for one company, from raw Yahoo
    statements. `fx_to_statement` converts the listing-currency market cap
    into the statements' currency (None if that rate is unavailable).
    `market_cap_override` is a market cap typed in by the user, in the
    STATEMENTS' currency, used instead of the Yahoo-derived one."""
    info = info or {}
    base_notes = list(notes or [])
    warnings = list(base_notes)
    std = standardize_statements(income, balance, cash)
    profile = {"ticker": ticker, "available": False, "message": "", "warnings": warnings,
               "name": info.get("longName") or info.get("shortName") or ticker,
               "sector": info.get("sector") or "", "industry": info.get("industry") or "",
               "listing_currency": split_currency_code(info.get("currency"))[0] or "",
               "statement_currency": split_currency_code(info.get("financialCurrency"))[0] or ""}
    if std.empty:
        profile["message"] = ("No annual financial statements found on Yahoo for this ticker. This is "
                              "normal for ETFs, funds and indices; otherwise the data is missing.")
        return profile

    if len(std) < 3:
        warnings.append(f"Only {len(std)} annual period(s) available: trends and scores are limited.")
    sector_text = f"{profile['sector']} {profile['industry']}".lower()
    if any(w in sector_text for w in ("financial", "bank", "insurance")):
        warnings.append("Banks, insurers and other financials: Altman, Beneish, working-capital based "
                        "ratios and Piotroski's margin tests are not meaningful for them.")

    mc_listing = market_cap_major_units(info)
    if market_cap_override is not None and _ok(market_cap_override) and market_cap_override > 0:
        mc_stmt = float(market_cap_override)
        mc_source = "manual input"
        warnings.append("Market cap entered manually (not taken from Yahoo).")
    else:
        if mc_listing is None:
            warnings.append("Market capitalization unavailable (Yahoo's info, fast_info and price x shares "
                            "all failed): valuation multiples cannot be computed. You can enter it manually.")
        else:
            _, scale = split_currency_code(info.get("currency"))
            has_cross_check = bool((info.get("currentPrice") or info.get("regularMarketPrice"))
                                   and info.get("sharesOutstanding"))
            if scale != 1.0 and not has_cross_check:
                warnings.append("The market cap of this stock (quoted in a minor currency unit such as pence) "
                                "could not be cross-checked against price x shares: verify its order of magnitude.")
        mc_stmt = mc_listing * fx_to_statement if _ok(mc_listing, fx_to_statement) else None
        mc_source = info.get("_marketCapSource") or ("Yahoo info" if info.get("marketCap") else None)

    ratios = fundamental_ratios(std)
    dy = info.get("trailingAnnualDividendYield")
    valuation = valuation_snapshot(std, mc_stmt, dy)
    pio = piotroski_fscore(std)
    alt = altman_z_scores(std, mc_stmt)
    ben = beneish_m_score(std)
    magic = magic_formula_inputs(std, mc_stmt)
    last = ratios.iloc[-1]
    summary = {
        "Name": profile["name"], "Sector": profile["sector"],
        "P/E": valuation["P/E"], "P/B": valuation["P/B"], "EV/EBITDA": valuation["EV/EBITDA"],
        "EV/EBIT": valuation["EV/EBIT"], "FCF Yield": valuation["FCF Yield"],
        "Earnings Yield (EBIT/EV)": valuation["Earnings Yield (EBIT/EV)"],
        "ROIC": last["ROIC"], "ROE": last["ROE"], "EBIT Margin": last["EBIT Margin"],
        "Net Margin": last["Net Margin"], "Revenue CAGR": cagr(std["Revenue"]),
        "Net Debt / EBITDA": last["Net Debt / EBITDA"], "Interest Coverage": last["Interest Coverage"],
        "Piotroski F-Score": pio["score"], "Piotroski Tests": pio["available"],
        "Altman Z": alt["Z"], "Altman Zone": alt["Zone"], "Altman Z''": alt["Z''"],
        "Altman Zone''": alt["Zone''"], "Beneish M": ben["M"], "Beneish Flag": ben["flag"],
        "Earnings Yield": magic["Earnings Yield"], "Return on Capital": magic["Return on Capital"],
    }
    profile.update({"available": True, "std": std, "ratios": ratios, "valuation": valuation,
                    "piotroski": pio, "altman": alt, "beneish": ben, "magic": magic,
                    "market_cap_statement_ccy": mc_stmt, "market_cap_source": mc_source, "summary": summary,
                    "raw": {"income": income, "balance": balance, "cash": cash, "info": info,
                            "fx_to_statement": fx_to_statement, "notes": base_notes}})
    return profile


def rebuild_profile_with_market_cap(profile, market_cap_statement_ccy):
    """Same company, recomputed with a market cap typed in by the user (in the
    statements' currency). Valuation multiples, Altman Z and the Magic Formula
    inputs all depend on it."""
    if not profile.get("available") or "raw" not in profile:
        return profile
    raw = profile["raw"]
    return build_company_profile(profile["ticker"], raw["income"], raw["balance"], raw["cash"], raw["info"],
                                 fx_to_statement=raw["fx_to_statement"], notes=raw["notes"],
                                 market_cap_override=market_cap_statement_ccy)


def _fast_info_value(fast, *keys):
    """First available value among `keys` of a yfinance FastInfo (item or
    attribute access), or None."""
    if fast is None:
        return None
    for key in keys:
        for getter in (lambda: fast[key], lambda: getattr(fast, key)):
            try:
                value = getter()
            except Exception:
                continue
            if value is not None and not (isinstance(value, float) and pd.isna(value)):
                return value
    return None


def _read_info(tk):
    """Yahoo's info dict, retried a couple of times: it intermittently comes
    back empty or without the market data (rate limiting)."""
    info = {}
    for attempt in range(INFO_RETRIES + 1):
        try:
            info = tk.info or {}
        except Exception:
            info = {}
        if info.get("marketCap") or info.get("currency") or info.get("longName"):
            break
        if attempt < INFO_RETRIES and INFO_RETRY_DELAY > 0:
            _time.sleep(INFO_RETRY_DELAY)
    return dict(info)


def _latest_statement_shares(balance):
    """Most recent share count found on the balance sheet, or None."""
    s = _pick_row(balance, _STATEMENT_LABELS["Shares"][1])
    if s is None:
        return None
    s = s.copy()
    s.index = pd.to_datetime(s.index, errors="coerce")
    s = s[~s.index.isna()].dropna().sort_index()
    return float(s.iloc[-1]) if len(s) else None


def enrich_market_info(info, fast=None, last_close=None, statement_shares=None):
    """Make sure a market cap is available, trying in order: Yahoo's info,
    Yahoo's fast_info, price x shares outstanding, and finally price x the
    share count of the latest balance sheet (approximate). The currency, price
    and share count are filled in from the same sources so that
    `market_cap_major_units` can cross-check pence-quoted stocks. The source
    used is recorded in '_marketCapSource'."""
    out = dict(info or {})
    if not out.get("currency"):
        currency = _fast_info_value(fast, "currency")
        if currency:
            out["currency"] = currency
    price = (out.get("currentPrice") or out.get("regularMarketPrice")
             or _fast_info_value(fast, "lastPrice", "last_price") or last_close)
    shares = out.get("sharesOutstanding") or _fast_info_value(fast, "shares")
    if price and not out.get("currentPrice"):
        out["currentPrice"] = float(price)
    if shares and not out.get("sharesOutstanding"):
        out["sharesOutstanding"] = float(shares)
    if out.get("marketCap"):
        out.setdefault("_marketCapSource", "Yahoo info")
        return out
    fast_cap = _fast_info_value(fast, "marketCap", "market_cap")
    if fast_cap and fast_cap > 0:
        out["marketCap"], out["_marketCapSource"] = float(fast_cap), "Yahoo fast_info"
    elif price and shares:
        out["marketCap"], out["_marketCapSource"] = float(price) * float(shares), "price x shares outstanding"
    elif price and statement_shares:
        out["sharesOutstanding"] = float(statement_shares)
        out["marketCap"] = float(price) * float(statement_shares)
        out["_marketCapSource"] = "price x shares of the latest balance sheet (approximate)"
    return out


def fetch_statements(ticker):
    """Annual income statement, balance sheet, cash flow and an info dict
    (with the market cap filled in from fallback sources when Yahoo's info
    omits it) for one ticker. Empty objects when Yahoo has nothing."""
    tk = yf.Ticker(ticker)

    def _get(*names):
        for n in names:
            try:
                df = getattr(tk, n)
            except Exception:
                continue
            if isinstance(df, pd.DataFrame) and not df.empty:
                return df
        return pd.DataFrame()

    income = _get("income_stmt", "financials")
    balance = _get("balance_sheet")
    cash = _get("cashflow", "cash_flow")
    info = _read_info(tk)
    try:
        fast = tk.fast_info
    except Exception:
        fast = None
    shares_stmt = _latest_statement_shares(balance)
    enriched = enrich_market_info(info, fast, None, shares_stmt)
    if not enriched.get("marketCap") and not enriched.get("currentPrice"):
        last_close = None
        try:
            closes = tk.history(period="5d")["Close"].dropna()
            last_close = float(closes.iloc[-1]) if len(closes) else None
        except Exception:
            pass
        if last_close:
            enriched = enrich_market_info(info, fast, last_close, shares_stmt)
    return income, balance, cash, enriched


def fx_rate(from_ccy, to_ccy):
    """Latest Yahoo rate: units of `to_ccy` per 1 `from_ccy` (None if unavailable)."""
    if not from_ccy or not to_ccy:
        return None
    if from_ccy == to_ccy:
        return 1.0
    try:
        close = yf.download(f"{from_ccy}{to_ccy}=X", period="5d", auto_adjust=True)["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        value = float(close.dropna().iloc[-1])
        return value if value > 0 else None
    except Exception:
        return None


def load_company_profile(ticker):
    """Download and analyse one company (network). The listing-currency market
    cap is converted into the statements' currency first, so P/E, EV/EBITDA
    and Altman's X4 never mix currencies (e.g. Diageo: listed in pence,
    reports in USD)."""
    income, balance, cash, info = fetch_statements(ticker)
    listing = split_currency_code(info.get("currency"))[0]
    reporting = split_currency_code(info.get("financialCurrency"))[0]
    notes, fx = [], 1.0
    if listing and reporting and listing != reporting:
        fx = fx_rate(listing, reporting)
        if fx is None:
            notes.append(f"FX rate {listing}{reporting}=X unavailable: valuation multiples cannot be "
                         f"computed (the stock trades in {listing} but reports in {reporting}).")
        else:
            notes.append(f"The stock trades in {listing} but reports in {reporting}: market cap converted "
                         f"at {fx:.4f} {reporting} per {listing} before computing multiples.")
    elif not reporting:
        notes.append("Statement currency unknown: assumed equal to the listing currency.")
    return build_company_profile(ticker, income, balance, cash, info, fx_to_statement=fx, notes=notes)


def compare_profiles(profiles):
    """One row per available company with the headline metrics and scores,
    plus the Magic Formula rank across the set."""
    rows = {t: p["summary"] for t, p in profiles.items() if p.get("available")}
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).T
    text_cols = {"Name", "Sector", "Altman Zone", "Altman Zone''", "Beneish Flag"}
    for col in df.columns:
        if col not in text_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Magic Formula Rank"] = magic_formula_ranks(df)
    return df

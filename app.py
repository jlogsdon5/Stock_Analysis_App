import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy.stats import jarque_bera, norm, probplot

TRADING_DAYS = 252
BENCHMARK = "^GSPC"


st.set_page_config(
    page_title="Stock Comparison and Analysis",
    page_icon="📈",
    layout="wide",
)


@st.cache_data(ttl=3600, show_spinner=False)
def download_market_data(tickers: tuple[str, ...], start_date: str, end_date: str):
    """Download adjusted close data for selected tickers and the benchmark."""
    all_series: dict[str, pd.Series] = {}
    failed: dict[str, str] = {}

    def extract_price_series(df: pd.DataFrame, symbol: str) -> pd.Series | None:
        if df is None or df.empty:
            return None

        price_col = None
        for candidate in ["Adj Close", "Close"]:
            if candidate in df.columns:
                price_col = candidate
                break

        if price_col is None:
            return None

        series = df[price_col].dropna().copy()
        if series.empty:
            return None

        series.index = pd.to_datetime(series.index)
        try:
            if series.index.tz is not None:
                series.index = series.index.tz_localize(None)
        except AttributeError:
            pass
        series.name = symbol
        return series

    request_end = (pd.to_datetime(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    for symbol in list(tickers) + [BENCHMARK]:
        try:
            raw = yf.download(
                symbol,
                start=start_date,
                end=request_end,
                progress=False,
                auto_adjust=False,
                threads=False,
            )
        except Exception as exc:  # pragma: no cover - network/runtime safety
            failed[symbol] = f"download error: {exc}"
            continue

        series = extract_price_series(raw, symbol)
        if series is None:
            failed[symbol] = "no adjusted close data returned"
            continue

        if symbol != BENCHMARK and len(series) < 50:
            failed[symbol] = "insufficient history returned"
            continue

        all_series[symbol] = series

    prices = pd.concat(all_series.values(), axis=1).sort_index() if all_series else pd.DataFrame()
    return prices, failed


@st.cache_data(show_spinner=False)
def prepare_analysis(prices: pd.DataFrame, selected_tickers: tuple[str, ...]):
    selected = list(selected_tickers)
    analysis_prices = prices[selected + [BENCHMARK]].copy()
    returns = analysis_prices.pct_change().dropna()

    stats = pd.DataFrame(index=analysis_prices.columns)
    stats["Annualized Mean Return"] = returns.mean() * TRADING_DAYS
    stats["Annualized Volatility"] = returns.std() * math.sqrt(TRADING_DAYS)
    stats["Skewness"] = returns.skew()
    stats["Kurtosis"] = returns.kurt()
    stats["Minimum Daily Return"] = returns.min()
    stats["Maximum Daily Return"] = returns.max()

    equal_weight_returns = returns[selected].mean(axis=1)
    wealth = pd.concat(
        [
            returns[selected + [BENCHMARK]],
            equal_weight_returns.rename("Equal-Weight Portfolio"),
        ],
        axis=1,
    )
    wealth = (1 + wealth).cumprod() * 10_000

    return analysis_prices, returns, stats, wealth, equal_weight_returns


@st.cache_data(show_spinner=False)
def compute_two_asset_curve(pair_returns: pd.DataFrame):
    mean_annual = pair_returns.mean() * TRADING_DAYS
    cov_annual = pair_returns.cov() * TRADING_DAYS
    weights = np.linspace(0, 1, 101)

    volatilities = []
    returns = []
    for w in weights:
        weight_vec = np.array([w, 1 - w])
        portfolio_return = float(weight_vec @ mean_annual.values)
        portfolio_vol = float(np.sqrt(weight_vec @ cov_annual.values @ weight_vec.T))
        returns.append(portfolio_return)
        volatilities.append(portfolio_vol)

    curve = pd.DataFrame(
        {
            "Weight on Stock A": weights,
            "Portfolio Annualized Return": returns,
            "Portfolio Annualized Volatility": volatilities,
        }
    )
    return curve, mean_annual, cov_annual


@st.cache_data(show_spinner=False)
def compute_rolling_vol(returns: pd.DataFrame, window: int):
    return returns.rolling(window).std() * math.sqrt(TRADING_DAYS)


@st.cache_data(show_spinner=False)
def compute_rolling_corr(series_a: pd.Series, series_b: pd.Series, window: int):
    return series_a.rolling(window).corr(series_b)


@st.cache_data(show_spinner=False)
def get_probplot_points(return_series: pd.Series):
    osm, osr = probplot(return_series, dist="norm", fit=False)
    return np.asarray(osm), np.asarray(osr)


@st.cache_data(show_spinner=False)
def get_normal_fit_curve(return_series: pd.Series):
    mu, sigma = norm.fit(return_series)
    x_values = np.linspace(return_series.min(), return_series.max(), 250)
    y_values = norm.pdf(x_values, mu, sigma)
    return mu, sigma, x_values, y_values



def parse_tickers(text: str) -> list[str]:
    raw = [item.strip().upper() for item in text.replace("\n", ",").split(",")]
    cleaned = [item for item in raw if item]
    deduped = list(dict.fromkeys(cleaned))
    return deduped



def format_pct(value: float) -> str:
    return f"{value:.2%}"


st.title("📈 Stock Comparison and Analysis Application")
st.caption(
    "Compare 2 to 5 stocks using adjusted closing prices, return statistics, risk analysis, "
    "correlation tools, and a two-asset diversification explorer."
)

with st.sidebar:
    st.header("Configuration")
    stored_tickers = st.session_state.get("tickers_input", "AAPL, MSFT, NVDA")
    stored_start = st.session_state.get("start_date", date.today() - timedelta(days=365 * 5))
    stored_end = st.session_state.get("end_date", date.today())

    with st.form("controls"):
        tickers_input = st.text_area(
            "Enter 2 to 5 ticker symbols (comma separated)",
            value=stored_tickers,
            help="Example: AAPL, MSFT, NVDA",
            height=100,
        )
        start_date = st.date_input("Start date", value=stored_start)
        end_date = st.date_input("End date", value=stored_end)
        submitted = st.form_submit_button("Run analysis")

    with st.expander("About / Methodology", expanded=False):
        st.markdown(
            """
            - **Data source:** Yahoo Finance via `yfinance`
            - **Prices used:** Adjusted close prices
            - **Returns:** Simple arithmetic daily returns using `pct_change()`
            - **Annualization:** 252 trading days per year
            - **Benchmark:** S&P 500 (`^GSPC`) for comparison
            - **Cumulative wealth:** `(1 + r).cumprod()` starting from $10,000
            - **Portfolio explorer:** Uses annualized mean returns and annualized covariance
            """
        )

if submitted:
    st.session_state["analysis_ready"] = True
    st.session_state["tickers_input"] = tickers_input
    st.session_state["start_date"] = start_date
    st.session_state["end_date"] = end_date

if not st.session_state.get("analysis_ready", False):
    st.info("Enter your tickers and dates in the sidebar, then click **Run analysis**.")
    st.stop()

selected_start = st.session_state["start_date"]
selected_end = st.session_state["end_date"]
tickers = parse_tickers(st.session_state["tickers_input"])

if len(tickers) < 2 or len(tickers) > 5:
    st.error("Please provide at least 2 and no more than 5 unique ticker symbols.")
    st.stop()

if selected_start >= selected_end:
    st.error("The end date must be after the start date.")
    st.stop()

if (selected_end - selected_start).days < 365:
    st.error("Please select a date range of at least 1 year.")
    st.stop()

try:
    with st.spinner("Downloading market data and building the analysis..."):
        raw_prices, failed_downloads = download_market_data(
            tuple(tickers),
            selected_start.strftime("%Y-%m-%d"),
            selected_end.strftime("%Y-%m-%d"),
        )

    if BENCHMARK in failed_downloads or BENCHMARK not in raw_prices.columns:
        st.error("The S&P 500 benchmark (^GSPC) could not be downloaded. Please try again later.")
        st.stop()

    invalid_or_failed = [ticker for ticker in tickers if ticker in failed_downloads]
    if invalid_or_failed:
        details = "; ".join(f"{ticker} ({failed_downloads[ticker]})" for ticker in invalid_or_failed)
        st.error(f"The following ticker(s) could not be used: {details}")

    valid_tickers = [ticker for ticker in tickers if ticker in raw_prices.columns and ticker not in invalid_or_failed]
    if len(valid_tickers) < 2:
        st.error("Fewer than 2 valid ticker symbols remain after validation. Please update your inputs.")
        st.stop()

    stock_prices = raw_prices[valid_tickers].copy()
    missing_share = stock_prices.isna().mean().sort_values(ascending=False)
    dropped_for_missing = missing_share[missing_share > 0.05].index.tolist()
    if dropped_for_missing:
        st.warning(
            "Dropped ticker(s) with more than 5% missing values in the selected range: "
            + ", ".join(dropped_for_missing)
        )
        valid_tickers = [ticker for ticker in valid_tickers if ticker not in dropped_for_missing]

    if len(valid_tickers) < 2:
        st.error(
            "After handling missing data, fewer than 2 tickers remain. Choose a different set of stocks or date range."
        )
        st.stop()

    aligned_prices = raw_prices[valid_tickers + [BENCHMARK]].dropna(how="any")
    if aligned_prices.empty or len(aligned_prices) < 252:
        st.error(
            "There is not enough overlapping data across the selected stocks and benchmark for a 1-year analysis."
        )
        st.stop()

    overlap_start = aligned_prices.index.min().date()
    overlap_end = aligned_prices.index.max().date()
    if overlap_start > selected_start or overlap_end < selected_end:
        st.info(
            f"Using the overlapping date range available across the remaining tickers: **{overlap_start}** to **{overlap_end}**."
        )

    prices, returns, summary_stats, wealth_index, equal_weight_returns = prepare_analysis(
        aligned_prices,
        tuple(valid_tickers),
    )

except Exception as exc:  # pragma: no cover - streamlit runtime safety
    st.error(f"Something went wrong while preparing the analysis: {exc}")
    st.stop()

st.success(f"Analysis ready for: {', '.join(valid_tickers)}")

prices_tab, risk_tab, corr_tab, about_tab = st.tabs(
    [
        "Price & Return Analysis",
        "Risk & Distribution",
        "Correlation & Diversification",
        "About the App",
    ]
)

with prices_tab:
    st.subheader("Adjusted Closing Prices")
    visible_price_series = st.multiselect(
        "Select stocks to show on the price chart",
        options=valid_tickers,
        default=valid_tickers,
        key="price_multiselect",
    )

    if visible_price_series:
        price_fig = go.Figure()
        for ticker in visible_price_series:
            price_fig.add_trace(
                go.Scatter(
                    x=prices.index,
                    y=prices[ticker],
                    mode="lines",
                    name=ticker,
                )
            )
        price_fig.update_layout(
            title="Adjusted Closing Prices Over Time",
            xaxis_title="Date",
            yaxis_title="Adjusted Close Price ($)",
            legend_title="Ticker",
            hovermode="x unified",
        )
        st.plotly_chart(price_fig, use_container_width=True)
    else:
        st.warning("Select at least one stock to display the price chart.")

    st.subheader("Daily Returns Summary Statistics")
    stats_display = summary_stats.copy()
    pct_columns = [
        "Annualized Mean Return",
        "Annualized Volatility",
        "Minimum Daily Return",
        "Maximum Daily Return",
    ]
    for col in pct_columns:
        stats_display[col] = stats_display[col].map(lambda x: f"{x:.2%}")
    for col in ["Skewness", "Kurtosis"]:
        stats_display[col] = stats_display[col].map(lambda x: f"{x:.4f}")
    st.dataframe(stats_display, use_container_width=True)

    st.subheader("Cumulative Wealth Index")
    wealth_fig = go.Figure()
    for col in wealth_index.columns:
        wealth_fig.add_trace(
            go.Scatter(
                x=wealth_index.index,
                y=wealth_index[col],
                mode="lines",
                name=col,
            )
        )
    wealth_fig.update_layout(
        title="Growth of $10,000 Investment",
        xaxis_title="Date",
        yaxis_title="Portfolio Value ($)",
        legend_title="Series",
        hovermode="x unified",
    )
    st.plotly_chart(wealth_fig, use_container_width=True)

    with st.expander("Equal-weight portfolio note"):
        st.write(
            "The equal-weight portfolio averages the selected stocks' daily simple returns each day, then compounds those returns over time."
        )

with risk_tab:
    st.subheader("Rolling Annualized Volatility")
    vol_window = st.slider(
        "Rolling volatility window (trading days)",
        min_value=20,
        max_value=180,
        value=60,
        step=10,
        key="rolling_vol_window",
    )
    rolling_vol = compute_rolling_vol(returns[valid_tickers], vol_window)
    vol_fig = go.Figure()
    for ticker in valid_tickers:
        vol_fig.add_trace(
            go.Scatter(
                x=rolling_vol.index,
                y=rolling_vol[ticker],
                mode="lines",
                name=ticker,
            )
        )
    vol_fig.update_layout(
        title=f"{vol_window}-Day Rolling Annualized Volatility",
        xaxis_title="Date",
        yaxis_title="Annualized Volatility",
        legend_title="Ticker",
        hovermode="x unified",
    )
    st.plotly_chart(vol_fig, use_container_width=True)

    st.subheader("Distribution Analysis")
    selected_stock = st.selectbox(
        "Select a stock for distribution diagnostics",
        options=valid_tickers,
        key="distribution_stock",
    )
    distribution_view = st.radio(
        "Choose view",
        options=["Histogram + Normal Curve", "Q-Q Plot"],
        horizontal=True,
        key="distribution_view",
    )

    stock_returns = returns[selected_stock].dropna()
    jb_stat, jb_pvalue = jarque_bera(stock_returns)
    decision = "Rejects normality (p < 0.05)" if jb_pvalue < 0.05 else "Fails to reject normality (p ≥ 0.05)"

    col1, col2, col3 = st.columns(3)
    col1.metric("Jarque-Bera Statistic", f"{jb_stat:.4f}")
    col2.metric("p-value", f"{jb_pvalue:.6f}")
    col3.metric("Conclusion", decision)

    if distribution_view == "Histogram + Normal Curve":
        mu, sigma, x_fit, y_fit = get_normal_fit_curve(stock_returns)
        hist_fig = go.Figure()
        hist_fig.add_trace(
            go.Histogram(
                x=stock_returns,
                nbinsx=50,
                histnorm="probability density",
                name="Daily Returns",
                opacity=0.75,
            )
        )
        hist_fig.add_trace(
            go.Scatter(
                x=x_fit,
                y=y_fit,
                mode="lines",
                name=f"Normal Fit (μ={mu:.4f}, σ={sigma:.4f})",
            )
        )
        hist_fig.update_layout(
            title=f"Distribution of Daily Returns: {selected_stock}",
            xaxis_title="Daily Return",
            yaxis_title="Density",
            barmode="overlay",
        )
        st.plotly_chart(hist_fig, use_container_width=True)
    else:
        theoretical_q, ordered_returns = get_probplot_points(stock_returns)
        qq_fig = go.Figure()
        qq_fig.add_trace(
            go.Scatter(
                x=theoretical_q,
                y=ordered_returns,
                mode="markers",
                name="Observed Quantiles",
            )
        )
        line_min = min(theoretical_q.min(), ordered_returns.min())
        line_max = max(theoretical_q.max(), ordered_returns.max())
        qq_fig.add_trace(
            go.Scatter(
                x=[line_min, line_max],
                y=[line_min, line_max],
                mode="lines",
                name="45° Reference Line",
            )
        )
        qq_fig.update_layout(
            title=f"Q-Q Plot of Daily Returns: {selected_stock}",
            xaxis_title="Theoretical Normal Quantiles",
            yaxis_title="Ordered Sample Returns",
        )
        st.plotly_chart(qq_fig, use_container_width=True)

    st.subheader("Box Plot of Daily Returns")
    box_df = returns[valid_tickers].melt(var_name="Ticker", value_name="Daily Return")
    box_fig = px.box(
        box_df,
        x="Ticker",
        y="Daily Return",
        points=False,
        title="Daily Return Distributions by Stock",
    )
    box_fig.update_layout(xaxis_title="Ticker", yaxis_title="Daily Return")
    st.plotly_chart(box_fig, use_container_width=True)

with corr_tab:
    st.subheader("Correlation Heatmap")
    corr_matrix = returns[valid_tickers].corr()
    heatmap_fig = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Pairwise Correlation Matrix of Daily Returns",
    )
    heatmap_fig.update_layout(xaxis_title="Ticker", yaxis_title="Ticker")
    st.plotly_chart(heatmap_fig, use_container_width=True)

    st.subheader("Two-Stock Return Scatter Plot")
    scatter_col1, scatter_col2 = st.columns(2)
    scatter_stock_a = scatter_col1.selectbox(
        "Select Stock A",
        options=valid_tickers,
        index=0,
        key="scatter_stock_a",
    )
    scatter_stock_b_options = [ticker for ticker in valid_tickers if ticker != scatter_stock_a]
    scatter_stock_b = scatter_col2.selectbox(
        "Select Stock B",
        options=scatter_stock_b_options,
        index=0,
        key="scatter_stock_b",
    )

    scatter_fig = px.scatter(
        returns,
        x=scatter_stock_a,
        y=scatter_stock_b,
        title=f"Daily Returns Scatter Plot: {scatter_stock_a} vs {scatter_stock_b}",
        labels={scatter_stock_a: f"{scatter_stock_a} Daily Return", scatter_stock_b: f"{scatter_stock_b} Daily Return"},
    )
    st.plotly_chart(scatter_fig, use_container_width=True)

    st.subheader("Rolling Correlation")
    corr_col1, corr_col2, corr_col3 = st.columns([1, 1, 1])
    rolling_stock_a = corr_col1.selectbox(
        "Rolling correlation Stock A",
        options=valid_tickers,
        index=0,
        key="rolling_stock_a",
    )
    rolling_stock_b = corr_col2.selectbox(
        "Rolling correlation Stock B",
        options=[ticker for ticker in valid_tickers if ticker != rolling_stock_a],
        index=0,
        key="rolling_stock_b",
    )
    rolling_window = corr_col3.slider(
        "Window",
        min_value=20,
        max_value=180,
        value=60,
        step=10,
        key="rolling_corr_window",
    )

    rolling_corr = compute_rolling_corr(returns[rolling_stock_a], returns[rolling_stock_b], rolling_window)
    rolling_corr_fig = go.Figure()
    rolling_corr_fig.add_trace(
        go.Scatter(
            x=rolling_corr.index,
            y=rolling_corr,
            mode="lines",
            name="Rolling Correlation",
        )
    )
    rolling_corr_fig.update_layout(
        title=f"{rolling_window}-Day Rolling Correlation: {rolling_stock_a} vs {rolling_stock_b}",
        xaxis_title="Date",
        yaxis_title="Correlation",
        yaxis=dict(range=[-1, 1]),
    )
    st.plotly_chart(rolling_corr_fig, use_container_width=True)

    st.subheader("Two-Asset Portfolio Explorer")
    port_col1, port_col2 = st.columns(2)
    portfolio_stock_a = port_col1.selectbox(
        "Portfolio Stock A",
        options=valid_tickers,
        index=0,
        key="portfolio_stock_a",
    )
    portfolio_stock_b = port_col2.selectbox(
        "Portfolio Stock B",
        options=[ticker for ticker in valid_tickers if ticker != portfolio_stock_a],
        index=0,
        key="portfolio_stock_b",
    )

    weight_a_pct = st.slider(
        f"Weight on {portfolio_stock_a} (%)",
        min_value=0,
        max_value=100,
        value=50,
        step=1,
        key="weight_slider",
    )
    weight_a = weight_a_pct / 100
    weight_b = 1 - weight_a

    pair_returns = returns[[portfolio_stock_a, portfolio_stock_b]].dropna()
    curve_df, mean_annual, cov_annual = compute_two_asset_curve(pair_returns)

    current_return = weight_a * mean_annual[portfolio_stock_a] + weight_b * mean_annual[portfolio_stock_b]
    weight_vector = np.array([weight_a, weight_b])
    current_vol = float(np.sqrt(weight_vector @ cov_annual.values @ weight_vector.T))

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    metric_col1.metric(f"Weight: {portfolio_stock_a}", f"{weight_a_pct}%")
    metric_col2.metric(f"Weight: {portfolio_stock_b}", f"{100 - weight_a_pct}%")
    metric_col3.metric("Portfolio Annualized Return", format_pct(current_return))
    metric_col4.metric("Portfolio Annualized Volatility", format_pct(current_vol))

    curve_fig = go.Figure()
    curve_fig.add_trace(
        go.Scatter(
            x=curve_df["Weight on Stock A"] * 100,
            y=curve_df["Portfolio Annualized Volatility"],
            mode="lines",
            name="Portfolio Volatility Curve",
        )
    )
    curve_fig.add_trace(
        go.Scatter(
            x=[weight_a_pct],
            y=[current_vol],
            mode="markers",
            marker=dict(size=11),
            name="Current Weight",
        )
    )
    curve_fig.update_layout(
        title=f"Two-Asset Volatility Curve: {portfolio_stock_a} and {portfolio_stock_b}",
        xaxis_title=f"Weight on {portfolio_stock_a} (%)",
        yaxis_title="Portfolio Annualized Volatility",
        hovermode="x unified",
    )
    st.plotly_chart(curve_fig, use_container_width=True)

    st.info(
        "This curve demonstrates diversification: when two stocks are not perfectly correlated, combining them can create a portfolio "
        "with lower volatility than either stock on its own. The lower the correlation, the stronger this volatility reduction tends to be."
    )

with about_tab:
    st.subheader("What this app does")
    st.write(
        "This Streamlit application compares 2 to 5 stocks using adjusted close prices from Yahoo Finance. "
        "It provides price and return analysis, risk and distribution diagnostics, correlation tools, and a two-asset portfolio explorer."
    )

    st.subheader("Key assumptions")
    assumptions_df = pd.DataFrame(
        {
            "Item": [
                "Return type",
                "Annualized mean return",
                "Annualized volatility",
                "Benchmark",
                "Cumulative wealth",
                "Portfolio explorer",
            ],
            "Method": [
                "Simple arithmetic daily returns via pct_change()",
                "Mean daily return × 252",
                "Daily standard deviation × √252",
                "S&P 500 index (^GSPC)",
                "(1 + r).cumprod() starting from $10,000",
                "Uses annualized mean returns and annualized covariance matrix",
            ],
        }
    )
    st.dataframe(assumptions_df, use_container_width=True, hide_index=True)

    st.subheader("Data handling notes")
    st.write(
        "Invalid tickers are reported with a clear error message. Stocks with more than 5% missing values across the selected range are dropped with a warning. "
        "The final analysis uses the overlapping date range shared by the remaining valid stocks and the benchmark."
    )

    st.subheader("Selected universe summary")
    st.write(f"Current stocks in the analysis: **{', '.join(valid_tickers)}**")
    st.write(f"Benchmark used for comparison: **{BENCHMARK}**")
    st.write(f"Overlapping analysis window: **{prices.index.min().date()}** to **{prices.index.max().date()}**")

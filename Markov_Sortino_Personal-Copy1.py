
# ============================================
# IMPORT LIBRARIES
# ============================================

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
import cvxpy as cp
import yfinance as yf
import streamlit as st
import plotly.express as px


# ============================================
# ETF DEFINITIONS
# ============================================

etfs = {
    "iShares Core S&P 500 UCITS ETF USD (Acc)": "CSPX.L",
    "ABF Singapore Bond Index Fd": "A35.SI",
    "Vanguard FTSE All-World Ex-U.S. UCITS ETF USD Acc": "VXUS.L"
}

list_indices = list(etfs.keys())


# ============================================
# MODEL PARAMETERS
# ============================================

LOOKBACK = 12
GAMMA = 1.0
N_REGIMES = 2

# Allocation constraints:
# Total weights = 100%
# No short selling
# No individual maximum weight
# No individual minimum weight above 0%


# ============================================
# DOWNLOAD ETF DATA
# ============================================

etf_prices = {}

for asset_name, ticker in etfs.items():

    downloaded = yf.download(
        ticker,
        period="15y",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if downloaded.empty:
        st.error(f"Unable to download {ticker}")
        st.stop()

    close_prices = downloaded["Close"]

    if isinstance(close_prices, pd.DataFrame):
        close_prices = close_prices.iloc[:, 0]

    monthly_prices = close_prices.resample("ME").last()

    # Explicit ETF-to-column assignment
    etf_prices[asset_name] = monthly_prices


# Combine ETF prices
monthly = pd.DataFrame(etf_prices)

monthly = monthly.reindex(columns=list_indices)

# Forward-fill monthly prices
monthly = monthly.ffill()

# Calculate monthly returns
returns = monthly.pct_change(fill_method=None)

returns = returns.replace(
    [np.inf, -np.inf], np.nan
)

# Retain observations where at least one ETF exists
returns = returns.dropna(how="all")


# ============================================
# ETF DATA VERIFICATION
# ============================================

st.subheader("ETF Data Verification")

verification = pd.DataFrame({
    "Ticker": [
        etfs[name] for name in list_indices
    ],
    "Latest Monthly Price": [
        monthly[name].dropna().iloc[-1]
        if monthly[name].notna().any() else np.nan
        for name in list_indices
    ],
    "Latest Monthly Return": [
        returns[name].dropna().iloc[-1]
        if returns[name].notna().any() else np.nan
        for name in list_indices
    ],
    "Available Observations": [
        returns[name].count()
        for name in list_indices
    ]
}, index=list_indices)

st.dataframe(
    verification.style.format({
        "Latest Monthly Price": "{:.4f}",
        "Latest Monthly Return": "{:.2%}"
    })
)


# ============================================
# DOWNLOAD VIX AND SPX DATA
# ============================================

index_data = yf.download(
    ["^VIX", "^GSPC"],
    period="15y",
    interval="1d",
    auto_adjust=False,
    progress=False
)["Close"]

index_monthly = index_data.resample("ME").last()

index_monthly = index_monthly.rename(columns={
    "^VIX": "VIX",
    "^GSPC": "SPX"
})

vix_spx_df = pd.DataFrame(index=index_monthly.index)

# Calculate log returns
vix_spx_df["VIX_Returns"] = np.log(
    index_monthly["VIX"] /
    index_monthly["VIX"].shift(1)
)

vix_spx_df["SPX_Returns"] = np.log(
    index_monthly["SPX"] /
    index_monthly["SPX"].shift(1)
)

vix_spx_df = vix_spx_df.replace(
    [np.inf, -np.inf], np.nan
).dropna()


# ============================================
# COMBINE DATASETS
# ============================================

df = vix_spx_df.join(
    returns,
    how="inner"
)

df = df.replace(
    [np.inf, -np.inf], np.nan
)

# Only require valid market indicators
df = df.dropna(
    subset=["VIX_Returns", "SPX_Returns"]
)

if len(df) < 24:
    st.error("Insufficient historical data for HMM.")
    st.stop()

st.write("Total HMM observations:", len(df))


# ============================================
# HIDDEN MARKOV MODEL
# ============================================

scaler = StandardScaler()

features_scaled = scaler.fit_transform(
    df[["VIX_Returns", "SPX_Returns"]]
)

best_hmm = None
best_score = -np.inf

# Multiple initialisations for stability
for seed in range(10):

    model = GaussianHMM(
        n_components=N_REGIMES,
        covariance_type="diag",
        n_iter=1000,
        tol=1e-4,
        min_covar=1e-3,
        random_state=seed,
        init_params="stmc",
        params="stmc",
        transmat_prior=1.1,
        startprob_prior=1.1
    )

    try:

        model.fit(features_scaled)

        transition_matrix = model.transmat_

        if not np.all(np.isfinite(transition_matrix)):
            continue

        if np.any(transition_matrix < 0):
            continue

        if not np.allclose(
            transition_matrix.sum(axis=1),
            1.0,
            atol=1e-5
        ):
            continue

        score = model.score(features_scaled)

        if np.isfinite(score) and score > best_score:

            best_score = score
            best_hmm = model

    except (ValueError, FloatingPointError):
        continue


if best_hmm is None:

    st.error("HMM failed to produce a valid model.")
    st.stop()

hmm = best_hmm

trans_mat = hmm.transmat_


# ============================================
# FILTERED REGIME PROBABILITIES
# ============================================

def calculate_filtered_probabilities(model, X):

    log_emissions = model._compute_log_likelihood(X)

    probabilities = []

    posterior = None

    for i in range(len(X)):

        if posterior is None:
            prior = model.startprob_.copy()
        else:
            prior = posterior @ model.transmat_

        log_likelihood = log_emissions[i]

        likelihood = np.exp(
            log_likelihood - np.max(log_likelihood)
        )

        posterior = prior * likelihood

        total = posterior.sum()

        if total <= 0 or not np.isfinite(total):
            posterior = prior / prior.sum()
        else:
            posterior /= total

        probabilities.append(posterior.copy())

    return np.asarray(probabilities)


filtered_probabilities = calculate_filtered_probabilities(
    hmm,
    features_scaled
)

df["Regime"] = np.argmax(
    filtered_probabilities,
    axis=1
)

# Identify bull and bear regimes
regime_spx_returns = df.groupby("Regime")["SPX_Returns"].mean()

bull_regime = regime_spx_returns.idxmax()
bear_regime = regime_spx_returns.idxmin()


# ============================================
# SORTINO OPTIMIZATION
# ============================================

def optimize_sortino(
    historical_returns,
    gamma=GAMMA,
    target=0.0
):

    n = historical_returns.shape[1]

    w = cp.Variable(n)

    mu = historical_returns.mean().values

    portfolio_return = mu @ w

    historical_portfolio_returns = (
        historical_returns.values @ w
    )

    downside_returns = cp.pos(
        target - historical_portfolio_returns
    )

    downside_risk = (
        cp.norm(downside_returns, 2)
        / np.sqrt(len(historical_returns))
    )

    objective = cp.Maximize(
        portfolio_return - gamma * downside_risk
    )

    # NO INDIVIDUAL ETF WEIGHT CAPS
    constraints = [
        cp.sum(w) == 1,
        w >= 0
    ]

    problem = cp.Problem(
        objective,
        constraints
    )

    try:

        problem.solve(
            solver=cp.SCS,
            max_iters=20000,
            eps=1e-7
        )

        if (
            w.value is not None
            and problem.status in [
                cp.OPTIMAL,
                cp.OPTIMAL_INACCURATE
            ]
        ):

            result = np.maximum(w.value, 0)

            if result.sum() > 0:
                return result / result.sum()

    except cp.error.SolverError:
        pass

    # Equal-weight fallback
    return np.ones(n) / n


# ============================================
# ROLLING 12-MONTH OPTIMIZATION
# ============================================

optimized_weights = []
dates = []
portfolio_return_list = []

for i in range(LOOKBACK, len(df)):

    # Previous 12 months only
    training_data = df.iloc[i-LOOKBACK:i]

    asset_history = training_data[list_indices]

    # Only include ETFs with 12 valid returns
    available_assets = asset_history.columns[
        asset_history.notna().sum() >= LOOKBACK
    ]

    if len(available_assets) == 0:
        continue

    rolling_data = asset_history[
        available_assets
    ].dropna()

    if len(rolling_data) < LOOKBACK:
        continue

    # ========================================
    # BULL AND BEAR DATA
    # ========================================

    historical_regimes = training_data.loc[
        rolling_data.index, "Regime"
    ]

    bull_data = rolling_data.loc[
        historical_regimes == bull_regime
    ]

    bear_data = rolling_data.loc[
        historical_regimes == bear_regime
    ]

    # Bull optimization
    if len(bull_data) >= 3:
        weights_bull = optimize_sortino(bull_data)
    else:
        weights_bull = optimize_sortino(rolling_data)

    # Bear optimization
    if len(bear_data) >= 3:
        weights_bear = optimize_sortino(bear_data)
    else:
        weights_bear = optimize_sortino(rolling_data)

    # ========================================
    # REGIME PROBABILITIES
    # ========================================

    regime_probs = filtered_probabilities[i-1]

    bull_probability = regime_probs[bull_regime]
    bear_probability = regime_probs[bear_regime]

    final_weights = (
        bull_probability * weights_bull
        + bear_probability * weights_bear
    )

    final_weights /= final_weights.sum()

    # ========================================
    # EXPLICIT ETF WEIGHT MAPPING
    # ========================================

    weight_series = pd.Series(
        0.0,
        index=list_indices,
        dtype=float
    )

    for asset_name, asset_weight in zip(
        available_assets,
        final_weights
    ):

        weight_series.loc[asset_name] = asset_weight

    if not np.isclose(weight_series.sum(), 1.0):
        raise ValueError(
            "Portfolio weights do not sum to 100%"
        )

    # ========================================
    # APPLY WEIGHTS TO NEXT MONTH
    # ========================================

    current_date = df.index[i]

    next_returns = returns.loc[
        current_date, available_assets
    ]

    if next_returns.isna().any():
        continue

    portfolio_return = np.dot(
        final_weights,
        next_returns.values
    )

    optimized_weights.append(weight_series)

    dates.append(current_date)

    portfolio_return_list.append(portfolio_return)


# ============================================
# CREATE WEIGHTS DATAFRAME
# ============================================

if len(optimized_weights) == 0:

    st.error("No valid portfolio weights generated.")
    st.stop()

weights_df = pd.DataFrame(
    optimized_weights,
    index=dates
)

weights_df.index.name = "DATE"


# ============================================
# PORTFOLIO PERFORMANCE
# ============================================

portfolio_returns = pd.Series(
    portfolio_return_list,
    index=dates,
    name="Portfolio_Return"
)

comparative_returns = returns.reindex(
    portfolio_returns.index
).copy()

comparative_returns["Portfolio_Return"] = (
    portfolio_returns
)

# Cumulative returns
cumulative_returns = (
    1 + comparative_returns
).cumprod() - 1

# 12-month moving average returns
moving_avg_12_m_returns = (
    comparative_returns.rolling(
        window=12
    ).mean()
).dropna()


# ============================================
# STREAMLIT DASHBOARD
# ============================================

st.title("Personal Portfolio Optimization Dashboard")


# ============================================
# CURRENT PORTFOLIO WEIGHTS
# ============================================

st.subheader("Current Month Portfolio Weights")

current_weights = weights_df.iloc[-1]

fig_pie = px.pie(
    names=current_weights.index,
    values=current_weights.values,
    title="Portfolio Weights",
    hole=0.3
)

st.plotly_chart(
    fig_pie,
    use_container_width=True
)


# ============================================
# VERIFY PORTFOLIO MAPPING
# ============================================

st.subheader("Portfolio Allocation Verification")

allocation_check = pd.DataFrame({
    "ETF": list_indices,
    "Ticker": [
        etfs[name] for name in list_indices
    ],
    "Latest Weight": [
        current_weights[name]
        for name in list_indices
    ]
})

st.dataframe(
    allocation_check.style.format({
        "Latest Weight": "{:.2%}"
    })
)

st.write(
    "Total allocation:",
    f"{current_weights.sum():.2%}"
)


# ============================================
# CUMULATIVE RETURNS
# ============================================

st.subheader(
    "Cumulative Returns: Portfolio vs Assets"
)

st.line_chart(
    cumulative_returns,
    use_container_width=True
)


# ============================================
# 12-MONTH MOVING AVERAGE
# ============================================

st.subheader(
    "12-Month Moving Average Returns: Portfolio vs Assets"
)

st.line_chart(
    moving_avg_12_m_returns,
    use_container_width=True
)


# ============================================
# OPTIMIZATION DIAGNOSTICS
# ============================================

st.subheader("Latest Portfolio Allocations")

st.dataframe(
    weights_df.tail(12).style.format("{:.2%}")
)

st.subheader("Average Portfolio Allocation")

st.dataframe(
    weights_df.mean().to_frame(
        "Average Weight"
    ).style.format("{:.2%}")
)


# ============================================
# LATEST ASSET STATISTICS
# ============================================

st.subheader("Latest 12-Month Asset Statistics")

latest_training = df.iloc[-LOOKBACK:][list_indices]

latest_stats = pd.DataFrame({
    "Mean Monthly Return": latest_training.mean(),
    "Downside Deviation": (
        latest_training.clip(upper=0)
        .pow(2)
        .mean()
        .pow(0.5)
    ),
    "Observations": latest_training.count()
})

st.dataframe(
    latest_stats.style.format({
        "Mean Monthly Return": "{:.2%}",
        "Downside Deviation": "{:.2%}",
        "Observations": "{:.0f}"
    })
)


# ============================================
# MARKET REGIME INFORMATION
# ============================================

st.subheader("Market Regime Information")

st.write("Bull regime:", bull_regime)
st.write("Bear regime:", bear_regime)

regime_labels = [
    "Bull" if i == bull_regime else "Bear"
    for i in range(N_REGIMES)
]

st.write("Transition Probability Matrix")

st.dataframe(
    pd.DataFrame(
        trans_mat,
        index=regime_labels,
        columns=regime_labels
    )
)


# ============================================
# CURRENT REGIME PROBABILITIES
# ============================================

st.subheader("Current Market Regime Probabilities")

latest_probabilities = filtered_probabilities[-1]

st.write(
    f"Bull probability: "
    f"{latest_probabilities[bull_regime]:.2%}"
)

st.write(
    f"Bear probability: "
    f"{latest_probabilities[bear_regime]:.2%}"
)


# ============================================
# ETF ELIGIBILITY
# ============================================

st.subheader("ETF Eligibility")

for asset in list_indices:

    weight = current_weights[asset]

    if weight > 0:

        st.write(
            f"{asset}: Included ({weight:.2%})"
        )

    else:

        st.write(
            f"{asset}: Currently 0% allocated"
        )


# ============================================
# MODEL PARAMETERS
# ============================================

st.subheader("Model Parameters")

st.write("Rolling lookback:", LOOKBACK, "months")
st.write("Sortino penalty (gamma):", GAMMA)
st.write("Number of HMM regimes:", N_REGIMES)
st.write("Individual ETF maximum weight: None")
st.write("Individual ETF minimum weight: 0%")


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

tickers = list(etfs.values())
list_indices = list(etfs.keys())


# ============================================
# DOWNLOAD ETF DATA
# ============================================

data = yf.download(
    tickers,
    period="15y",
    interval="1d",
    auto_adjust=True,
    progress=False
)

monthly = data["Close"].resample("ME").last()

monthly = monthly.rename(columns={
    "CSPX.L": "iShares Core S&P 500 UCITS ETF USD (Acc)",
    "A35.SI": "ABF Singapore Bond Index Fd",
    "VXUS.L": "Vanguard FTSE All-World Ex-U.S. UCITS ETF USD Acc"
})

monthly = monthly.reindex(columns=list_indices)

# Calculate monthly returns
# IMPORTANT: Do not drop rows with missing VXUS data
returns = monthly.pct_change(fill_method=None)

returns = returns.replace(
    [np.inf, -np.inf], np.nan
)

# Only remove rows where ALL ETFs are unavailable
returns = returns.dropna(how="all")


# ============================================
# DOWNLOAD VIX AND SPX DATA
# ============================================

index_tickers = {
    "VIX": "^VIX",
    "SPX": "^GSPC"
}

index_data = yf.download(
    list(index_tickers.values()),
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

# Calculate log returns
vix_spx_df = pd.DataFrame(index=index_monthly.index)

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

# Keep all available ETF observations.
# Only require VIX and SPX data for HMM.

df = vix_spx_df.join(
    returns,
    how="inner"
)

df = df.replace(
    [np.inf, -np.inf], np.nan
)

# Drop rows only when market indicators are missing
df = df.dropna(
    subset=["VIX_Returns", "SPX_Returns"]
)

if len(df) < 24:
    st.error("Insufficient historical data for HMM.")
    st.stop()


# ============================================
# DATA AVAILABILITY CHECK
# ============================================

st.subheader("Historical Data Availability")

availability = pd.DataFrame({
    "Available Monthly Returns": returns.count(),
    "First Available Return": [
        returns[col].first_valid_index()
        for col in list_indices
    ],
    "Latest Available Return": [
        returns[col].last_valid_index()
        for col in list_indices
    ]
}, index=list_indices)

st.dataframe(availability)

st.write("Total HMM observations:", len(df))


# ============================================
# HIDDEN MARKOV MODEL
# ============================================

scaler = StandardScaler()

features_scaled = scaler.fit_transform(
    df[["VIX_Returns", "SPX_Returns"]]
)

n_regimes = 2

best_hmm = None
best_score = -np.inf

# Multiple initialisations
for seed in range(10):

    model = GaussianHMM(
        n_components=n_regimes,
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

    st.error(
        "HMM failed to produce a valid model. "
        "Check the input data."
    )

    st.stop()


hmm = best_hmm

# Predict market regimes
df["Regime"] = hmm.predict(features_scaled)

# Regime probabilities
regime_probabilities = hmm.predict_proba(features_scaled)

# Identify bull and bear regimes
regime_spx_returns = df.groupby("Regime")["SPX_Returns"].mean()

bull_regime = regime_spx_returns.idxmax()
bear_regime = regime_spx_returns.idxmin()

trans_mat = hmm.transmat_


# ============================================
# SORTINO OPTIMIZATION
# ============================================

def optimize_sortino(
    historical_returns,
    gamma=1.0,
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

    constraints = [
        cp.sum(w) == 1,
        w >= 0
    ]

    problem = cp.Problem(objective, constraints)

    try:

        problem.solve(
            solver=cp.SCS,
            max_iters=10000,
            eps=1e-6
        )

        if w.value is not None:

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

for i in range(12, len(df)):

    # Previous 12 months only
    training_data = df.iloc[i-12:i]

    asset_history = training_data[list_indices]

    # Only include ETFs with a complete 12-month
    # historical return window.
    available_assets = asset_history.columns[
        asset_history.notna().sum() >= 12
    ]

    # If no assets have sufficient history, skip
    if len(available_assets) == 0:
        continue

    rolling_data = asset_history[
        available_assets
    ].dropna()

    if len(rolling_data) < 12:
        continue

    # ========================================
    # BULL AND BEAR OPTIMIZATION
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

    # Bull portfolio
    if len(bull_data) >= 3:

        weights_bull = optimize_sortino(bull_data)

    else:

        weights_bull = optimize_sortino(rolling_data)

    # Bear portfolio
    if len(bear_data) >= 3:

        weights_bear = optimize_sortino(bear_data)

    else:

        weights_bear = optimize_sortino(rolling_data)

    # ========================================
    # REGIME PROBABILITIES
    # ========================================

    regime_probs = regime_probabilities[i-1]

    bull_probability = regime_probs[bull_regime]
    bear_probability = regime_probs[bear_regime]

    # Probability-weighted allocation
    final_weights = (
        bull_probability * weights_bull
        + bear_probability * weights_bear
    )

    final_weights = (
        final_weights / final_weights.sum()
    )

    # ========================================
    # ALIGN WEIGHTS WITH ALL THREE ETFs
    # ========================================

    weight_series = pd.Series(
        0.0,
        index=list_indices
    )

    weight_series.loc[available_assets] = final_weights

    # Current month return
    current_date = df.index[i]

    next_returns = returns.loc[
        current_date, available_assets
    ]

    # Do not calculate performance if an asset
    # receiving a positive weight has no return.
    if next_returns.isna().any():
        continue

    # Calculate portfolio return
    portfolio_return = np.dot(
        final_weights,
        next_returns.values
    )

    # Store results
    optimized_weights.append(weight_series)

    dates.append(current_date)

    portfolio_return_list.append(portfolio_return)


# ============================================
# CREATE WEIGHTS DATAFRAME
# ============================================

if len(optimized_weights) == 0:

    st.error(
        "No valid portfolio weights could be generated. "
        "Check ETF data availability."
    )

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

# Align comparative returns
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

# 12-month moving average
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
# MARKET REGIME INFORMATION
# ============================================

st.subheader("Market Regime Information")

st.write("Bull regime:", bull_regime)
st.write("Bear regime:", bear_regime)

st.write("Transition Probability Matrix:")

regime_labels = [
    "Bull" if i == bull_regime else "Bear"
    for i in range(2)
]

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

latest_probabilities = regime_probabilities[-1]

st.write(
    f"Bull probability: "
    f"{latest_probabilities[bull_regime]:.2%}"
)

st.write(
    f"Bear probability: "
    f"{latest_probabilities[bear_regime]:.2%}"
)


# ============================================
# CURRENT ASSET ELIGIBILITY
# ============================================

st.subheader("ETF Eligibility")

latest_weights = weights_df.iloc[-1]

for asset in list_indices:

    if latest_weights[asset] > 0:

        st.write(
            f" {asset}: Included "
            f"({latest_weights[asset]:.2%})"
        )

    else:

        st.write(
            f" {asset}: Not currently allocated"
        )

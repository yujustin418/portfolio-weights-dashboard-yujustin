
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
    auto_adjust=False,
    progress=False
)

monthly = data["Close"].resample("ME").last()

monthly = monthly.rename(columns={
    "CSPX.L": "iShares Core S&P 500 UCITS ETF USD (Acc)",
    "A35.SI": "ABF Singapore Bond Index Fd",
    "VXUS.L": "Vanguard FTSE All-World Ex-U.S. UCITS ETF USD Acc"
})

# Require all three ETFs for portfolio optimization
monthly = monthly.reindex(columns=list_indices)

# Calculate monthly returns
returns = monthly.pct_change(fill_method=None)

# Remove periods with missing asset prices
returns = returns.dropna(how="any")


# ============================================
# DOWNLOAD MARKET INDEX DATA
# ============================================

index_tickers = {
    "VIX": "^VIX",
    "SPX": "^GSPC"
}

index_data = yf.download(
    list(index_tickers.values()),
    period="15y",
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
    index_monthly["VIX"] / index_monthly["VIX"].shift(1)
)

vix_spx_df["SPX_Returns"] = np.log(
    index_monthly["SPX"] / index_monthly["SPX"].shift(1)
)

vix_spx_df = vix_spx_df.replace(
    [np.inf, -np.inf], np.nan
).dropna()


# ============================================
# COMBINE DATASETS
# ============================================

df = returns.join(
    vix_spx_df[["VIX_Returns", "SPX_Returns"]],
    how="inner"
)

df = df.replace(
    [np.inf, -np.inf], np.nan
).dropna()

if len(df) < 24:
    st.error("Insufficient historical data for HMM and rolling optimization.")
    st.stop()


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

# Multiple initialisations to improve stability
for seed in range(10):

    model = GaussianHMM(
        n_components=n_regimes,
        covariance_type="diag",
        n_iter=1000,
        tol=1e-4,
        min_covar=1e-3,
        random_state=seed,
        init_params="stmc",
        params="stmc"
    )

    try:
        model.fit(features_scaled)

        transition_matrix = model.transmat_

        # Validate transition probabilities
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

        if not np.all(np.isfinite(model.means_)):
            continue

        score = model.score(features_scaled)

        if np.isfinite(score) and score > best_score:
            best_score = score
            best_hmm = model

    except (ValueError, FloatingPointError):
        continue

if best_hmm is None:
    st.error(
        "HMM could not produce a valid model. "
        "Try adjusting the model parameters or checking the input data."
    )
    st.stop()

hmm = best_hmm

# Identify regimes
df["Regime"] = hmm.predict(features_scaled)

# Obtain smoothed regime probabilities
# Note: predict_proba uses the entire sample, including future observations.
# We use filtered probabilities below for portfolio decisions instead.
regime_probabilities = hmm.predict_proba(features_scaled)

# Identify bull and bear states using average SPX returns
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

    # Expected portfolio return
    portfolio_return = mu @ w

    # Historical portfolio returns
    historical_portfolio_returns = (
        historical_returns.values @ w
    )

    # Downside deviation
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
# FILTERED HMM PROBABILITIES
# ============================================

# Calculate probabilities using observations available
# up to each individual month, rather than future observations.

def calculate_filtered_probabilities(model, X):

    probabilities = []

    alpha = model.startprob_.copy()

    for observation in X:

        emission_logprob = model._compute_log_likelihood(
            observation.reshape(1, -1)
        )[0]

        # Numerical stabilization
        emission_logprob -= np.max(emission_logprob)

        emission_prob = np.exp(emission_logprob)

        alpha = (
            alpha @ model.transmat_
        ) * emission_prob

        total = alpha.sum()

        if total <= 0 or not np.isfinite(total):
            alpha = model.startprob_.copy()
        else:
            alpha /= total

        probabilities.append(alpha.copy())

    return np.asarray(probabilities)


filtered_probabilities = calculate_filtered_probabilities(
    hmm,
    features_scaled
)


# ============================================
# ROLLING 12-MONTH OPTIMIZATION
# ============================================

optimized_weights = []
dates = []

for i in range(12, len(df)):

    # Historical observations available up to previous month
    training_data = df.iloc[i-12:i]

    # Extract historical ETF returns
    rolling_data = training_data[list_indices].dropna()

    if len(rolling_data) < 6:
        continue

    # Separate observations by historical market regime
    bear_data = rolling_data.loc[
        training_data.loc[
            rolling_data.index, "Regime"
        ] == bear_regime
    ]

    bull_data = rolling_data.loc[
        training_data.loc[
            rolling_data.index, "Regime"
        ] == bull_regime
    ]

    # Optimize bull portfolio
    if len(bull_data) >= 3:
        weights_bull = optimize_sortino(bull_data)
    else:
        weights_bull = optimize_sortino(rolling_data)

    # Optimize bear portfolio
    if len(bear_data) >= 3:
        weights_bear = optimize_sortino(bear_data)
    else:
        weights_bear = optimize_sortino(rolling_data)

    # Current filtered regime probabilities
    regime_probs = filtered_probabilities[i-1]

    bull_probability = regime_probs[bull_regime]
    bear_probability = regime_probs[bear_regime]

    # Probability-weighted portfolio allocation
    final_weights = (
        bull_probability * weights_bull
        + bear_probability * weights_bear
    )

    final_weights /= final_weights.sum()

    weight_series = pd.Series(
        final_weights,
        index=list_indices
    )

    optimized_weights.append(weight_series)

    # Weights are calculated at the end of the previous month
    # and applied to the next month's returns.
    dates.append(df.index[i])


# ============================================
# CREATE WEIGHTS DATAFRAME
# ============================================

weights_df = pd.DataFrame(
    optimized_weights,
    index=dates
)

weights_df.index.name = "DATE"


# ============================================
# PORTFOLIO PERFORMANCE
# ============================================

# Align weights with the returns they are applied to
aligned_returns = returns.reindex(weights_df.index)

intermediary_portfolio_returns = (
    weights_df * aligned_returns
)

intermediary_portfolio_returns["Portfolio Return"] = (
    intermediary_portfolio_returns.sum(axis=1)
)

portfolio_returns = (
    intermediary_portfolio_returns["Portfolio Return"]
)

# Comparative asset returns
comparative_returns = aligned_returns.copy()

comparative_returns["Portfolio_Return"] = portfolio_returns

# Cumulative performance
cumulative_returns = (
    1 + comparative_returns
).cumprod() - 1

# 12-month rolling average monthly returns
moving_avg_12_m_returns = (
    comparative_returns.rolling(window=12).mean()
).dropna()


# ============================================
# STREAMLIT DASHBOARD
# ============================================

st.title("Personal Portfolio Optimization Dashboard")

# Current portfolio weights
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


# Cumulative returns
st.subheader("Cumulative Returns: Portfolio vs Assets")

st.line_chart(
    cumulative_returns,
    use_container_width=True
)


# 12-month moving average returns
st.subheader(
    "12-Month Moving Average Returns: Portfolio vs Assets"
)

st.line_chart(
    moving_avg_12_m_returns,
    use_container_width=True
)


# ============================================
# ADDITIONAL MODEL INFORMATION
# ============================================

st.subheader("Market Regime Information")

st.write("Bull regime:", bull_regime)
st.write("Bear regime:", bear_regime)

st.write("Transition Probability Matrix:")

st.dataframe(
    pd.DataFrame(
        trans_mat,
        index=["Bull" if i == bull_regime else "Bear" for i in range(2)],
        columns=["Bull" if i == bull_regime else "Bear" for i in range(2)]
    )
)

st.subheader("Current Market Regime Probabilities")

latest_probabilities = filtered_probabilities[-1]

st.write(
    f"Bull probability: {latest_probabilities[bull_regime]:.2%}"
)

st.write(
    f"Bear probability: {latest_probabilities[bear_regime]:.2%}"
)

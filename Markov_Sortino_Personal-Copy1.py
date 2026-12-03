## Import necessary libraries
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
import cvxpy as cp
import yfinance as yf
import matplotlib.pyplot as plt
import streamlit as st
import plotly.express as px

etfs = {
    "iShares Core S&P 500 UCITS ETF USD (Acc)": "CSPX.L",
    "ABF Singapore Bond Index Fd": "A35.SI",
    "Vanguard FTSE All-World Ex-U.S. UCITS ETF USD Acc": "VXUS.L"
}

tickers = list(etfs.values())

# ---------------------------------------
# ETFs
# ---------------------------------------

# Download data
data = yf.download(
    tickers,
    period="15y",
    auto_adjust=False,
    progress=False
)

# Get the actual closing prices
monthly = data["Close"].resample("ME").last()

# Rename columns
monthly = monthly.rename(columns={
    "CSPX.L": "iShares Core S&P 500 UCITS ETF USD (Acc)",
    "A35.SI": "ABF Singapore Bond Index Fd",
    "VXUS.L": "Vanguard FTSE All-World Ex-U.S. UCITS ETF USD Acc"
})

# Calculate monthly price returns
returns = monthly.pct_change().dropna()

# Define index tickers
index_tickers = {
    "VIX": "^VIX",
    "SPX": "^GSPC"
}

# Step 1: Download daily closes for all tickers
index_data = yf.download(list(index_tickers.values()), period="15y")['Close']

# Step 2: Resample to calendar month-end
index_monthly = index_data.resample('ME').last()

# Step 3: Rename columns to friendly names
index_monthly.columns = index_tickers.keys()

# Step 4: Calculate log returns
vix_spx_df = index_monthly.copy()
vix_spx_df['VIX_Returns'] = np.log(vix_spx_df['VIX'] / vix_spx_df['VIX'].shift(1))
vix_spx_df['SPX_Returns'] = np.log(vix_spx_df['SPX'] / vix_spx_df['SPX'].shift(1))

# Drop the first row which has NaN returns
vix_spx_df = vix_spx_df.dropna()

# Load dataset
df = returns
df = df.join(vix_spx_df[['VIX_Returns', 'SPX_Returns']], how='left')

# Drop initial periods where VIX and SPX returns are missing
df = df.dropna(subset=['VIX_Returns', 'SPX_Returns'])

list_indices=list(etfs.keys())

return_cols = [col for col in list_indices]

# Standardize VIX and SPX returns for use in Hidden Markov Model (HMM)
scaler = StandardScaler()
features_scaled = scaler.fit_transform(df[['VIX_Returns', 'SPX_Returns']])

# Fit Hidden Markov Model (HMM) with 2 regimes (bull & bear markets)
# 0 is bull and 1 is bear
n_regimes = 2
hmm = GaussianHMM(n_components=n_regimes, covariance_type="full", n_iter=1000)
hmm.fit(features_scaled)

# Predict market regime for each time period
df['Regime'] = hmm.predict(features_scaled)

# Extract transition probability matrix from the trained HMM
trans_mat = hmm.transmat_

# Function to compute downside risk (for Sortino ratio optimization)
def calculate_downside_risk(returns, target=0):
    """
    Computes the downside deviation, which measures risk based only on negative deviations.
    - `returns`: Portfolio returns.
    - `target`: Minimum acceptable return (default is 0).
    """
    downside_returns = cp.maximum(target - returns, 0)  # Only negative deviations
    count = np.prod(downside_returns.shape)  # Total number of observations
    downside_deviation = cp.norm(downside_returns, 2) / cp.sqrt(count)  # L2 norm
    return downside_deviation

# Function to optimize portfolio using Sortino ratio
def optimize_sortino(mu, Sigma, gamma=1.0, fundamentals=None):
    n = len(mu)
    w = cp.Variable(n)

    ret = mu.T @ w
    risk = calculate_downside_risk(ret)
    objective = cp.Maximize(ret - gamma * risk)

    constraints = [
        cp.sum(w) == 1,
        w >= 0
    ]

    prob = cp.Problem(cp.Maximize(ret - gamma*risk), constraints)
    prob.solve(solver=cp.SCS)
    return w.value if w.value is not None else np.zeros(n)

# Rolling 12-Month Optimization Process
optimized_weights = []
dates = []

for i in range(12, len(df)):  # Start after 12 months to ensure sufficient data
    end_date = df.index[i]  # Current end date for the rolling window
    start_date = df.index[i - 12]  # Start date (12 months prior)

    # Extract rolling 12-month returns data, removing any columns with missing values
    rolling_data = df.loc[start_date:end_date, return_cols].dropna(axis=1)

    # Ensure all assets have weights (missing assets get weight 0)
    available_assets = rolling_data.columns
    mu = rolling_data.mean().values  # Mean returns for available assets
    Sigma = rolling_data.cov().values  # Covariance matrix

    # Optimize portfolio separately for bear and bull regimes
    weights_bear = optimize_sortino(mu, Sigma) if len(available_assets) > 0 else np.zeros(len(available_assets))
    weights_bull = optimize_sortino(mu, Sigma) if len(available_assets) > 0 else np.zeros(len(available_assets))

    # Obtain regime probabilities for the current period
    regime_probs = hmm.predict_proba(features_scaled)[i]  

    # Compute final portfolio weights using a weighted sum based on regime probabilities
    final_weights = regime_probs[1] * weights_bear + regime_probs[0] * weights_bull

    # Store results
    weight_series = pd.Series(
        final_weights,
        index=available_assets,
        dtype=float
    ).reindex(return_cols, fill_value=0.0)
    optimized_weights.append(weight_series)
    dates.append(end_date)  # Append corresponding date

# Create final dataframe with optimized weights
weights_df = pd.DataFrame(optimized_weights, index=dates)
weights_df.index.name = "DATE"

intermediary_portfolio_returns = weights_df * returns.iloc[12-len(returns):-1]
intermediary_portfolio_returns = intermediary_portfolio_returns.dropna()

intermediary_portfolio_returns["Portfolio Return"] = intermediary_portfolio_returns.sum(axis=1)

portfolio_returns = intermediary_portfolio_returns["Portfolio Return"]

comparative_returns = returns.iloc[12:-1]
comparative_returns["Portfolio_Return"] = portfolio_returns
comparative_returns = comparative_returns / 100
cumulative_returns = (1 + comparative_returns).cumprod() - 1

moving_avg_12_m_returns = comparative_returns.rolling(window = 12).mean()
moving_avg_12_m_returns = moving_avg_12_m_returns.dropna()

# 1. Show final row of current month weights as a pie chart
st.subheader("Current Month Portfolio Weights")
current_weights = weights_df.iloc[-1]

fig_pie = px.pie(
    names=current_weights.index,
    values=current_weights.values,
    title="Portfolio Weights",
    hole=0.3  # donut style, set to 0 if you want full pie
)

st.plotly_chart(fig_pie, use_container_width=True)

# 2. Plot cumulative returns (line chart)
st.subheader("Cumulative Returns: Portfolio vs Assets")
st.line_chart(cumulative_returns, use_container_width=True)

# 3. Plot 12-month moving average returns (line chart)
st.subheader("12-Month Moving Average Returns: Portfolio vs Assets")
st.line_chart(moving_avg_12_m_returns, use_container_width=True)

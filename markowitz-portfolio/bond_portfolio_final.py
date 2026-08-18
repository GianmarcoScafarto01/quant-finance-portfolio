import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import minimize

tickers = ["TLT", "IEF", "LQD", "HYG"]
df = yf.download(tickers, start="2015-01-01", auto_adjust=True)["Close"]
df = df[tickers]
df = df.dropna()

print(df.shape)
print(df.head())

returns = df.pct_change().dropna()
print(returns.head())

price_ratio = df / df.shift(1)
log_returns = np.log(price_ratio).dropna()
print(log_returns.head())

mask = df["TLT"] > df["TLT"].mean()
filtered = df[mask]
print(filtered.head())

print(log_returns.describe())

log_returns.plot(kind="line")
plt.title("Bond ETF Log Returns Comparison")
plt.xlabel("Date")
plt.ylabel("Log Return")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

weights = np.array([0.3, 0.3, 0.2, 0.2])
portfolio_returns = log_returns.dot(weights)
print(portfolio_returns.head())

portfolio_volatility = portfolio_returns.std()
print(f"{portfolio_volatility}")

annual_volatility = portfolio_volatility * (252 ** 0.5)
print(f"{annual_volatility}")

cov_matrix = log_returns.cov() * 252
print(cov_matrix)

num_portfolios = 10000
risk_free_rate = 0.02
n_assets = len(df.columns)

all_weights = np.zeros((num_portfolios, n_assets))
er_arr = np.zeros(num_portfolios)
vol_arr = np.zeros(num_portfolios)
sr_arr = np.zeros(num_portfolios)

mu = log_returns.mean() * 252

for i in range(num_portfolios):
    weights = np.random.random(n_assets)
    weights /= np.sum(weights)
    all_weights[i, :] = weights

    er_arr[i] = np.sum(weights * mu)

    variance = np.dot(weights.T, np.dot(cov_matrix, weights))
    vol_arr[i] = np.sqrt(variance)

    sr_arr[i] = (er_arr[i] - risk_free_rate) / vol_arr[i]

max_sharpe_idx = sr_arr.argmax()
print("Optimal portfolio (Monte Carlo)")
print(f"Optimal weights: {all_weights[max_sharpe_idx]}")
print(f"Optimal expected return: {er_arr[max_sharpe_idx]}")
print(f"Optimal volatility: {vol_arr[max_sharpe_idx]}")
print(f"Optimal Sharpe ratio: {sr_arr[max_sharpe_idx]}")


def neg_sharpe_ratio(weights, mu, cov_matrix, risk_free_rate):
    ret = np.sum(weights * mu)
    vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return -(ret - risk_free_rate) / vol


constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1})
bounds = tuple((0, 1) for _ in range(n_assets))
init_guess = np.repeat(1 / n_assets, n_assets)

opt_result = minimize(
    neg_sharpe_ratio, init_guess, args=(mu, cov_matrix, risk_free_rate),
    method="SLSQP", bounds=bounds, constraints=constraints
)

opt_weights = opt_result.x
opt_return = np.sum(opt_weights * mu)
opt_volatility = np.sqrt(np.dot(opt_weights.T, np.dot(cov_matrix, opt_weights)))
opt_sharpe = -opt_result.fun

print("Optimal portfolio (scipy)")
print(f"Optimal weights: {opt_weights}")
print(f"Optimal expected return: {opt_return}")
print(f"Optimal volatility: {opt_volatility}")
print(f"Optimal Sharpe ratio: {opt_sharpe}")

plt.figure(figsize=(10, 6))
plt.scatter(vol_arr, er_arr, c=sr_arr, cmap="viridis", marker="o", s=10, alpha=0.3)
plt.colorbar(label="Sharpe Ratio")
plt.scatter(
    vol_arr[max_sharpe_idx], er_arr[max_sharpe_idx],
    color="red", marker="*", s=200, label="Monte Carlo Optimal"
)
plt.scatter(
    opt_volatility, opt_return,
    color="black", marker="X", s=200, label="Scipy Optimal"
)
plt.title("Efficient Frontier - Monte Carlo vs Scipy Optimization")
plt.xlabel("Annualized Volatility (Risk)")
plt.ylabel("Annualized Expected Return")
plt.legend(loc="upper left")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from arch import arch_model

ticker = "AAPL"
data = yf.download(ticker, start="2015-01-01", auto_adjust=True)['Close']
data = data.squeeze()
data = data.to_frame(name='close')
print(data.shape)
print(data.head())


data["return_1d"] = data["close"].pct_change()
data["momentum_5d"] = data["close"].pct_change(5)
data["momentum_20d"] = data["close"].pct_change(20)

data["sma_20"] = data["close"].rolling(20).mean()
data["dist_from_sma"] = (data["close"] - data["sma_20"]) / data["sma_20"]
data["volatility_20d"] = data["return_1d"].rolling(20).std()

features_cols = ["momentum_5d", "momentum_20d", "dist_from_sma", "volatility_20d", "volatility_garch"]

data["target"] = (data["close"].shift(-1) > data["close"]).astype(int)

# --- Train/test split (done BEFORE fitting GARCH, to avoid leakage) ---
# We split on the raw return series first so the GARCH model only ever
# sees information available up to the end of the training period.
returns = data["return_1d"].dropna()
split_idx_returns = int(len(returns) * 0.8)
train_returns = returns.iloc[:split_idx_returns] * 100

garch_model = arch_model(train_returns, vol='Garch', p=1, q=1)
garch_result = garch_model.fit(disp='off')
print(garch_result.params)

# In-sample conditional volatility for the training period
train_vol = garch_result.conditional_volatility / 100
train_vol.index = train_returns.index

# Out-of-sample volatility for the test period: recursive one-step-ahead
# variance update using the GARCH(1,1) recursion directly, with parameters
# estimated ONLY on the training set (never re-estimated on test data).
# sigma2_t = omega + alpha * resid_{t-1}^2 + beta * sigma2_{t-1}
# At each step we only use information available up to t-1, so this is
# a valid walk-forward forecast with no look-ahead leakage.
omega = garch_result.params["omega"]
alpha = garch_result.params["alpha[1]"]
beta = garch_result.params["beta[1]"]
mu = garch_result.params.get("mu", 0.0)

test_returns = returns.iloc[split_idx_returns:] * 100

last_resid2 = garch_result.resid.iloc[-1] ** 2
last_sigma2 = garch_result.conditional_volatility.iloc[-1] ** 2

forecasts = []
for ret in test_returns:
    sigma2_t = omega + alpha * last_resid2 + beta * last_sigma2
    forecasts.append(np.sqrt(sigma2_t) / 100)
    # update state using the just-observed return, ready for the next step
    resid_t = ret - mu
    last_resid2 = resid_t ** 2
    last_sigma2 = sigma2_t

test_vol = pd.Series(forecasts, index=test_returns.index)

data["volatility_garch"] = pd.concat([train_vol, test_vol])

data = data.dropna()

X = data[features_cols]
y = data["target"]

split_idx = int(len(data) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
dates_test = data.index[split_idx:]

print(f"Train: {X_train.index.min()} -> {X_train.index.max()}")
print(f"Test: {X_test.index.min()} -> {X_test.index.max()}")

model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


test_data = data.iloc[split_idx:].copy()
test_data["prediction"] = y_pred
test_data["strategy_return"] = test_data["prediction"].shift(1) * test_data["return_1d"]

test_data = test_data.dropna()
test_data["equity_strategy"] = (1 + test_data["strategy_return"]).cumprod()
test_data["equity_buyhold"] = (1 + test_data["return_1d"]).cumprod()


def sharpe_ratio(returns, risk_free_rate=0.02, periods_per_year=252):
    excess_return = returns.mean() * periods_per_year - risk_free_rate
    vol_annualized = returns.std() * np.sqrt(periods_per_year)
    return excess_return / vol_annualized


def max_drawdown(equity_curve):
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    return drawdown.min()


sharpe_strategy = sharpe_ratio(test_data["strategy_return"])
sharpe_buyhold = sharpe_ratio(test_data["return_1d"])
mdd_strategy = max_drawdown(test_data["equity_strategy"])
mdd_buyhold = max_drawdown(test_data["equity_buyhold"])

print("\nFeature importance in the model:")
for feat, imp in zip(features_cols, model.feature_importances_):
    print(f"{feat}: {imp:.4f}")

print("\n" + "=" * 55)
print(" STRATEGY vs BUY & HOLD")
print("=" * 55)

comparison = pd.DataFrame({
    "Strategy": ["ML Momentum", "Buy & Hold"],
    "Total Return": [
        test_data["equity_strategy"].iloc[-1] - 1,
        test_data["equity_buyhold"].iloc[-1] - 1
    ],
    "Sharpe Ratio": [sharpe_strategy, sharpe_buyhold],
    "Max Drawdown": [mdd_strategy, mdd_buyhold]
})

print(comparison.to_string(index=False))

plt.figure(figsize=(12, 6))
plt.plot(test_data.index, test_data["equity_strategy"], label="ML Momentum Strategy")
plt.plot(test_data.index, test_data["equity_buyhold"], label="Buy & Hold", linestyle="--")
plt.title(f"Equity Curve - {ticker}")
plt.xlabel("Date")
plt.ylabel("Invested 1$ growth")
plt.legend()
plt.tight_layout()
plt.savefig("equity_curve.png", dpi=150)
plt.show()

# ML-Based Momentum Strategy with GARCH Volatility — Step-by-Step Walkthrough

This project builds a next-day directional classifier for AAPL, combining
technical/momentum features with a GARCH(1,1) volatility estimate, and
backtests the resulting strategy against a buy-and-hold benchmark. Below is
the full reasoning behind every step, in the order it happens in the script.

## 1. Data acquisition

```python
data = yf.download(ticker, start="2015-01-01", auto_adjust=True)['Close']
```

**What**: daily adjusted close prices for AAPL from 2015-01-01 to the present
(~2,920 trading days).

**Why 2015 as a start date**: long enough to cover multiple market regimes
(the 2018 selloff, COVID crash and recovery, the 2022 rate-hike bear market)
so the model isn't trained on a single, narrow environment. `auto_adjust=True`
ensures splits and dividends are already baked into the price series, so
`pct_change()` later gives clean total-return-equivalent daily returns rather
than being distorted by, e.g., a stock split showing up as a fake -50% day.

**Why AAPL specifically**: high liquidity, a long uninterrupted trading
history, and no merger or delisting events that would break the price series
into disconnected segments. AAPL did have a 4-for-1 stock split in 2020, but
`auto_adjust=True` already accounts for that, so it shows up as a smooth
price series rather than a fake -75% day — a reasonable, clean first test
case before extending to a multi-asset universe.

## 2. Feature engineering

```python
data["return_1d"] = data["close"].pct_change()
data["momentum_5d"] = data["close"].pct_change(5)
data["momentum_20d"] = data["close"].pct_change(20)
data["sma_20"] = data["close"].rolling(20).mean()
data["dist_from_sma"] = (data["close"] - data["sma_20"]) / data["sma_20"]
data["volatility_20d"] = data["return_1d"].rolling(20).std()
```

Each feature captures a different, complementary aspect of price behavior:

- **`momentum_5d` / `momentum_20d`**: short and medium-term momentum. Using
  two horizons instead of one lets the model potentially distinguish
  short-lived bounces from more durable trends.
- **`dist_from_sma`**: a mean-reversion-flavored signal — how stretched the
  price currently is relative to its own recent average, normalized as a
  percentage so it's comparable across different price levels and time
  periods (an absolute distance in dollars wouldn't be, since AAPL's price
  itself has grown ~10x since 2015).
- **`volatility_20d`**: realized volatility over the last month, a standard
  and computationally cheap risk-regime proxy.

All of these are **backward-looking only** (rolling windows and percentage
changes computed strictly from past prices), which matters a lot for step 4.

## 3. GARCH volatility feature — and why it needs special handling

```python
returns = data["return_1d"].dropna()
split_idx_returns = int(len(returns) * 0.8)
train_returns = returns.iloc[:split_idx_returns] * 100

garch_model = arch_model(train_returns, vol='Garch', p=1, q=1)
garch_result = garch_model.fit(disp='off')
```

**Why GARCH at all, on top of `volatility_20d`**: a rolling standard deviation
treats every day in the window with equal weight and reacts slowly. GARCH(1,1)
instead models volatility as a weighted combination of the last shock and the
last volatility estimate, which typically adapts faster to a sudden change in
market conditions and better reflects the well-documented "volatility
clustering" property of financial returns (large moves tend to be followed by
large moves, of either sign).

**Why the return series is scaled by ×100**: `arch`'s optimizer works better
numerically on returns expressed in percentage-point units rather than raw
decimals (e.g. `1.5` instead of `0.015`) — this avoids convergence issues tied
to very small numbers, and is standard practice with this library.

**Why the GARCH model is fit only on `train_returns`, not the full series**:
this is the crux of the whole feature. `arch_model.fit()` estimates the
parameters (`omega`, `alpha`, `beta`) by maximum likelihood over whatever data
it's given. If it were fit on the full return series — as an earlier version
of this script did — the resulting parameters would be influenced by return
observations from what is supposed to be the "future" (the test period), even
though the day-by-day conditional volatility filter itself is recursive and
only looks backward in time at each step. In other words: the *values* look
backward, but the *parameters that generate them* would have seen forward.
Fitting exclusively on `train_returns` closes this gap entirely — the
parameters are estimated from information that would genuinely have been
available at the time.

```python
train_vol = garch_result.conditional_volatility / 100
train_vol.index = train_returns.index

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
    resid_t = ret - mu
    last_resid2 = resid_t ** 2
    last_sigma2 = sigma2_t

test_vol = pd.Series(forecasts, index=test_returns.index)
data["volatility_garch"] = pd.concat([train_vol, test_vol])
```

**Why the recursion is applied manually instead of using `arch`'s built-in
forecast API**: a plain call to `.forecast(horizon=1)` with fixed,
already-estimated parameters produces a forecast anchored at the end of the
fitted sample, not a rolling day-by-day series — `arch` *can* produce
multi-origin analytic forecasts if called with the right `start=` argument,
but implementing the GARCH(1,1) recursion by hand here keeps the logic
fully explicit and easy to verify line-by-line, rather than depending on the
correct usage of a more specialized part of the library's API. Either
approach, done correctly, produces the same walk-forward series (one
volatility estimate per test day, each informed by the actual return
observed the day before, but *never* by re-estimating the model on test
data):

```
sigma2_t = omega + alpha * resid_{t-1}^2 + beta * sigma2_{t-1}
```

using the train-only-estimated `omega`, `alpha`, `beta`, updated with each new
realized test-set return as it "arrives." This is the standard definition of
an out-of-sample one-step-ahead GARCH forecast, and it's the only approach
here that is both walk-forward-correct and doesn't require the (much more
expensive) alternative of refitting the whole model every single day.

**Verification performed**: I checked, with actual numbers from a full run,
that the model's train/test split boundary and the GARCH-only train/test
boundary don't fall at exactly the same date (because the final feature
matrix loses ~20 extra rows at the start from the rolling-window features,
shifting its effective start date later than the raw return series'). I
confirmed numerically that this shift always works in the *safe* direction:
the ML test set never ends up containing any of the in-sample
(potentially-leaked) GARCH values — only walk-forward, leak-free ones.

**Result and interpretation**:

| Param | Value |
|---|---|
| mu | 0.1652 |
| omega | 0.1440 |
| alpha[1] | 0.1077 |
| beta[1] | 0.8473 |

`alpha + beta ≈ 0.955`, close to 1, which indicates strong volatility
persistence — shocks to volatility decay slowly. This is consistent with
well-established stylized facts about equity return volatility, and lines up
with a separate, standalone GARCH analysis on a different sample that found
beta ≈ 0.856 — the same qualitative pattern, different exact number, as
expected given a different fitting window.

## 4. Target definition

```python
data["target"] = (data["close"].shift(-1) > data["close"]).astype(int)
```

**What**: 1 if tomorrow's close is higher than today's, else 0. This frames
the problem as pure direction prediction rather than magnitude prediction,
which is both simpler to model and more directly tied to what a long/flat
trading rule needs to know.

**Why `shift(-1)` specifically**: it pulls tomorrow's price back onto today's
row, so that on row *t* we have both today's features (all backward-looking,
as established in step 2) and tomorrow's outcome as the label. This is what
makes it a legitimate supervised learning setup rather than an accidental
leak — the label uses a value from the future, but only as the *target to
predict*, never as an input feature.

## 5. Train/test split

```python
data = data.dropna()
X = data[features_cols]
y = data["target"]

split_idx = int(len(data) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
```

**Why a chronological split rather than a random one**: with time series
data, a random train/test split would let the model "peek" at data adjacent
in time to test observations (e.g., training on day 1000 and day 1002 while
testing on day 1001), inflating apparent accuracy in a way that wouldn't
generalize to genuinely new, future data. A single chronological cutoff — the
first 80% of dates for training, the last 20% for testing — mimics how the
strategy would actually be used in practice: trained on the past, evaluated
on data that came strictly afterward.

**Result**: train period 2015-02-02 → 2024-04-23, test period
2024-04-24 → 2026-08-18.

## 6. Model choice

```python
model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
```

**Why Random Forest**: it handles non-linear feature interactions without
requiring explicit feature engineering for them, is relatively robust to the
noisy, low-signal-to-noise nature of daily financial returns, and — unlike a
single decision tree — averages over many trees to reduce variance.

**Why `max_depth=5`**: financial return data is famously close to a random
walk at the daily frequency; a very deep tree (or unconstrained depth) would
likely memorize noise in the training set rather than learning a genuine,
generalizable pattern. Capping depth at 5 is a deliberate regularization
choice to reduce overfitting risk, at some cost to training-set fit.

## 7. Evaluation on the test set

**Result**:

| Metric | Value |
|---|---|
| Accuracy | 0.559 |
| Recall, class 0 (down day) | 0.20 |
| Recall, class 1 (up day) | 0.84 |

**Interpretation**: accuracy alone (55.9%) looks like a modest edge over a
coin flip, but the class-level breakdown tells a more specific story: the
model catches 84% of up-days but only 20% of down-days. This is a strong
directional bias rather than balanced predictive skill, and it's not an
accident — AAPL trended upward over most of the sample period, so a model
that leans toward predicting "up" will look reasonably accurate on aggregate
even if it isn't distinguishing much beyond that prior. This is important to
flag honestly rather than only reporting the headline accuracy number.

## 8. Feature importance

**Result**: all five features contribute roughly evenly (18-22% each), with
`momentum_20d` (21.5%) and `dist_from_sma` (21.3%) marginally ahead of the
rest, and `volatility_garch` (19.7%) essentially on par with `volatility_20d`
(19.1%).

**Interpretation**: no single feature dominates, which is a fairly typical
outcome for Random Forest on this kind of tabular financial data — it
suggests the model is using a genuine combination of signals rather than
collapsing onto one dominant rule. It also means the more expensive GARCH
feature is not clearly outperforming the much simpler rolling `volatility_20d`
in terms of the model's reliance on it — worth investigating further with an
ablation (train the same model without `volatility_garch` and compare test
PR-AUC/accuracy) before concluding it earns its computational cost.

## 9. Backtesting the strategy

```python
test_data["prediction"] = y_pred
test_data["strategy_return"] = test_data["prediction"].shift(1) * test_data["return_1d"]
```

**Why the `shift(1)` here specifically, and why it's correct rather than a
leak**: `prediction[t]` was generated using features known as of the end of
day *t*, predicting whether day *t+1* closes higher. `test_data["return_1d"]`
on row *t+1* is the return realized *during* day *t+1*. To correctly align
"yesterday's prediction" with "today's realized return," the prediction
series is shifted forward by one day before multiplying — so that row *t+1*
of `strategy_return` uses `prediction[t] * return_1d[t+1]`, i.e. a decision
made with only information available before day *t+1* began, applied to the
return that actually happened on day *t+1*. Getting this shift direction
wrong (or omitting it) is one of the most common backtesting mistakes in
practice, so it's worth spelling out explicitly rather than treating it as
obvious.

## 10. Performance metrics

```python
def sharpe_ratio(returns, risk_free_rate=0.02, periods_per_year=252):
    excess_return = returns.mean() * periods_per_year - risk_free_rate
    vol_annualized = returns.std() * np.sqrt(periods_per_year)
    return excess_return / vol_annualized

def max_drawdown(equity_curve):
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    return drawdown.min()
```

**Sharpe ratio**: annualizes the mean daily return (×252 trading days) and
volatility (×√252, since variance scales linearly with time under an i.i.d.
assumption, so standard deviation scales with the square root of time), nets
out a 2% risk-free rate, then expresses reward per unit of risk taken.

**Max drawdown**: tracks the running peak of the equity curve and measures
the worst peak-to-trough decline as a percentage — a standard measure of the
worst-case pain an investor would have experienced holding the strategy.

**Result**:

| Strategy | Total Return | Sharpe | Max Drawdown |
|---|---|---|---|
| ML Momentum | 90.55% | 1.124 | -31.5% |
| Buy & Hold | 85.43% | 1.011 | -33.4% |

## 11. Reading the equity curve

**Interpretation**: the strategy modestly beats buy-and-hold on both total
return and Sharpe by the end of the test period, and has a very slightly
smaller max drawdown. But looking at the equity curve shape rather than just
the endpoint numbers is important: the ML strategy visibly *underperforms*
buy-and-hold for an extended stretch between roughly April and June 2025,
where it stays flat or declines while the benchmark recovers — likely a
period where the model's "up" bias led it to miss a run of down-days. The
final edge comes almost entirely from strong relative performance after that
period, not from consistent outperformance throughout. This nuance would be
lost by reporting only the summary table, and it tempers how much confidence
to place in the strategy's edge being a stable, repeatable one rather than
partly a product of this specific sample window.

## Known limitations

- No transaction costs or slippage modeled — with a strategy that can flip
  position daily, this could meaningfully erode the apparent edge.
- Single ticker, single train/test split — no walk-forward validation with
  periodic retraining, and no robustness check across other assets.
- The "up" bias identified in step 7 suggests a useful next experiment would
  be comparing this model against a naive "always predict up" baseline, to
  isolate how much of the apparent edge is genuine signal versus directional
  prior.

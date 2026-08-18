# Bond ETF Portfolio Optimization — Step-by-Step Walkthrough

This project runs a classic Markowitz mean-variance analysis on a 4-asset
bond ETF portfolio: computing returns and covariance, simulating random
portfolios to visualize the risk/return tradeoff, and finding the
maximum-Sharpe portfolio both via brute-force simulation and via an exact
numerical solver, to compare the two approaches directly.

## 1. Data acquisition

```python
tickers = ["TLT", "IEF", "LQD", "HYG"]
df = yf.download(tickers, start="2015-01-01", auto_adjust=True)["Close"]
```

**What**: daily adjusted close prices for four bond ETFs from 2015 to the
present.

**Why these four assets specifically**: they were chosen to span two
different risk dimensions relevant to fixed income, rather than being
interchangeable variations of the same bet:
- **Duration risk** — `TLT` (20+ year Treasuries, long duration, highly
  rate-sensitive) versus `IEF` (7-10 year Treasuries, shorter duration, less
  rate-sensitive).
- **Credit risk** — `LQD` (investment-grade corporate bonds) versus `HYG`
  (high-yield/junk corporate bonds).

Having assets that differ along genuinely distinct risk factors is what makes
a diversification/optimization exercise meaningful — four near-identical bond
funds would produce an uninteresting, nearly degenerate covariance structure.

**Why real historical data instead of a handful of manually typed price
rows**: an earlier version of this project used 5 rows of illustrative
sample data. A Monte Carlo simulation built on a covariance matrix estimated
from only 4 daily returns is not measuring anything statistically meaningful
— the whole exercise (both the simulation and the optimizer) only makes sense
with a long enough history to estimate return and covariance reasonably well.

## 2. Computing returns

```python
returns = df.pct_change().dropna()

price_ratio = df / df.shift(1)
log_returns = np.log(price_ratio).dropna()
```

**Why both simple and log returns are computed**: simple returns
(`pct_change()`) are what you'd actually realize in dollar terms and are
easiest to interpret directly. Log returns are used for the rest of the
analysis (covariance, simulation, optimization) because they're
time-additive — the log return over two days is exactly the sum of the two
daily log returns, which is not true of simple returns. This additivity is
what makes annualizing by simply multiplying the daily mean by 252 (and
scaling volatility by √252) a clean, internally consistent operation later
on.

## 3. A quick exploratory filter

```python
mask = df["TLT"] > df["TLT"].mean()
filtered = df[mask]
```

**What/why**: a simple sanity-check example of boolean masking — isolating
the days where TLT trades above its own historical average price — mainly
useful here as a quick way to eyeball a subset of the data (e.g. to spot-check
dates or price levels) rather than being part of the core optimization logic.

## 4. Descriptive statistics and a first look at the return series

```python
print(log_returns.describe())
log_returns.plot(kind="line")
```

**Result** (summary statistics across the full sample):

| Ticker | Mean (daily) | Std (daily) | Min | Max |
|---|---|---|---|---|
| TLT | -0.000042 | 0.009321 | -0.0690 | 0.0725 |
| IEF | 0.000043 | 0.004129 | -0.0254 | 0.0261 |
| LQD | 0.000097 | 0.005240 | -0.0513 | 0.0713 |
| HYG | 0.000171 | 0.005127 | -0.0565 | 0.0634 |

**Interpretation, reading the plot**: the log-return time series shows a
sharp, simultaneous volatility spike across all four assets in March 2020 —
the COVID crash — which is expected given all four are dollar-denominated
fixed income instruments reacting to the same systemic liquidity shock. TLT
is visibly the most persistently volatile of the four throughout the whole
sample, consistent with it having the longest duration and therefore the
highest sensitivity to interest rate moves. Note already at this stage that
**TLT's mean daily return is negative** — small in magnitude, but this
single fact turns out to matter a great deal in step 7.

## 5. A single example portfolio, before the full simulation

```python
weights = np.array([0.3, 0.3, 0.2, 0.2])
portfolio_returns = log_returns.dot(weights)
portfolio_volatility = portfolio_returns.std()
annual_volatility = portfolio_volatility * (252 ** 0.5)

cov_matrix = log_returns.cov() * 252
```

**Why compute one arbitrary-weight portfolio manually before the Monte Carlo
loop**: this is a smaller, easier-to-verify sanity check — with only 4 fixed
weights, the resulting daily/annualized volatility numbers are simple enough
to eyeball for plausibility before trusting the same formulas inside a
10,000-iteration loop. `log_returns.dot(weights)` computes a portfolio log
return series as the weighted sum of the individual asset log returns for
each day — a standard, small-returns approximation of true portfolio
compounding, accurate for daily horizons.

**Why annualize the covariance matrix by ×252 rather than the volatility
directly at this point**: the covariance matrix (not just each asset's own
variance) is what's needed for the full portfolio variance formula in the
next step, `w^T Σ w`, so it's computed once, annualized, and reused for every
simulated portfolio rather than recomputed per iteration.

**Result**: this example (equal-ish 30/30/20/20 weighting) produces a daily
portfolio volatility of ~0.50%, or ~8.0% annualized — a reasonable,
plausible number for a diversified bond portfolio, confirming the mechanics
work before scaling up to the full simulation.

## 6. Monte Carlo simulation over random portfolios

```python
num_portfolios = 10000
for i in range(num_portfolios):
    weights = np.random.random(n_assets)
    weights /= np.sum(weights)
    ...
    variance = np.dot(weights.T, np.dot(cov_matrix, weights))
    vol_arr[i] = np.sqrt(variance)
    sr_arr[i] = (er_arr[i] - risk_free_rate) / vol_arr[i]
```

**What this does**: generates 10,000 random long-only portfolios (each
asset's weight between 0 and effectively 1, all weights summing to 1 via the
normalization step), and for each one computes annualized expected return
(`weights · mu`), annualized volatility (`sqrt(w^T Σ w)`), and Sharpe ratio.

**A bug fixed here**: the initial version of this calculation omitted the
square root — `vol_arr[i] = np.dot(weights.T, np.dot(weights, cov_matrix))`
computed the portfolio *variance* correctly (the matrix algebra happens to
work out despite the slightly unusual argument order, because the covariance
matrix is symmetric), but then used that variance directly as if it were
volatility. I verified this numerically on a small test matrix: the buggy
output matched the variance exactly, while the true annualized volatility was
roughly 6x larger. This mattered in two ways — it mislabeled the chart's
x-axis (plotting variance while calling it volatility), and it distorted
every Sharpe ratio in the simulation, since dividing by variance instead of
standard deviation systematically biases the "best Sharpe" search toward
artificially low-variance portfolios. I also added the risk-free rate
subtraction in the Sharpe numerator, which the original omitted.

**Why weights are generated as `np.random.random(n)` normalized to sum to
1**, rather than some more sophisticated sampling scheme: this is the
simplest possible way to sample the space of long-only, fully-invested
portfolios, and it's a completely standard, textbook approach for visualizing
an efficient frontier. It has a real limitation, covered in step 8.

## 7. Reading the simulated frontier

**Result**: plotting `vol_arr` against `er_arr`, colored by Sharpe ratio,
produces a cloud shaped like a downward slope from upper-left (low risk, high
return) to lower-right (high risk, low return) — the *opposite* orientation
from the classic "bullet"-shaped efficient frontier taught in textbooks.

**Interpretation**: this shape is a direct, correct consequence of the return
data itself, not an artifact of the simulation. Recall from step 4 that TLT —
the single most volatile of the four assets — also had the **lowest** (in
fact negative) mean return over this sample, most likely reflecting the
broader interest-rate-hiking environment across the period, which is
historically unfavorable for long-duration Treasuries. Since more TLT in a
portfolio means simultaneously *more* risk and *less* return, any portfolio
that leans heavily on TLT sits in the bottom-right of the cloud, while
portfolios that avoid it sit in the top-left — hence the inverted-looking
slope.

Individual, standalone annualized Sharpe ratios make this explicit:

| Asset | Ann. Return | Ann. Volatility | Sharpe |
|---|---|---|---|
| TLT | -1.06% | 14.80% | -0.207 |
| IEF | 1.08% | 6.55% | -0.140 |
| LQD | 2.44% | 8.32% | 0.053 |
| **HYG** | **4.31%** | **8.14%** | **0.284** |

HYG dominates on a standalone risk-adjusted basis over this specific sample.

## 8. Comparing the simulation against an exact numerical optimum

```python
def neg_sharpe_ratio(weights, mu, cov_matrix, risk_free_rate):
    ret = np.sum(weights * mu)
    vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return -(ret - risk_free_rate) / vol

opt_result = minimize(
    neg_sharpe_ratio, init_guess, args=(mu, cov_matrix, risk_free_rate),
    method="SLSQP", bounds=bounds, constraints=constraints
)
```

**Why add an exact solver on top of the Monte Carlo simulation**: because
HYG dominates so clearly on a standalone basis (step 7), the *true* long-only
optimum should sit very close to 100% HYG. This raises a natural question:
does the 10,000-draw random simulation actually find that optimum, or only
approximate it? `scipy.optimize.minimize` (SLSQP, a gradient-based
constrained solver) is used to find the exact answer, minimizing the negative
Sharpe ratio subject to weights summing to 1 and each weight bounded between
0 and 1 (replicating the same long-only, fully-invested constraints as the
Monte Carlo simulation).

**Result** (two separate actual runs, since `np.random.random` isn't seeded
here and the outcome varies run to run):

| Method | Weights (TLT / IEF / LQD / HYG) | Sharpe |
|---|---|---|
| Monte Carlo, run 1 | 1.96% / 4.00% / 16.79% / 77.26% | 0.242 |
| Monte Carlo, run 2 | 1.40% / 0.02% / 2.73% / 95.85% | 0.274 |
| scipy SLSQP (exact) | 0% / 0% / 0% / 100% | 0.282 |

**Interpretation**: the Monte Carlo simulation gets *closer* to the true
optimum in run 2 than in run 1 — run 1 still allocates almost 17% to LQD and
4% to IEF, meaningfully far from the true concentrated solution, while run 2
gets much nearer to pure HYG. Neither run reaches it exactly, and which one
you'd get from any single execution is essentially down to luck. This
variability is not random bad luck in a "bug" sense or evidence of an error
in the code — it's a structural property of the sampling method itself.
Generating `n` uniform random numbers and normalizing them to sum to 1
samples close to *uniformly across the interior* of the portfolio simplex,
which systematically **undersamples the corners** of that simplex — i.e.
portfolios concentrated almost entirely in a single asset. A draw close to
`[0, 0, 0, 1]` is a low-probability event under this scheme no matter how
many draws are taken, which is exactly the region where the true optimum
happens to live in this dataset — so the *quality* of the Monte Carlo
"optimal" portfolio you get is itself somewhat random, run to run, which is
a meaningful weakness in its own right, separate from how close any single
run happens to land.

**Takeaway**: naive Monte Carlo simulation is a good tool for *visualizing*
the shape of the risk/return tradeoff across many possible portfolios, but
should not be trusted as a precise optimizer when the actual best allocation
is what's needed — a constrained numerical solver is the right tool for that,
and the two are complementary rather than redundant in this project.

## Known limitations

- Historical mean returns are a notoriously noisy estimator of *future*
  expected returns (the "estimation error" problem well documented in
  portfolio theory, e.g. Michaud 1989's "error maximization" critique of
  mean-variance optimization). The 100% HYG allocation is optimal
  *in-sample*, but a real investor blindly following it would be taking a
  large, concentrated bet on one asset's credit risk based on a single
  historical window — the framework doesn't distinguish genuine skill from
  sample-specific noise.
- No transaction costs, rebalancing frequency, or constraints beyond the
  long-only bound (e.g. no minimum diversification requirement) are modeled.
- Only four assets, all fixed income — a real allocation exercise would
  typically span a broader opportunity set (equities, other currencies,
  inflation-linked bonds) and likely apply additional risk constraints
  precisely to avoid the kind of single-asset concentration found here.

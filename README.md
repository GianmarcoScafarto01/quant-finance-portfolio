# Quant Finance Portfolio

Three self-contained projects built while studying quantitative finance and
data science, each pairing a practical implementation with a detailed
step-by-step README explaining the reasoning behind every design choice, not
just what the code does.

## Projects

### [`momentum-strategy/`](./momentum-strategy)
A next-day directional classifier for AAPL combining momentum/technical
features with a GARCH(1,1) volatility estimate, fed into a Random Forest and
backtested against buy-and-hold. Covers a real look-ahead-bias fix in the
GARCH feature (fitting parameters on the full sample vs. train-only), a
manual walk-forward volatility recursion, and an honest read of the model's
directional bias in the results.

**Stack**: `pandas`, `scikit-learn`, `arch`, `yfinance`

### [`markowitz-portfolio/`](./markowitz-portfolio)
Mean-variance optimization on a 4-asset bond ETF portfolio (TLT, IEF, LQD,
HYG), comparing a brute-force Monte Carlo simulation against an exact
`scipy.optimize` solver for the maximum-Sharpe portfolio. Covers a variance-
vs-volatility bug in the simulation, and a structural limitation of naive
Monte Carlo sampling (it systematically undersamples concentrated, corner
portfolios) demonstrated by direct comparison against the exact optimum.

**Stack**: `pandas`, `numpy`, `scipy`, `yfinance`

### [`fraud-detection/`](./fraud-detection)
Imbalanced binary classification on the Kaggle Credit Card Fraud dataset,
comparing Logistic Regression, Random Forest, Gradient Boosting, and XGBoost
(baseline and tuned via `RandomizedSearchCV`). Covers custom estimator
subclasses that recompute class-imbalance weighting per cross-validation
fold instead of once globally, and a real finding where hyperparameter
tuning improved cross-validation PR-AUC but did not carry over to the held-
out test set.

**Stack**: `pandas`, `scikit-learn`, `xgboost`

## Common thread

Each project's README documents not just the final result but the process:
the design decision behind each step, at least one real bug or methodological
issue found and fixed along the way, and an honest interpretation of the
results — including where the model's performance is weaker or more
ambiguous than a summary metric alone would suggest.

## Setup

Each project folder can be run independently. Typical dependencies:

```
pip install pandas numpy scikit-learn xgboost yfinance arch scipy matplotlib seaborn
```

The fraud detection project additionally requires the Kaggle Credit Card
Fraud dataset (`creditcard.csv`) placed at `fraud-detection/data/creditcard.csv`
— not included in this repository due to its size; available at
[kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

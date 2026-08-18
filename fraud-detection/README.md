# Credit Card Fraud Detection — Step-by-Step Walkthrough

This project builds and compares four classifier families for detecting
fraudulent credit card transactions under severe class imbalance, tunes the
best-performing family via randomized hyperparameter search, and evaluates
all of them consistently on a held-out test set.

## 1. Data loading and class imbalance check

```python
df = pd.read_csv(DATA_PATH)
print(df["Class"].value_counts())
print(df["Class"].value_counts(normalize=True))
```

**What**: the Kaggle Credit Card Fraud Detection dataset — 30 anonymized PCA
features (`V1`-`V28`), plus `Amount` and `Time`, and a binary `Class` label
(1 = fraud).

**Why check the class distribution explicitly, first**: this dataset is
famously imbalanced (fraud is roughly 0.17% of transactions), and that single
fact drives essentially every downstream modeling choice in this script — the
choice of evaluation metric (step 3), the choice of `class_weight`/
`sample_weight`/`scale_pos_weight` per model (step 5), and the decision to
optimize hyperparameter search on PR-AUC rather than accuracy or ROC-AUC
(step 7). Printing it upfront makes that imbalance visible and explicit
rather than an assumption baked silently into later code.

## 2. Train/test split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
```

**Why `stratify=y` specifically**: with a class this imbalanced, a plain
random split risks producing a test set with too few (or, in bad luck, zero)
fraud cases to evaluate meaningfully. `stratify=y` forces the train and test
sets to preserve the same ~0.17% fraud ratio as the full dataset, so the test
set remains a fair, representative sample to evaluate against.

## 3. Handling missing values (defensively)

```python
if X_train.isnull().sum().sum() > 0:
    imputer = SimpleImputer(strategy='median')
    X_train = pd.DataFrame(
        imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test = pd.DataFrame(
        imputer.transform(X_test), columns=X_test.columns, index=X_test.index
    )
else:
    print("No missing values")
```

**Why this branch exists even though this specific dataset has no missing
values**: it's defensive coding for reusability — if this pipeline were
pointed at a different, messier dataset, it would handle missingness
correctly without further changes.

**Why the imputer is fit only on `X_train` and only `.transform()`-ed (not
re-fit) on `X_test`**: fitting the imputer on the full dataset (including
test rows) would let the median used to fill training-set gaps be influenced
by test-set values — a subtle form of information leakage from test into
train, even though it doesn't involve the target variable directly. Fitting
strictly on the training data and only transforming the test data with those
already-learned statistics keeps the test set genuinely held out.

**Why the index is explicitly preserved** (`index=X_train.index`): rebuilding
a DataFrame from a NumPy array (which is what `imputer.fit_transform()`
returns) without specifying the index resets it to a default `0..n` range.
Since `y_train`/`y_test` retain their original, non-contiguous index from
`train_test_split`, this wouldn't break the model-fitting calls later in the
script (scikit-learn estimators match X and y positionally, not by index),
but it would silently break any future code that joins or filters `X` and
`y` by index — so the index is carried over explicitly, as a matter of
defensive correctness even though the current script's behavior wouldn't
have changed either way.

## 4. Scaling

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**Why scaling is needed at all, and only for some models**: Logistic
Regression's optimizer converges faster and more reliably on standardized
features (mean 0, unit variance), and its coefficients are only directly
comparable to each other across features once they're on the same scale.
Tree-based models (Random Forest, Gradient Boosting, XGBoost) are invariant
to monotonic feature scaling — they split on thresholds, not distances — so
they're trained on the raw, unscaled features throughout the rest of the
script.

**Why the scaler is fit only on `X_train`**: identical reasoning to the
imputer in step 3 — fitting on the full dataset would leak test-set
distributional information (the mean and standard deviation of each feature)
into the transformation applied to the training data.

## 5. Building the four candidate models, with imbalance handling per model

```python
pipe_log_reg = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE))
])

rf_cv = RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
```

**Why Logistic Regression is wrapped in a `Pipeline` with its own internal
`StandardScaler`, rather than reusing the already-scaled `X_train_scaled`
computed in step 4**: when this pipeline is passed into cross-validation
(step 6), scikit-learn refits the scaler independently *inside each fold*,
using only that fold's training portion. This is stricter and more correct
than scaling once globally and reusing the same scaled data across all folds,
which would let each fold's validation portion subtly influence the scaling
parameters used elsewhere. The separately-scaled `X_train_scaled` from step 4
is still used later, but only for the single final model fit on the entire
training set (step 8), where there's no cross-validation fold boundary to
respect.

**Why `class_weight="balanced"` for Logistic Regression and Random Forest**:
both support this parameter natively — it automatically reweights the loss
function inversely proportional to class frequency, so the ~0.17% fraud class
isn't effectively ignored by the optimizer simply because correctly
classifying the majority class already yields high raw accuracy.

```python
class GBAutoWeight(GradientBoostingClassifier):
    def fit(self, X, y, **kwargs):
        sample_weight = np.where(y == 1, (y == 0).sum() / (y == 1).sum(), 1.0)
        return super().fit(X, y, sample_weight=sample_weight, **kwargs)
```

**Why Gradient Boosting needs a custom subclass instead of just
`class_weight`**: scikit-learn's `GradientBoostingClassifier` has no native
`class_weight` parameter, so the same effect is achieved manually via
`sample_weight` — assigning the minority (fraud) class a weight equal to the
ratio of negative-to-positive examples, and the majority class a weight of 1.

**Why this is a subclass overriding `fit()`, rather than just computing
`sample_weight` once and passing it in wherever `.fit()` is called**: the
model is going to be fit repeatedly in different contexts — once per
cross-validation fold (step 6), and once more on the full training set for
final evaluation (step 8). If the sample weight were computed a single time
from the *entire* `y_train` and reused unchanged across every fold, each
fold's specific class ratio (which can vary slightly fold to fold) would be
ignored in favor of a single global estimate. Overriding `fit()` to
recompute the weight from whatever `y` is actually passed in means the
*fold's own* training subset determines its own weight automatically, with
no special-casing needed anywhere else in the script — cross-validation and
the final refit both "just work" correctly through the same code path.

```python
class XGBAutoWeight(XGBClassifier):
    def fit(self, X, y, **kwargs):
        scale_pos_weight = (y == 0).sum() / (y == 1).sum()
        self.set_params(scale_pos_weight=scale_pos_weight)
        return super().fit(X, y, **kwargs)
```

**Why the same pattern for XGBoost**: XGBoost's native imbalance-handling
parameter is `scale_pos_weight` rather than `sample_weight`, but the
motivation is identical — recompute it per actual training call rather than
relying on one global estimate.

**Verification performed**: I tested both `AutoWeight` subclasses in
isolation on synthetic imbalanced data, printing the recomputed weight from
inside `fit()`. Across three folds it printed slightly different values
(e.g. 17.775, 17.775, 17.528) — confirming the recomputation genuinely
happens per fold rather than silently reusing a cached number.

## 6. Cross-validation for all four baseline models

```python
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

cv_results_log_reg = cross_validate(pipe_log_reg, X_train, y_train, cv=skf, scoring=["roc_auc", "average_precision"])
```

**Why `StratifiedKFold` rather than plain `KFold`**: same reasoning as the
stratified train/test split in step 2 — with such a rare positive class,
unstratified folds risk producing some folds with very few fraud examples,
making per-fold metrics noisy and unreliable.

**Why both `roc_auc` and `average_precision` (PR-AUC) are tracked, not just
one**: ROC-AUC is well known to look overly optimistic under severe class
imbalance, because the false positive *rate* (used in ROC) is computed
relative to the huge majority class, so even a fairly large absolute number
of false positives barely moves it. PR-AUC (average precision), which
weighs precision — a metric directly sensitive to how many false positives
accompany each true positive — gives a much more honest signal of real-world
usefulness for this kind of problem, which is why it's the metric used to
guide model selection and hyperparameter tuning later (step 7). ROC-AUC is
still reported alongside it, since it's a widely recognized benchmark metric
worth including for comparability with other work on this dataset.

Each of the four cross-validation calls in the script — Logistic Regression,
Random Forest, Gradient Boosting, and a fixed-hyperparameter XGBoost baseline
— follows this same pattern, printed immediately after it completes rather
than silently accumulated and printed only at the end, specifically so
there's visible progress during a run that can take a while (Gradient
Boosting in particular is the slowest of the four, since scikit-learn's
implementation builds trees sequentially without the same low-level
parallelism XGBoost has).

## 7. Hyperparameter tuning via RandomizedSearchCV

```python
xgb_random_search = RandomizedSearchCV(
    estimator=XGBAutoWeight(eval_metric="aucpr", random_state=RANDOM_STATE, n_jobs=-1),
    param_distributions=params_distributions,
    n_iter=25,
    scoring=["roc_auc", "average_precision"],
    refit="average_precision",
    cv=skf,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1
)
```

**Why XGBoost specifically is the one tuned, rather than all four models**:
it's typically the strongest baseline for tabular data of this kind, and
tuning is comparatively expensive (25 random hyperparameter draws × 5 folds =
125 model fits) — concentrating that budget on the most promising family is
a reasonable, deliberate tradeoff rather than an oversight.

**Why `RandomizedSearchCV` rather than an exhaustive `GridSearchCV`**: the
search space here (5 hyperparameters, each with 5 possible values) has
5^5 = 3,125 possible combinations — evaluating all of them with 5-fold CV
would mean 15,625 model fits, which is impractical. Randomly sampling 25
combinations is a standard, much cheaper way to explore a large
hyperparameter space, at the cost of not guaranteeing the single best
combination is found.

**Why `refit="average_precision"`**: since both `roc_auc` and
`average_precision` are tracked, this tells scikit-learn explicitly which
metric should determine the "best" hyperparameter combination and which
metric's winning model gets refit on the entire training set afterward —
consistent with the PR-AUC-first reasoning from step 6.

## 8. Final evaluation on the held-out test set

```python
def evaluate_model(name, y_true, y_pred, y_proba):
    print(classification_report(y_true, y_pred, digits=3))
    print("ROC-AUC:", round(roc_auc_score(y_true, y_proba), 4))
    print("PR-AUC:", round(average_precision_score(y_true, y_proba), 4))
    cm = confusion_matrix(y_true, y_pred)
    ...
```

**Why a shared `evaluate_model()` helper rather than repeating this block
five times**: guarantees every one of the five final models (Logistic
Regression, Random Forest, Gradient Boosting, baseline XGBoost, tuned
XGBoost) is evaluated with exactly the same metrics computed the same way —
removing any risk of an inconsistency (e.g., accidentally using a different
`digits` precision or forgetting the confusion matrix for one model) that
would make the final comparison table less trustworthy.

**Why each model is refit fresh on the full `X_train`/`y_train` here, rather
than reusing whichever fold-model happened to come out of cross-validation**:
cross-validation in steps 6-7 exists purely to *estimate* how well each
configuration generalizes — the individual fold-models themselves are
discarded afterward. For the actual final model that gets evaluated on the
untouched test set, standard practice is to refit on the *entire* training
set (maximizing the data used) with the already-decided hyperparameters, which
is exactly what happens here for the four baseline models. For the tuned
XGBoost, `xgb_random_search.best_estimator_` already **is** this full refit —
`RandomizedSearchCV` performs it automatically when `refit=` is set, so no
separate manual refit step is needed for that one.

## 9. Final comparison table

```python
final_comparison = pd.DataFrame({
    "Model": [...],
    "ROC-AUC (CV)": [...], "PR-AUC (CV)": [...],
    "ROC-AUC (test set)": [...], "PR-AUC (test set)": [...]
})
```

**Why both CV and test-set metrics are shown side by side, rather than just
final test performance**: comparing the two directly is a quick, built-in
overfitting check — a model whose CV score looks much stronger than its
test-set score is a warning sign that hyperparameter tuning (or the model
itself) fit noise specific to the training folds rather than a genuinely
generalizable pattern. This is particularly worth watching for the tuned
XGBoost, which had by far the most opportunities (125 fold-fits during the
search) to overfit to training-set idiosyncrasies.

## Results

Run on the real `data/creditcard.csv` (284,807 transactions, 492 fraud cases —
0.173% positive class), test set of 56,962 transactions held out via the
stratified split.

| Model | ROC-AUC (CV) | PR-AUC (CV) | ROC-AUC (test) | PR-AUC (test) |
|---|---|---|---|---|
| Logistic Regression | 0.9825 | 0.7571 | 0.9721 | 0.7190 |
| Random Forest | 0.9652 | 0.8457 | 0.9613 | 0.8669 |
| Gradient Boosting | 0.9821 | 0.7442 | 0.9772 | 0.7248 |
| XGBoost | 0.9796 | 0.8453 | 0.9661 | **0.8773** |
| XGBoost (tuned) | 0.9818 | **0.8542** | **0.9825** | 0.8747 |

Best hyperparameters found by `RandomizedSearchCV`:
`subsample=0.6, n_estimators=500, max_depth=4, learning_rate=0.1, colsample_bytree=0.7`.

### Which model actually wins, and why it depends on the metric

By **PR-AUC on the test set** — the metric this project deliberately
prioritizes given the imbalance — the plain, untuned **XGBoost** baseline
comes out on top (0.8773), very narrowly ahead of the tuned version (0.8747)
and clearly ahead of Random Forest (0.8669). By **ROC-AUC on the test set**,
the ranking flips: tuned XGBoost wins (0.9825), with the untuned version
noticeably behind (0.9661). This is a direct, real example of the exact
scenario flagged as a risk back in step 6 — ROC-AUC and PR-AUC can genuinely
disagree about which model is "best" under this level of imbalance, and
picking the wrong one to optimize for changes the conclusion. Since PR-AUC is
the more decision-relevant metric here (it's sensitive to the false-positive
rate on the *actual* transaction volume, not diluted by the huge non-fraud
majority), the honest conclusion is that **plain XGBoost, not the tuned one,
is the best performer on the metric that matters most** for this task.

### The CV-vs-test gap: tuning didn't actually help on held-out data

This is the more interesting finding. During cross-validation, hyperparameter
search correctly identified a configuration with the best PR-AUC among
everything tried (0.8542, beating untuned XGBoost's CV PR-AUC of 0.8453) —
the search process itself worked as intended. But that improvement **did not
carry over to the test set**: tuned XGBoost's test PR-AUC (0.8747) ends up
marginally *below* the untuned baseline's (0.8773), a reversal of the CV
ranking. With 125 fold-fits exploring a 5-dimensional hyperparameter space
against only 492 fraud examples total, the search had a fairly narrow signal
to learn from — it's a plausible explanation that the specific configuration
selected fit some fold-to-fold idiosyncrasy in the training data's small
positive class, gaining a small amount of CV score without gaining genuine
generalization. The practical takeaway: the gain from tuning here (if any) is
within noise, and in a real deployment decision this would be a reasonable
basis for preferring the simpler, untuned model — fewer moving parts, easier
to explain and reproduce, and empirically not actually worse.

### Reading the confusion matrices: precision/recall at the default threshold

The five confusion matrices, all evaluated at the default 0.5 probability
threshold, show a stark split between two groups of models:

| Model | FP | FN | Precision (class 1) | Recall (class 1) |
|---|---|---|---|---|
| Logistic Regression | 1,386 | 8 | 0.061 | 0.918 |
| Gradient Boosting | 409 | 9 | 0.179 | 0.908 |
| Random Forest | 6 | 21 | 0.928 | 0.786 |
| XGBoost | 12 | 15 | 0.874 | 0.847 |
| XGBoost (tuned) | 12 | 16 | 0.872 | 0.837 |

Logistic Regression and Gradient Boosting sit at one extreme: they catch the
largest share of actual fraud (recall 0.918 and 0.908), but at the cost of a
huge number of false alarms — Logistic Regression alone flags 1,386
legitimate transactions to catch 90 fraudulent ones, a roughly 15-to-1 ratio
of false alarms to true catches. Random Forest sits at the other extreme:
extremely precise (only 6 false positives across 56,864 legitimate
transactions) but misses 21% of actual fraud cases. XGBoost, tuned or not,
lands in between, with a more balanced precision/recall tradeoff.

Which end of this tradeoff is "better" isn't actually a modeling question —
it's a business one. Every false positive is a legitimate transaction
blocked or flagged for manual review (a real cost to a customer's experience
and to the bank's operational overhead), while every false negative is fraud
that goes undetected (a direct financial loss). Logistic Regression's
15-to-1 false-alarm ratio would likely be unacceptable in most real card
networks; Random Forest's very low false-positive count could be attractive
if the 21%-missed-fraud rate can be absorbed or covered by other layers of
defense. A natural next step, not done in this version of the project, would
be to move off the default 0.5 threshold and instead pick an explicit
operating point directly off each model's precision-recall curve, calibrated
to an actual estimated cost of a false positive versus a false negative.

## Known limitations

- The 30 PCA-transformed features (`V1`-`V28`) carry no interpretable
  meaning, which limits the ability to sanity-check the model's learned
  patterns against domain intuition about what fraud typically looks like.
- 25 `RandomizedSearchCV` iterations, tuning against only 492 total fraud
  examples, is a fairly narrow budget — the CV-vs-test PR-AUC reversal
  observed above is a plausible symptom of this. A larger search budget
  wouldn't necessarily fix it; a more fundamental fix would be a larger or
  more diverse fraud sample, or a search process explicitly penalized for
  fold-to-fold variance rather than optimizing mean CV score alone.
- No explicit cost-sensitive evaluation — PR-AUC is a reasonable
  imbalance-aware proxy, but a real deployment decision should ultimately
  weigh the cost of a false positive (a legitimate transaction blocked)
  against a false negative (missed fraud) using actual estimated dollar
  costs and an explicitly chosen decision threshold, rather than the default
  0.5 used throughout this evaluation.


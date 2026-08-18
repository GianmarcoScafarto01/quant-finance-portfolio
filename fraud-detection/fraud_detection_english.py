import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, roc_auc_score, confusion_matrix, average_precision_score)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
RANDOM_STATE = 42


class XGBAutoWeight(XGBClassifier):
    """XGBClassifier that recomputes scale_pos_weight from the y passed to
    fit(), so every cross-validation fold (or RandomizedSearchCV trial, or
    the final refit) uses the class ratio computed only on its own training
    set, instead of a fixed value estimated once on the full X_train."""
    def fit(self, X, y, **kwargs):
        scale_pos_weight = (y == 0).sum() / (y == 1).sum()
        self.set_params(scale_pos_weight=scale_pos_weight)
        return super().fit(X, y, **kwargs)


class GBAutoWeight(GradientBoostingClassifier):
    """GradientBoostingClassifier that recomputes the minority-class
    sample_weight from the y passed to fit(), following the same logic as
    XGBAutoWeight (GradientBoostingClassifier has no native class_weight
    support, so it is simulated via sample_weight)."""
    def fit(self, X, y, **kwargs):
        sample_weight = np.where(y == 1, (y == 0).sum() / (y == 1).sum(), 1.0)
        return super().fit(X, y, sample_weight=sample_weight, **kwargs)


def evaluate_model(name, y_true, y_pred, y_proba):
    print(f"\n--- {name} ---")
    print(classification_report(y_true, y_pred, digits=3))
    print("ROC-AUC:", round(roc_auc_score(y_true, y_proba), 4))
    print("PR-AUC:", round(average_precision_score(y_true, y_proba), 4))

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", ax=ax, cmap="Blues")
    ax.set_title(f"Confusion Matrix-{name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    DATA_PATH = "data/creditcard.csv"
    print("Current directory:", os.getcwd())
    print("Path searched:", os.path.abspath(DATA_PATH))
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("File not found")

    df = pd.read_csv(DATA_PATH)
    print("Dataset dimension:", df.shape)
    print("\nClasses Distribution:")
    print(df["Class"].value_counts())
    print(df["Class"].value_counts(normalize=True))

    X = df.drop(columns="Class")
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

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

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pipe_log_reg = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE))
    ])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rf_cv = RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    gb_cv = GBAutoWeight(random_state=RANDOM_STATE)
    params_distributions = {
        "n_estimators": [100, 200, 300, 400, 500],
        "max_depth": [3, 4, 5, 6, 7, 8],
        "learning_rate": [0.01, 0.05, 0.1, 0.2, 0.3],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0]
    }

    # ==========================================================
    # CROSS-VALIDATION (printing right after each model,
    # so you can see progress instead of waiting in the dark)
    # ==========================================================
    print("\n[CV 1/3] Logistic Regression running...")
    cv_results_log_reg = cross_validate(
        pipe_log_reg,
        X_train,
        y_train,
        cv=skf,
        scoring=["roc_auc", "average_precision"]
    )
    print("Logistic Regression: Cross-Validation ---")
    print(f"ROC-AUC mean 5 fold: {cv_results_log_reg['test_roc_auc'].mean():.4f}"
          f" (+/- {cv_results_log_reg['test_roc_auc'].std():.4f})")
    print(f"PR-AUC mean 5 fold: {cv_results_log_reg['test_average_precision'].mean():.4f}"
          f" (+/- {cv_results_log_reg['test_average_precision'].std():.4f})")

    print("\n[CV 2/3] Random Forest running...")
    cv_results_rf = cross_validate(
        rf_cv,
        X_train,
        y_train,
        cv=skf,
        scoring=["roc_auc", "average_precision"]
    )
    print("Random Forest: Cross-Validation ---")
    print(f"ROC-AUC mean 5 fold: {cv_results_rf['test_roc_auc'].mean():.4f}"
          f" (+/- {cv_results_rf['test_roc_auc'].std():.4f})")
    print(f"PR-AUC mean 5 fold: {cv_results_rf['test_average_precision'].mean():.4f}"
          f" (+/- {cv_results_rf['test_average_precision'].std():.4f})")

    print("\n[CV 3/3] Gradient Boosting running (the slowest one, hang on)...")
    cv_results_gb = cross_validate(
        gb_cv,
        X_train,
        y_train,
        cv=skf,
        scoring=["roc_auc", "average_precision"]
    )
    print("Gradient Boosting: Cross-Validation ---")
    print(f"ROC-AUC mean 5 fold: {cv_results_gb['test_roc_auc'].mean():.4f}"
          f" (+/- {cv_results_gb['test_roc_auc'].std():.4f})")
    print(f"PR-AUC mean 5 fold: {cv_results_gb['test_average_precision'].mean():.4f}"
          f" (+/- {cv_results_gb['test_average_precision'].std():.4f})")

    xgb_cv = XGBAutoWeight(
             n_estimators=200,
             max_depth=6,
             learning_rate=0.1,
             eval_metric="aucpr",
             random_state=RANDOM_STATE,
             n_jobs=-1
            )

    cv_results_xgb = cross_validate(
        xgb_cv,
        X_train,
        y_train,
        cv=skf,
        scoring=["roc_auc", "average_precision"]
        )

    print("XGBoost: Cross-Validation ---")
    print(f"ROC-AUC mean 5 fold: {cv_results_xgb['test_roc_auc'].mean():.4f}"
          f" (+/- {cv_results_xgb['test_roc_auc'].std():.4f})")
    print(f"PR-AUC mean 5 fold: {cv_results_xgb['test_average_precision'].mean():.4f}"
          f" (+/- {cv_results_xgb['test_average_precision'].std():.4f})")

    xgb_random_search = RandomizedSearchCV(
        estimator=XGBAutoWeight(
            eval_metric="aucpr",
            random_state=RANDOM_STATE,
            n_jobs=-1
            ),

        param_distributions=params_distributions,
        n_iter=25,
        scoring=["roc_auc", "average_precision"],
        refit="average_precision",
        cv=skf,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1
    )

    print("\nRandomizedSearchCV on XGBoost running...")
    xgb_random_search.fit(X_train, y_train)
    print("Best Parameters:", xgb_random_search.best_params_)
    print(f"Best PR_AUC: {xgb_random_search.best_score_:.4f}")

    # ==========================================================
    # FINAL EVALUATION ON TEST SET
    # ==========================================================
    log_reg = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)
    log_reg.fit(X_train_scaled, y_train)
    evaluate_model(
        "Logistic Regression",
        y_test,
        log_reg.predict(X_test_scaled),
        log_reg.predict_proba(X_test_scaled)[:, 1]
    )

    rf = RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    evaluate_model(
        "Random Forest",
        y_test,
        rf.predict(X_test),
        rf.predict_proba(X_test)[:, 1]
    )

    gb = GBAutoWeight(random_state=RANDOM_STATE)
    gb.fit(X_train, y_train)
    evaluate_model(
        "Gradient Boosting",
        y_test,
        gb.predict(X_test),
        gb.predict_proba(X_test)[:, 1]
    )

    xgb = XGBAutoWeight(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    xgb.fit(X_train, y_train)
    evaluate_model(
        "XGBoost",
        y_test,
        xgb.predict(X_test),
        xgb.predict_proba(X_test)[:, 1]
        )

    best_xgb = xgb_random_search.best_estimator_

    evaluate_model(
        "XGBoost (tuned)",
        y_test,
        best_xgb.predict(X_test),
        best_xgb.predict_proba(X_test)[:, 1]
    )

    # ==========================================================
    # FINAL COMPARISON ACROSS 5 MODELS
    # ==========================================================
    final_comparison = pd.DataFrame({
        "Model": ["Logistic Regression", "Random Forest", "Gradient Boosting", "XGBoost", "XGBoost (tuned)"],
        "ROC-AUC (CV)": [
            cv_results_log_reg["test_roc_auc"].mean(),
            cv_results_rf["test_roc_auc"].mean(),
            cv_results_gb["test_roc_auc"].mean(),
            cv_results_xgb["test_roc_auc"].mean(),
            xgb_random_search.cv_results_["mean_test_roc_auc"][xgb_random_search.best_index_]
        ],
        "PR-AUC (CV)": [
            cv_results_log_reg["test_average_precision"].mean(),
            cv_results_rf["test_average_precision"].mean(),
            cv_results_gb["test_average_precision"].mean(),
            cv_results_xgb["test_average_precision"].mean(),
            xgb_random_search.best_score_
        ],
        "ROC-AUC (test set)": [
            roc_auc_score(y_test, log_reg.predict_proba(X_test_scaled)[:, 1]),
            roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1]),
            roc_auc_score(y_test, gb.predict_proba(X_test)[:, 1]),
            roc_auc_score(y_test, xgb.predict_proba(X_test)[:, 1]),
            roc_auc_score(y_test, best_xgb.predict_proba(X_test)[:, 1])
        ],
        "PR-AUC (test set)": [
            average_precision_score(y_test, log_reg.predict_proba(X_test_scaled)[:, 1]),
            average_precision_score(y_test, rf.predict_proba(X_test)[:, 1]),
            average_precision_score(y_test, gb.predict_proba(X_test)[:, 1]),
            average_precision_score(y_test, xgb.predict_proba(X_test)[:, 1]),
            average_precision_score(y_test, best_xgb.predict_proba(X_test)[:, 1])
        ]
    })

    print("\n" + "=" * 70)
    print("FINAL COMPARISON - ALL MODELS")
    print("=" * 70)
    print(final_comparison.round(4).to_string(index=False))
    print("\nBest model by PR-AUC (test set):",
          final_comparison.loc[final_comparison["PR-AUC (test set)"].idxmax(), "Model"])

"""Week 2 - Assignment 2 and the Classification Models practice set (Titanic).

Assignment 2   Train Logistic Regression on Titanic for survival prediction.
Practice Q1    Train a logistic regression model on the Titanic dataset.
Practice Q2    Create a confusion matrix and accuracy score.
Practice Q3    Compare DecisionTreeClassifier and KNeighborsClassifier accuracy.
Practice Q4    Tune max_depth of the Decision Tree and note the difference.
Also covers the syllabus topic Random Forest.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import visualization as viz
from .config import FIG_DIR, RANDOM_STATE, REPORT_DIR, TITANIC_CLEAN, TITANIC_RAW, ensure_dirs
from .data_loader import load_csv
from .metrics import classification_metrics
from .preprocessing import clean_titanic, split_data, titanic_xy

DEPTHS = range(1, 16)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def load_clean_titanic(save: bool = True) -> pd.DataFrame:
    clean = clean_titanic(load_csv(TITANIC_RAW))
    if save:
        ensure_dirs()
        clean.to_csv(TITANIC_CLEAN, index=False)
    return clean


# --------------------------------------------------------------------------- model factories
def logistic_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))


def tree_model(max_depth=None):
    return DecisionTreeClassifier(max_depth=max_depth, random_state=RANDOM_STATE)


def knn_model(k: int = 5):
    # KNN works on distances, so features must be on the same scale -> StandardScaler first.
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))


def forest_model():
    return RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)


# --------------------------------------------------------------------------- tuning
def tune_max_depth(X_train, y_train, X_test, y_test, depths=DEPTHS) -> tuple[pd.DataFrame, int]:
    """Try each max_depth and pick one WITHOUT looking at the test set.

    Depth is chosen on 5-fold cross-validation over the training data using the
    "one standard error" rule: take the shallowest tree whose CV accuracy is within one
    standard error of the best. Several depths are statistically tied here, and the simplest
    one is the safest choice (deeper trees only add memorisation).
    """
    rows = []
    for d in depths:
        model = tree_model(d).fit(X_train, y_train)
        scores = cross_val_score(tree_model(d), X_train, y_train, cv=CV)
        rows.append(
            {
                "max_depth": d,
                "train_accuracy": model.score(X_train, y_train),
                "test_accuracy": model.score(X_test, y_test),
                "cv_accuracy": scores.mean(),
                "cv_std": scores.std(),
            }
        )
    table = pd.DataFrame(rows)
    top = table.loc[table["cv_accuracy"].idxmax()]
    threshold = top["cv_accuracy"] - top["cv_std"] / np.sqrt(CV.get_n_splits())
    best_depth = int(table.loc[table["cv_accuracy"] >= threshold, "max_depth"].min())
    return table, best_depth


# --------------------------------------------------------------------------- run
def run(verbose: bool = True) -> dict:
    ensure_dirs()
    clean = load_clean_titanic()
    X, y = titanic_xy(clean)
    X_train, X_test, y_train, y_test = split_data(X, y, stratify=y)
    results: dict = {"rows": int(len(clean)), "features": list(X.columns),
                     "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
                     "baseline_always_died_accuracy": float(1 - y_test.mean())}
    if verbose:
        print("===== WEEK 2: TITANIC CLASSIFICATION (Assignment 2 + practice set) =====")
        print(f"{len(clean)} passengers, {X.shape[1]} features | train={len(X_train)} test={len(X_test)}")
        print(f"Baseline (always predict 'died'): {results['baseline_always_died_accuracy']:.2%}")

    # ---- Assignment 2 / Q1 / Q2: Logistic Regression, confusion matrix, accuracy ----------
    logreg = logistic_model().fit(X_train, y_train)
    log_pred = logreg.predict(X_test)
    lm = classification_metrics(y_test, log_pred)
    coefs = pd.Series(logreg.named_steps["logisticregression"].coef_[0], index=X.columns).sort_values()
    results["logistic_regression"] = {
        **lm,
        "train_accuracy": float(logreg.score(X_train, y_train)),
        "coefficients": {k: round(float(v), 3) for k, v in coefs.items()},
    }
    viz.plot_confusion_matrix(lm["confusion_matrix"], FIG_DIR / "titanic_logistic_confusion_matrix.png",
                              f"Logistic Regression (accuracy {lm['accuracy']:.1%})")
    viz.plot_feature_importance(coefs, FIG_DIR / "titanic_logistic_coefficients.png",
                                "Logistic Regression coefficients (+ = more likely to survive)", "coefficient (scaled features)")
    if verbose:
        tn, fp, fn, tp = lm["tn"], lm["fp"], lm["fn"], lm["tp"]
        print("\n[Assignment 2 / Q1-Q2] Logistic Regression")
        print(f"  Train accuracy {results['logistic_regression']['train_accuracy']:.2%} | Test accuracy {lm['accuracy']:.2%}")
        print(f"  Confusion matrix (rows = actual, cols = predicted):\n    [[TN={tn:>3} FP={fp:>3}]\n     [FN={fn:>3} TP={tp:>3}]]")
        print(f"  Precision {lm['precision']:.2%} | Recall {lm['recall']:.2%} | F1 {lm['f1']:.2%}")
        print(f"  Strongest survival signals: {list(coefs.index[-2:][::-1])}; strongest against: {list(coefs.index[:2])}")

    # ---- Q3: compare classifiers --------------------------------------------------------
    models = {
        "Logistic Regression": logistic_model(),
        "Decision Tree (default)": tree_model(),
        "KNN (k=5)": knn_model(),
        "Random Forest": forest_model(),
    }
    comparison = {}
    for name, model in models.items():
        fitted = model.fit(X_train, y_train)
        comparison[name] = {
            "test_accuracy": float(fitted.score(X_test, y_test)),
            "train_accuracy": float(fitted.score(X_train, y_train)),
            "cv_mean": float(cross_val_score(model, X, y, cv=CV).mean()),
            "cv_std": float(cross_val_score(model, X, y, cv=CV).std()),
        }
    results["model_comparison"] = comparison
    viz.plot_model_comparison(list(comparison), [v["test_accuracy"] for v in comparison.values()],
                              FIG_DIR / "titanic_model_comparison.png", "Test accuracy",
                              "Titanic: classifier comparison", ylim=(0.5, 1.0))
    if verbose:
        print("\n[Q3] DecisionTreeClassifier vs KNeighborsClassifier (and others)")
        print(f"  {'model':<26}{'train':>8}{'test':>8}{'5-fold CV':>14}")
        for name, v in comparison.items():
            print(f"  {name:<26}{v['train_accuracy']:>8.2%}{v['test_accuracy']:>8.2%}{v['cv_mean']:>9.2%} +/-{v['cv_std']:.2%}")

    # ---- Q4: tune max_depth ---------------------------------------------------------------
    table, best_depth = tune_max_depth(X_train, y_train, X_test, y_test)
    table.round(4).to_csv(REPORT_DIR / "titanic_max_depth_tuning.csv", index=False)
    best = tree_model(best_depth).fit(X_train, y_train)
    unlimited = comparison["Decision Tree (default)"]
    results["max_depth_tuning"] = {
        "best_depth_by_cv": best_depth,
        "selection_rule": "shallowest depth within 1 standard error of the best 5-fold CV accuracy (training data only)",
        "best_depth_test_accuracy": float(best.score(X_test, y_test)),
        "best_depth_train_accuracy": float(best.score(X_train, y_train)),
        "unlimited_depth_test_accuracy": unlimited["test_accuracy"],
        "unlimited_depth_train_accuracy": unlimited["train_accuracy"],
        "unlimited_tree_actual_depth": int(tree_model().fit(X_train, y_train).get_depth()),
        "depth_1_test_accuracy": float(table.loc[table.max_depth == 1, "test_accuracy"].iloc[0]),
        "improvement_over_unlimited": float(best.score(X_test, y_test) - unlimited["test_accuracy"]),
    }
    viz.plot_depth_tuning(table["max_depth"], table["train_accuracy"], table["test_accuracy"],
                          table["cv_accuracy"], best_depth, FIG_DIR / "titanic_max_depth_tuning.png")
    viz.plot_tree_figure(best, X.columns, FIG_DIR / "titanic_decision_tree.png")
    viz.plot_confusion_matrix(classification_metrics(y_test, best.predict(X_test))["confusion_matrix"],
                              FIG_DIR / "titanic_tree_confusion_matrix.png",
                              f"Decision Tree max_depth={best_depth}")
    if verbose:
        m = results["max_depth_tuning"]
        print("\n[Q4] Tuning max_depth of the Decision Tree")
        print(table.drop(columns="cv_std").round(3).to_string(index=False))
        print(f"  Chosen max_depth (CV, one-standard-error rule): {best_depth}")
        print(f"  Test accuracy: default (depth {m['unlimited_tree_actual_depth']}) {m['unlimited_depth_test_accuracy']:.2%} "
              f"-> tuned {m['best_depth_test_accuracy']:.2%} ({m['improvement_over_unlimited']:+.2%})")
        print(f"  Train accuracy fell from {m['unlimited_depth_train_accuracy']:.2%} to {m['best_depth_train_accuracy']:.2%}: "
              "the untuned tree memorises the training data (overfitting); limiting depth generalises better.")

    # ---- Random Forest feature importance ------------------------------------------------------
    rf = forest_model().fit(X_train, y_train)
    importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    results["random_forest_importance"] = {k: round(float(v), 4) for k, v in importance.head(6).items()}
    viz.plot_feature_importance(importance.head(8), FIG_DIR / "titanic_forest_importance.png",
                                "Random Forest: top features", "importance")

    (REPORT_DIR / "titanic_models_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if verbose:
        print(f"\nFigures saved -> {FIG_DIR}")
    return results


if __name__ == "__main__":
    run()

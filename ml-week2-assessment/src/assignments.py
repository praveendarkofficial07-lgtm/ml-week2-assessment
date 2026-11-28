"""The two Week 2 assignments, runnable on their own (fast, no heavy comparisons).

1. Build a Linear Regression model on the housing dataset (predict price).
2. Train Logistic Regression on the Titanic dataset for survival prediction.
"""
from __future__ import annotations

from . import visualization as viz
from .config import FIG_DIR, ensure_dirs
from .house_project import TARGET, features_and_target, load_house_data, simple_area_model
from .metrics import classification_metrics, regression_metrics
from .preprocessing import split_data, titanic_xy
from .titanic_models import load_clean_titanic, logistic_model


def assignment_1() -> dict:
    """Linear Regression: SalePrice ~ GrLivArea (living area)."""
    ensure_dirs()
    X, y = features_and_target(load_house_data())
    X_train, X_test, y_train, y_test = split_data(X[["GrLivArea"]], y)
    model = simple_area_model().fit(X_train, y_train)
    pred = model.predict(X_test)
    m = regression_metrics(y_test, pred)
    print("===== ASSIGNMENT 1: LINEAR REGRESSION ON HOUSING DATA =====")
    print(f"Train rows {len(X_train)} | test rows {len(X_test)}")
    print(f"Model: price = {model.intercept_:,.0f} + {model.coef_[0]:.1f} x GrLivArea")
    print(f"MSE = {m['mse']:,.0f} | RMSE = ${m['rmse']:,.0f} | MAE = ${m['mae']:,.0f} | R2 = {m['r2']:.3f}")
    viz.plot_predicted_vs_actual(y_test, pred, FIG_DIR / "house_assignment1_area_only.png", r2=m["r2"],
                                 title="Assignment 1: price from living area only")
    return m


def assignment_2() -> dict:
    """Logistic Regression: predict Titanic survival."""
    ensure_dirs()
    X, y = titanic_xy(load_clean_titanic())
    X_train, X_test, y_train, y_test = split_data(X, y, stratify=y)
    model = logistic_model().fit(X_train, y_train)
    m = classification_metrics(y_test, model.predict(X_test))
    print("===== ASSIGNMENT 2: LOGISTIC REGRESSION ON TITANIC =====")
    print(f"Train rows {len(X_train)} | test rows {len(X_test)}")
    print(f"Accuracy = {m['accuracy']:.2%} | Precision = {m['precision']:.2%} | Recall = {m['recall']:.2%} | F1 = {m['f1']:.2%}")
    print(f"Confusion matrix [[TN, FP], [FN, TP]] = {m['confusion_matrix']}")
    viz.plot_confusion_matrix(m["confusion_matrix"], FIG_DIR / "titanic_logistic_confusion_matrix.png",
                              f"Logistic Regression (accuracy {m['accuracy']:.1%})")
    return m

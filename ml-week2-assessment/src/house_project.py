"""Week 2 - Assignment 1 and Mini Project 2: House Price Prediction Model.

Mini Project 2 tasks (from the course sheet)
    * Train a Linear Regression model
    * Predict house prices
    * Evaluate the R^2 score
    * Plot predicted vs actual values
Dataset: Kaggle "House Prices - Advanced Regression Techniques" (train.csv, 1460 houses, 79 features).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from . import visualization as viz
from .config import FIG_DIR, HOUSE_PREDICTIONS, HOUSE_RAW, RANDOM_STATE, REPORT_DIR, ensure_dirs
from .data_loader import load_csv, summarize
from .metrics import regression_metrics
from .preprocessing import build_house_preprocessor, remove_house_outliers, split_data

TARGET = "SalePrice"

# Compact model used by the `predict` command: six inputs a person can actually type in.
COMPACT_FEATURES = ["OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF", "YearBuilt", "FullBath"]
FEATURE_HELP = {
    "OverallQual": "overall material/finish quality, 1 (poor) to 10 (excellent)",
    "GrLivArea": "above-ground living area in square feet",
    "GarageCars": "garage capacity in cars",
    "TotalBsmtSF": "total basement area in square feet",
    "YearBuilt": "year the house was built",
    "FullBath": "number of full bathrooms",
}


# --------------------------------------------------------------------------- data
def load_house_data(remove_outliers: bool = True) -> pd.DataFrame:
    df = load_csv(HOUSE_RAW)
    return remove_house_outliers(df) if remove_outliers else df


def features_and_target(df: pd.DataFrame):
    """X (everything except Id and SalePrice) and y."""
    return df.drop(columns=["Id", TARGET]), df[TARGET]


# --------------------------------------------------------------------------- models
def full_linear_model() -> Pipeline:
    """Preprocessing + LinearRegression on all 79 features."""
    return Pipeline([("prep", build_house_preprocessor()), ("model", LinearRegression())])


def log_target_linear_model() -> TransformedTargetRegressor:
    """Same model, but trained on log(price): house prices are right-skewed, so errors become relative."""
    return TransformedTargetRegressor(regressor=full_linear_model(), func=np.log1p, inverse_func=np.expm1)


def simple_area_model() -> LinearRegression:
    """Assignment 1 style model: price from living area only."""
    return LinearRegression()


def compact_model() -> LinearRegression:
    return LinearRegression()


def random_forest_model() -> Pipeline:
    return Pipeline(
        [
            ("prep", build_house_preprocessor()),
            ("model", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)),
        ]
    )


# --------------------------------------------------------------------------- run
def run(verbose: bool = True) -> dict:
    ensure_dirs()
    raw = load_csv(HOUSE_RAW)
    df = remove_house_outliers(raw)
    (REPORT_DIR / "house_raw_summary.txt").write_text(summarize(raw[raw.columns[:15]], "house prices (first 15 columns)") + "\n", encoding="utf-8")

    X, y = features_and_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    if verbose:
        print("===== WEEK 2: HOUSE PRICE PREDICTION (Assignment 1 + Mini Project 2) =====")
        print(f"Rows: {len(raw)} raw -> {len(df)} after removing {len(raw) - len(df)} documented outliers")
        print(f"Features: {X.shape[1]} ({X.select_dtypes('number').shape[1]} numeric, "
              f"{X.select_dtypes(exclude='number').shape[1]} text) | train={len(X_train)} test={len(X_test)}")
        print(f"SalePrice: mean=${y.mean():,.0f}  median=${y.median():,.0f}  min=${y.min():,.0f}  max=${y.max():,.0f}")

    results: dict = {"rows_raw": int(len(raw)), "rows_used": int(len(df)),
                     "n_features": int(X.shape[1]), "train_rows": int(len(X_train)), "test_rows": int(len(X_test))}

    # --- Assignment 1: simple Linear Regression, price from living area ----------
    area = simple_area_model().fit(X_train[["GrLivArea"]], y_train)
    area_pred = area.predict(X_test[["GrLivArea"]])
    results["assignment1_area_only"] = {
        **regression_metrics(y_test, area_pred),
        "intercept": float(area.intercept_), "price_per_sqft": float(area.coef_[0]),
    }

    # --- Mini Project 2: full-feature Linear Regression ----------------------------
    full = full_linear_model().fit(X_train, y_train)
    full_pred = full.predict(X_test)
    results["mini_project_full_linear"] = {
        **regression_metrics(y_test, full_pred),
        "train_r2": float(full.score(X_train, y_train)),
    }

    # --- improvement: log-price target ----------------------------------------------
    logm = log_target_linear_model().fit(X_train, y_train)
    log_pred = logm.predict(X_test)
    results["linear_log_target"] = {**regression_metrics(y_test, log_pred), "train_r2": float(logm.score(X_train, y_train))}

    # --- comparison model: Random Forest ----------------------------------------------
    rf = random_forest_model().fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    results["random_forest"] = {**regression_metrics(y_test, rf_pred), "train_r2": float(rf.score(X_train, y_train))}

    # --- compact model for the CLI ------------------------------------------------------
    comp = compact_model().fit(X_train[COMPACT_FEATURES], y_train)
    comp_pred = comp.predict(X_test[COMPACT_FEATURES])
    results["compact_6_features"] = {
        **regression_metrics(y_test, comp_pred),
        "coefficients": {f: round(float(c), 2) for f, c in zip(COMPACT_FEATURES, comp.coef_)},
        "intercept": round(float(comp.intercept_), 2),
    }

    if verbose:
        print("\nR\u00b2 / RMSE on the held-out test set:")
        for key, label in [("assignment1_area_only", "Assignment 1: price ~ living area"),
                           ("compact_6_features", "Compact model (6 features)"),
                           ("mini_project_full_linear", "MINI PROJECT: Linear Regression, all features"),
                           ("linear_log_target", "Linear Regression, log-price target"),
                           ("random_forest", "Random Forest (comparison)")]:
            r = results[key]
            print(f"  {label:<48} R2={r['r2']:.3f}  RMSE=${r['rmse']:>9,.0f}  MAE=${r['mae']:>9,.0f}")
        a = results["assignment1_area_only"]
        print(f"\nAssignment 1 reading: each extra square foot adds about ${a['price_per_sqft']:.0f} to the predicted price.")
        print(f"Full model train R2 = {results['mini_project_full_linear']['train_r2']:.3f} vs test R2 = "
              f"{results['mini_project_full_linear']['r2']:.3f} (a big gap would signal overfitting)")

    # --- save predictions + figures --------------------------------------------------
    out = X_test[["GrLivArea", "OverallQual", "YearBuilt"]].copy()
    out.insert(0, "Id", df.loc[X_test.index, "Id"].values)
    out["ActualSalePrice"] = y_test.values
    out["PredictedSalePrice"] = np.round(full_pred, 0)
    out["Error"] = np.round(out["PredictedSalePrice"] - out["ActualSalePrice"], 0)
    out.to_csv(HOUSE_PREDICTIONS, index=False)

    viz.plot_predicted_vs_actual(y_test, full_pred, FIG_DIR / "house_predicted_vs_actual.png",
                                 r2=results["mini_project_full_linear"]["r2"])
    viz.plot_predicted_vs_actual(y_test, log_pred, FIG_DIR / "house_predicted_vs_actual_log_target.png",
                                 r2=results["linear_log_target"]["r2"],
                                 title="Linear Regression with log-price target (test set)")
    viz.plot_predicted_vs_actual(y_test, area_pred, FIG_DIR / "house_assignment1_area_only.png",
                                 r2=results["assignment1_area_only"]["r2"],
                                 title="Assignment 1: price from living area only")
    viz.plot_residuals(y_test, full_pred, FIG_DIR / "house_residuals.png")
    names = ["Area only", "6 features", "Full linear", "Full linear\n(log target)", "Random Forest"]
    r2s = [results[k]["r2"] for k in ("assignment1_area_only", "compact_6_features", "mini_project_full_linear",
                                       "linear_log_target", "random_forest")]
    viz.plot_model_comparison(names, r2s, FIG_DIR / "house_model_comparison.png", "R\u00b2 on test set",
                              "House price models compared (higher is better)", ylim=(0, 1.05))

    importances = pd.Series(rf.named_steps["model"].feature_importances_,
                            index=rf.named_steps["prep"].get_feature_names_out())
    top = importances.sort_values(ascending=False).head(10)
    top.index = [i.split("__", 1)[-1] for i in top.index]
    viz.plot_feature_importance(top, FIG_DIR / "house_top_features.png",
                                "Top 10 features (Random Forest importance)", "importance")
    results["top_features_random_forest"] = {k: round(float(v), 4) for k, v in top.items()}

    (REPORT_DIR / "house_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if verbose:
        print(f"\nTop drivers of price (Random Forest): {list(top.index[:5])}")
        print(f"Predictions saved -> {HOUSE_PREDICTIONS}")
        print(f"Figures saved -> {FIG_DIR}")
    return results


# --------------------------------------------------------------------------- predict
def predict_price(overall_qual: float = 6, gr_liv_area: float = 1500, garage_cars: float = 2,
                  total_bsmt_sf: float = 1000, year_built: float = 1990, full_bath: float = 2) -> float:
    """Predict SalePrice (in dollars) for one house with the compact 6-feature model."""
    if not 1 <= overall_qual <= 10:
        raise ValueError("quality must be between 1 and 10")
    if gr_liv_area <= 0:
        raise ValueError("living area must be a positive number of square feet")
    if not 1800 <= year_built <= 2030:
        raise ValueError("year built must be between 1800 and 2030")
    if min(garage_cars, total_bsmt_sf, full_bath) < 0:
        raise ValueError("garage, basement and bathroom values cannot be negative")

    X, y = features_and_target(load_house_data())
    X_train, _, y_train, _ = split_data(X, y)
    model = compact_model().fit(X_train[COMPACT_FEATURES], y_train)
    row = pd.DataFrame([[overall_qual, gr_liv_area, garage_cars, total_bsmt_sf, year_built, full_bath]],
                       columns=COMPACT_FEATURES)
    return float(max(model.predict(row)[0], 0.0))


if __name__ == "__main__":
    run()

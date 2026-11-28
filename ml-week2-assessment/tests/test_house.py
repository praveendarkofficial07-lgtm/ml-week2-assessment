import numpy as np
import pandas as pd
import pytest

from src import house_project as hp
from src.metrics import regression_metrics
from src.preprocessing import build_house_preprocessor, remove_house_outliers, split_data


@pytest.fixture(scope="module")
def data():
    df = hp.load_house_data()
    X, y = hp.features_and_target(df)
    return split_data(X, y)


def test_dataset_is_the_kaggle_train_file():
    raw = hp.load_house_data(remove_outliers=False)
    assert raw.shape == (1460, 81)
    assert round(raw["SalePrice"].mean()) == 180921


def test_outliers_removed():
    raw = hp.load_house_data(remove_outliers=False)
    clean = remove_house_outliers(raw)
    assert len(raw) - len(clean) == 2
    assert not ((clean["GrLivArea"] > 4000) & (clean["SalePrice"] < 300_000)).any()


def test_preprocessor_output_has_no_missing_values(data):
    X_train, X_test, _, _ = data
    prep = build_house_preprocessor().fit(X_train)
    out = prep.transform(X_test)
    assert not np.isnan(out).any()
    assert out.shape[0] == len(X_test)


def test_regression_metrics_known_values():
    m = regression_metrics([1, 2, 3], [1, 2, 4])
    assert m["mse"] == pytest.approx(1 / 3)
    assert m["mae"] == pytest.approx(1 / 3)
    assert regression_metrics([1, 2, 3], [1, 2, 3])["r2"] == 1.0


def test_full_linear_model_r2(data):
    X_train, X_test, y_train, y_test = data
    model = hp.full_linear_model().fit(X_train, y_train)
    assert regression_metrics(y_test, model.predict(X_test))["r2"] > 0.80


def test_log_target_model_beats_threshold_and_is_positive(data):
    X_train, X_test, y_train, y_test = data
    model = hp.log_target_linear_model().fit(X_train, y_train)
    pred = model.predict(X_test)
    assert (pred > 0).all()
    assert regression_metrics(y_test, pred)["r2"] > 0.85


def test_area_only_model_has_positive_slope(data):
    X_train, _, y_train, _ = data
    model = hp.simple_area_model().fit(X_train[["GrLivArea"]], y_train)
    assert model.coef_[0] > 50  # dollars per sq ft


def test_predict_price_behaves_sensibly():
    low = hp.predict_price(overall_qual=4, gr_liv_area=900)
    high = hp.predict_price(overall_qual=9, gr_liv_area=2800)
    assert 30_000 < low < high < 800_000


@pytest.mark.parametrize("kwargs", [{"overall_qual": 0}, {"overall_qual": 11}, {"gr_liv_area": -1},
                                    {"year_built": 1500}, {"garage_cars": -1}])
def test_predict_price_validates_input(kwargs):
    with pytest.raises(ValueError):
        hp.predict_price(**kwargs)

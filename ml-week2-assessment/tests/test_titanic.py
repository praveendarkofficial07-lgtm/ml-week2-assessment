import numpy as np
import pytest

from src import titanic_models as tm
from src.metrics import classification_metrics
from src.preprocessing import split_data, titanic_xy


@pytest.fixture(scope="module")
def data():
    clean = tm.load_clean_titanic(save=False)
    X, y = titanic_xy(clean)
    return split_data(X, y, stratify=y)


def test_clean_titanic_is_numeric_and_complete():
    clean = tm.load_clean_titanic(save=False)
    assert len(clean) == 891
    assert clean.isna().sum().sum() == 0
    assert not clean.select_dtypes(exclude="number").columns.tolist()


def test_logistic_regression_beats_baseline(data):
    X_train, X_test, y_train, y_test = data
    model = tm.logistic_model().fit(X_train, y_train)
    m = classification_metrics(y_test, model.predict(X_test))
    assert m["accuracy"] > 0.75
    assert m["accuracy"] > 1 - y_test.mean()  # better than always predicting "died"


def test_confusion_matrix_adds_up(data):
    X_train, X_test, y_train, y_test = data
    m = classification_metrics(y_test, tm.logistic_model().fit(X_train, y_train).predict(X_test))
    assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == len(y_test)
    assert m["tp"] + m["fn"] == int(y_test.sum())
    assert m["accuracy"] == pytest.approx((m["tn"] + m["tp"]) / len(y_test))


def test_all_four_classifiers_train_and_predict(data):
    X_train, X_test, y_train, y_test = data
    for model in (tm.logistic_model(), tm.tree_model(), tm.knn_model(), tm.forest_model()):
        acc = model.fit(X_train, y_train).score(X_test, y_test)
        assert 0.65 < acc < 0.95


def test_unlimited_tree_overfits(data):
    X_train, X_test, y_train, y_test = data
    tree = tm.tree_model().fit(X_train, y_train)
    assert tree.score(X_train, y_train) > 0.95
    assert tree.score(X_train, y_train) - tree.score(X_test, y_test) > 0.10


def test_depth_tuning_table_and_choice(data):
    X_train, X_test, y_train, y_test = data
    table, best = tm.tune_max_depth(X_train, y_train, X_test, y_test, depths=range(1, 9))
    assert list(table["max_depth"]) == list(range(1, 9))
    assert 1 <= best <= 8
    assert table["train_accuracy"].is_monotonic_increasing  # deeper trees always fit training data better
    assert best < 8  # simplest-within-one-SE rule should not pick the deepest tree here

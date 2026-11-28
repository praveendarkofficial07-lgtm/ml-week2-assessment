"""Preprocessing used by both Week 2 projects.

* ``clean_titanic``  - same cleaning as Week 1 (median Age, mode Embarked, encoders).
* ``build_house_preprocessor`` - a scikit-learn ColumnTransformer for the Ames house data.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from .config import RANDOM_STATE, TEST_SIZE


def split_data(X, y, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE, stratify=None):
    """Train/test split wrapper with project-wide defaults."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)


# --------------------------------------------------------------------------- #
# Titanic (needed for Assignment 2 and the classification practice set)
# --------------------------------------------------------------------------- #
def clean_titanic(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a fully numeric, gap-free Titanic table ready for modelling.

    Cabin -> HasCabin flag | Age -> median | Embarked -> mode, one-hot |
    Sex -> LabelEncoder | FamilySize / IsAlone added | Name, Ticket dropped.
    """
    df = raw.copy()
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df = df.drop(columns=["Cabin", "Name", "Ticket"])

    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode().iloc[0])

    df["Sex_encoded"] = LabelEncoder().fit_transform(df["Sex"].astype(str))  # female=0, male=1
    df = df.drop(columns=["Sex"])
    df = pd.get_dummies(df, columns=["Embarked"], dtype=int)

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    return df


def titanic_xy(clean: pd.DataFrame):
    """Split the cleaned Titanic frame into features X and target y (Survived)."""
    return clean.drop(columns=["PassengerId", "Survived"]), clean["Survived"]


# --------------------------------------------------------------------------- #
# House prices (Ames, Iowa - Kaggle "House Prices" competition data)
# --------------------------------------------------------------------------- #
def remove_house_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the 2 documented outliers (very large living area, very low price).

    The dataset's author (Dean De Cock) recommends removing houses with GrLivArea > 4000
    that sold for under $300k; they pull a straight-line fit badly off course.
    """
    mask = (df["GrLivArea"] > 4000) & (df["SalePrice"] < 300_000)
    return df.loc[~mask].reset_index(drop=True)


def build_house_preprocessor() -> ColumnTransformer:
    """Numeric columns: median impute + standardise. Text columns: fill 'None' + one-hot.

    In this dataset a missing text value usually means "the house does not have this
    feature" (no pool, no alley...), so 'None' is a meaningful category, not a guess.
    """
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="None")),
            # min_frequency groups categories seen < 10 times into one "infrequent" bucket. Without it a
            # category that appears once (e.g. PoolQC=Gd) gets a huge coefficient and ruins test predictions.
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include="number")),
            ("cat", categorical, make_column_selector(dtype_exclude="number")),
        ]
    )

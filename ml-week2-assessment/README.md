# Week 2 - Supervised Learning: Regression & Classification (Assessment Project)

**Course:** Machine Learning & AI (SkillNexis) - Week 2
**Author:** Praveen

A complete, tested Python project covering every Week 2 requirement: Linear Regression and Logistic Regression,
Decision Tree, Random Forest and KNN, plus the accuracy metrics MSE, R2 and the confusion matrix.
The headline deliverable is **Mini Project 2 - House Price Prediction Model** on the Kaggle House Prices data.

---

## 1. Requirement checklist

| Course requirement | Where it is done | Run it with |
|---|---|---|
| **Assignment 1** - Linear Regression on housing data (predict price) | `src/assignments.py` -> `assignment_1` | `python main.py assignments` |
| **Assignment 2** - Logistic Regression on Titanic (survival) | `src/assignments.py` -> `assignment_2` | `python main.py assignments` |
| **Mini Project 2** - train Linear Regression | `src/house_project.py` -> `full_linear_model` | `python main.py house` |
| Predict house prices | `data/processed/house_test_predictions.csv`, `python main.py predict` | `python main.py house` |
| Evaluate R2 score | printed + `outputs/reports/house_results.json` | `python main.py house` |
| Plot predicted vs actual | `outputs/figures/house_predicted_vs_actual.png` | `python main.py house` |
| **Practice Q1** - logistic regression on Titanic | `src/titanic_models.py` -> `logistic_model` | `python main.py titanic` |
| **Practice Q2** - confusion matrix + accuracy | `outputs/figures/titanic_logistic_confusion_matrix.png` | `python main.py titanic` |
| **Practice Q3** - DecisionTree vs KNN accuracy | comparison table + `titanic_model_comparison.png` | `python main.py titanic` |
| **Practice Q4** - tune `max_depth`, note difference | `tune_max_depth`, `titanic_max_depth_tuning.png` | `python main.py titanic` |
| Topics: Random Forest, MSE, R2, confusion matrix | `random_forest_model`, `forest_model`, `src/metrics.py` | `python -m pytest` |

Extras: a log-price Linear Regression, a Random Forest comparison, feature-importance charts, residual plots,
a `predict` command, 24 automated tests, and an auto-generated `outputs/reports/RESULTS.md`.

---

## 2. Quick start on macOS

Requires **Python 3.9+** (`python3 --version`).

### Option A - one command
```bash
cd ml-week2-assessment
chmod +x run_all.sh
./run_all.sh
```

### Option B - step by step
```bash
cd ml-week2-assessment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python -m pytest              # 24 tests (about 15 seconds)
python main.py all            # run everything
```
If pip says "No matching distribution found", add `-i https://pypi.org/simple` to the install command.

### Useful commands
```bash
python main.py assignments                                   # Assignments 1 and 2
python main.py house                                         # Mini Project 2
python main.py titanic                                       # classification practice set Q1-Q4
python main.py predict --quality 7 --area 1800 --garage 2 --basement 900 --year 2005 --baths 2
python main.py predict                                       # default house
open outputs/figures                                         # view charts in Finder
```

---

## 3. Project structure

```
ml-week2-assessment/
├── main.py                    # CLI entry point
├── run_all.sh                 # macOS/Linux: venv + install + test + run
├── requirements.txt
├── pytest.ini
├── data/
│   ├── raw/house_prices_train.csv   # Kaggle House Prices train set (1460 houses, 81 columns)
│   ├── raw/titanic.csv              # Kaggle Titanic train set (891 passengers)
│   └── processed/                   # OUTPUT: titanic_cleaned.csv, house_test_predictions.csv
├── src/
│   ├── config.py              # paths and constants
│   ├── data_loader.py         # load_csv, summarize
│   ├── preprocessing.py       # house ColumnTransformer, Titanic cleaning, split
│   ├── metrics.py             # MSE / RMSE / MAE / R2, confusion matrix, precision, recall, F1
│   ├── house_project.py       # Assignment 1 model + Mini Project 2
│   ├── titanic_models.py      # Assignment 2 + practice Q1-Q4 + Random Forest
│   ├── assignments.py         # quick runners for the two assignments
│   └── visualization.py       # all charts
├── tests/                     # pytest suite (24 tests)
└── outputs/
    ├── figures/               # 13 PNG charts
    └── reports/               # RESULTS.md, JSON, CSV tuning table
```

---

## 4. Mini Project 2 - how the house model works

1. **Data:** 1460 Ames, Iowa houses, 79 features (36 numeric, 43 text), target `SalePrice`.
2. **Outliers:** two houses with huge living area but low price are removed (the dataset author recommends
   this). 1458 rows remain. 80/20 train/test split with a fixed seed.
3. **Preprocessing** (`build_house_preprocessor`): numeric columns get median imputation and standardisation;
   text columns get a `"None"` fill (a missing value usually means the house lacks that feature, e.g. no pool)
   and one-hot encoding. Categories seen fewer than 10 times are grouped into one bucket. Without this, a
   category that appears once (PoolQC=Gd) gets a huge coefficient: before the fix, one test house was predicted
   at -$761,000 and the test R2 fell to 0.35.
4. **Model:** `LinearRegression` on all features, then evaluated on the held-out 20%.

### Results (test set, 292 houses)

| Model | R2 | RMSE | MAE |
|---|---|---|---|
| Assignment 1: price from living area only | 0.49 | $52,993 | $37,694 |
| Linear Regression, 6 key features (used by `predict`) | 0.82 | $31,828 | $24,361 |
| **Mini Project 2: Linear Regression, all features** | **0.87** | **$26,537** | **$18,103** |
| Linear Regression, log-price target | 0.92 | $21,588 | $14,827 |
| Random Forest (comparison) | 0.89 | $24,269 | $16,933 |

Reading the numbers:
* R2 = 0.87 means the model explains about 87% of the variation in house prices it has not seen.
* Train R2 is 0.94 vs test 0.87, so some overfitting but not severe.
* Living area alone explains less than half the variation; overall quality (`OverallQual`) and living area
  (`GrLivArea`) are the top two price drivers.
* The predicted-vs-actual chart has one negative price prediction. That is a known weakness of a straight-line
  model on right-skewed prices. Training on log(price) removes it and raises R2 to 0.92.

---

## 5. Titanic classification (Assignment 2 + practice set)

Same cleaning as Week 1 (median Age, mode Embarked, LabelEncoder for Sex, one-hot Embarked, `HasCabin`,
`FamilySize`, `IsAlone`). Stratified 80/20 split: 712 train, 179 test. Always predicting "died" scores 61.5%.

| Model | Train | Test | 5-fold CV |
|---|---|---|---|
| Logistic Regression | 80.6% | 80.4% | 79.8% |
| Decision Tree (no limit, depth 16) | 98.3% | 72.6% | 77.3% |
| KNN (k=5, scaled features) | 85.5% | 78.8% | 80.0% |
| Random Forest (200 trees) | 98.3% | 78.2% | 81.5% |

**Logistic Regression confusion matrix** (rows actual, columns predicted): 94 true negatives, 16 false positives,
19 false negatives, 50 true positives. Accuracy 80.4%, precision 75.8%, recall 72.5%.

**Q4 - tuning `max_depth`:** the untuned tree reaches 98% on training data but only 72.6% on the test set. That
gap is overfitting: it memorises the training passengers. Depth is chosen using cross-validation on the
*training* data only (the shallowest depth within one standard error of the best), so the test set is never used for
the choice. That picks `max_depth = 3`: train 82.9%, test 80.4%, a gain of about 8 points over the unlimited tree.

Be careful when interpreting the comparison: the test set has only 179 passengers, so one passenger is 0.56 points
and differences of 1-2 points between models are noise. The 5-fold CV column is the more reliable guide, and it
shows Logistic Regression, KNN and Random Forest are all roughly equal at about 80%, while the unlimited tree is
clearly worse.

---

## 6. Concepts covered

* **Linear Regression** - predict a number; fitted by minimising squared error. **R2** is the share of variance
  explained; **MSE/RMSE/MAE** measure error size in price units.
* **Logistic Regression** - predict a probability of class 1 (survived) with a sigmoid, then threshold at 0.5.
* **Confusion matrix** - TN, FP, FN, TP; accuracy = (TN+TP)/total, precision = TP/(TP+FP), recall = TP/(TP+FN).
* **Decision Tree** - splits the data with if/else questions; very flexible, so it overfits unless depth is limited.
* **Random Forest** - many trees on random subsets, averaged; reduces the variance of a single tree.
* **KNN** - classifies by the majority of the k nearest points; needs scaled features because it uses distances.
* **Train/test split and cross-validation** - never judge a model on data it was trained on.

---

## 7. Data sources

* `titanic.csv` - Kaggle Titanic `train.csv`.
* `house_prices_train.csv` - the Kaggle House Prices `train.csv` (1460 rows, 81 columns; mean SalePrice $180,921,
  matching the competition file). It was copied from a public GitHub mirror because Kaggle requires a login.
  If you prefer, download it yourself from Kaggle and save it over `data/raw/house_prices_train.csv`.

---

## 8. Push to GitHub from macOS

```bash
cd ml-week2-assessment
git init
git add .
git commit -m "Week 2 ML assessment: house price prediction + Titanic classification"
git branch -M main
```
Create an **empty public** repository on github.com (no README, no .gitignore), then:
```bash
git remote add origin https://github.com/<your-username>/ml-week2-assessment.git
git push -u origin main
```
Use a Personal Access Token as the password, or the GitHub CLI:
```bash
brew install gh
gh auth login
gh repo create ml-week2-assessment --public --source=. --remote=origin --push
```
Submit `https://github.com/<your-username>/ml-week2-assessment` in the submission box.

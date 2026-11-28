"""Central place for paths and constants so every module agrees on them."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figures"
REPORT_DIR = ROOT / "outputs" / "reports"

HOUSE_RAW = DATA_RAW / "house_prices_train.csv"   # Kaggle "House Prices" train.csv (1460 rows)
TITANIC_RAW = DATA_RAW / "titanic.csv"            # Kaggle Titanic train.csv (891 rows)
TITANIC_CLEAN = DATA_PROCESSED / "titanic_cleaned.csv"
HOUSE_PREDICTIONS = DATA_PROCESSED / "house_test_predictions.csv"

RANDOM_STATE = 42   # reproducible splits and models
TEST_SIZE = 0.2     # 80 / 20 train-test split


def ensure_dirs() -> None:
    """Create output folders if they do not exist yet."""
    for folder in (DATA_RAW, DATA_PROCESSED, FIG_DIR, REPORT_DIR):
        folder.mkdir(parents=True, exist_ok=True)

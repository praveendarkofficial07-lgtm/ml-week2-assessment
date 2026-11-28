from main import main
from src.config import HOUSE_PREDICTIONS, REPORT_DIR, TITANIC_CLEAN


def test_predict_command(capsys):
    assert main(["predict", "--quality", "7", "--area", "1800"]) == 0
    assert "Predicted sale price" in capsys.readouterr().out


def test_predict_rejects_bad_input():
    assert main(["predict", "--quality", "15"]) == 1


def test_assignments_command(capsys):
    assert main(["assignments"]) == 0
    out = capsys.readouterr().out
    assert "ASSIGNMENT 1" in out and "ASSIGNMENT 2" in out


def test_house_command_writes_outputs():
    assert main(["house"]) == 0
    assert HOUSE_PREDICTIONS.exists()
    assert (REPORT_DIR / "house_results.json").exists()


def test_titanic_command_writes_clean_csv():
    assert main(["titanic"]) == 0
    assert TITANIC_CLEAN.exists()

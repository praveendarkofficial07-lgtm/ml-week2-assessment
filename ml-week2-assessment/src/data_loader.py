"""Assignment 1 helpers: load a CSV with pandas and summarise it."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV file, with a clear error if it is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Make sure you run commands from the project root folder."
        )
    return pd.read_csv(path)


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a table of missing-value counts and percentages (only columns with gaps)."""
    counts = df.isna().sum()
    report = pd.DataFrame(
        {
            "missing": counts,
            "percent": (counts / len(df) * 100).round(2),
        }
    )
    return report[report["missing"] > 0].sort_values("missing", ascending=False)


def summarize(df: pd.DataFrame, name: str = "dataset") -> str:
    """Build a text summary using .head(), .info(), .describe() and missing values."""
    buffer = io.StringIO()
    df.info(buf=buffer)

    missing = missing_report(df)
    missing_text = missing.to_string() if not missing.empty else "No missing values."

    parts = [
        f"===== {name.upper()} SUMMARY =====",
        f"Shape: {df.shape[0]} rows x {df.shape[1]} columns",
        "",
        "--- First 5 rows ---",
        df.head().to_string(),
        "",
        "--- .info() ---",
        buffer.getvalue().rstrip(),
        "",
        "--- .describe() ---",
        df.describe().to_string(),
        "",
        "--- Missing values ---",
        missing_text,
    ]
    return "\n".join(parts)

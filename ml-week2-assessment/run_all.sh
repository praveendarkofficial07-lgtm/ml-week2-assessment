#!/usr/bin/env bash
# One-command setup + test + run for macOS / Linux.
# Usage:  chmod +x run_all.sh && ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

echo "==> Creating virtual environment (.venv)"
python3 -m venv .venv
source .venv/bin/activate

echo "==> Installing requirements"
python -m pip install --upgrade pip -q
python -m pip install -r requirements.txt -q

echo "==> Running unit tests"
python -m pytest

echo "==> Running the full project"
python main.py all

echo
echo "Done. Check outputs/figures/*.png and outputs/reports/RESULTS.md"

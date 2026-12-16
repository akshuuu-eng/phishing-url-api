#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

echo "=== Phishing URL Detection API Installer ==="

if ! command -v python3 >/dev/null 2>&1; then
    echo "Error: python3 is not installed. Please install Python 3.10+ and re-run."
    exit 1
fi

PY_VER=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Found Python $PY_VER"

if [ ! -d ".venv" ]; then
    echo "Creating virtual environment in .venv..."
    python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "Upgrading pip and installing dependencies..."
python -m pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "Installation complete!"
echo "To run the API locally:"
echo "  source .venv/bin/activate"
echo "  ./start.sh"
echo "Or:"
echo "  uvicorn main:app --reload --port 8000"

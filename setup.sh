#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "Creating virtual environment..."
python3 -m venv .venv
echo "Upgrading pip..."
.venv/bin/python -m pip install --upgrade pip
echo "Installing dependencies..."
.venv/bin/pip install -r requirements.txt
echo
echo "Setup complete. Run: ./run.sh"

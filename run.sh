#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ -x ".venv/bin/streamlit" ]; then
  exec ".venv/bin/streamlit" run app.py "$@"
else
  exec streamlit run app.py "$@"
fi

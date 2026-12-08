#!/bin/bash
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_STREAMLIT="$DIR/../.venv/bin/streamlit"

if [ -f "$VENV_STREAMLIT" ]; then
    "$VENV_STREAMLIT" run "$DIR/app_RAG_ENSET_v2.py"
else
    streamlit run "$DIR/app_RAG_ENSET_v2.py"
fi

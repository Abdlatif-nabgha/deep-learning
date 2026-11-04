#!/bin/bash
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_STREAMLIT="$DIR/../.venv/bin/streamlit"

if [ -f "$VENV_STREAMLIT" ]; then
    "$VENV_STREAMLIT" run "$DIR/streamlit_cnn_fruits.py"
else
    streamlit run "$DIR/streamlit_cnn_fruits.py"
fi


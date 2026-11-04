#!/bin/bash
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_STREAMLIT="$DIR/../.venv/bin/streamlit"

if [ -f "$VENV_STREAMLIT" ]; then
    "$VENV_STREAMLIT" run "$DIR/TP_CNN_Classification_Images.py"
else
    streamlit run "$DIR/TP_CNN_Classification_Images.py"
fi


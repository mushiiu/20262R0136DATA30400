#!/bin/bash
# Reproduces the final Kaggle submission end-to-end. Put the 4 data files in ./data first.
set -e
pip install -r requirements.txt
python src/inspect_data.py
python src/bm25_baseline.py            # Day 1: lexical baseline + candidates
# Day 2+: steps are added here as we build them

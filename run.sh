#!/bin/bash
# Reproduces the final submission end-to-end. Place the data files in ./data first.
set -e
pip install -r requirements.txt
python src/inspect_data.py
python src/bm25_baseline.py
python src/train_biencoder.py --tag dense_zeroshot --epochs 0
python src/train_biencoder.py --tag dense_ft --epochs 3

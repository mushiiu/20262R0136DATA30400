#!/bin/bash
# Reproduces all experiments and the final submission. Place the data files in ./data first.
#
#   bash run.sh                  full pipeline: trains every model (about 20 GPU hours on one L4)
#   SKIP_TRAIN=1 bash run.sh     inference only: downloads the trained checkpoints (about 5 GPU hours)
#
# CKPT_ZIP=<path> uses a local copy of final_checkpoints.zip instead of downloading it.
set -e
CKPT_URL="https://drive.google.com/file/d/18cd9lIFrxyRK8vLKankOiX2ezQCaqn_m/view?usp=sharing"
mkdir -p outputs checkpoints figures
pip install -q -r requirements.txt

RERANK_ARGS="--cand hybrid_dense_ft8 --dense_tag dense_ft8 --top_k 50 --n_neg 15 --max_jacc 0.6 --bs 2 --accum 4"

if [ "${SKIP_TRAIN:-0}" = "1" ]; then
    # trained bi-encoder and reranker, plus the cached training-split candidates used for negatives
    if [ -n "$CKPT_ZIP" ] && [ -f "$CKPT_ZIP" ]; then
        cp "$CKPT_ZIP" final_checkpoints.zip
    else
        gdown --fuzzy "$CKPT_URL" -O final_checkpoints.zip
    fi
    unzip -o -q final_checkpoints.zip

    # stage 1: BM25 candidates
    python src/bm25_baseline.py
    # stage 2: dense candidates from the trained bi-encoder (no training)
    python src/train_biencoder.py --tag dense_ft8 --epochs 0 --init checkpoints/dense_ft8
    # stage 3: hybrid fusion
    python src/hybrid.py --dense_tag dense_ft8
    # stage 4: cross-encoder reranking with the trained reranker
    python src/rerank.py $RERANK_ARGS --tag ce_deberta --predict_only
else
    python src/inspect_data.py

    # stage 1: BM25 baseline
    python src/bm25_baseline.py

    # stage 2: bi-encoder (zero-shot, fine-tuning, batch-size control, hard negatives, longer training)
    python src/train_biencoder.py --tag dense_zeroshot --epochs 0
    python src/train_biencoder.py --tag dense_ft --epochs 3 --batch_size 64
    python src/train_biencoder.py --tag dense_ft_bs32 --epochs 3 --batch_size 32
    python src/train_biencoder.py --tag dense_hn --epochs 3 --batch_size 32 --hard_neg   # also caches BM25 training-split candidates
    python src/train_biencoder.py --tag dense_ft5 --epochs 5 --batch_size 64
    python src/train_biencoder.py --tag dense_ft8 --epochs 8 --batch_size 64

    # stage 3: hybrid fusion of BM25 and dense scores
    python src/hybrid.py --dense_tag dense_ft8

    # category classifier with LabelGCN (ablation); also caches review-group embeddings used for negatives
    python src/category_gcn.py --dense_tag dense_ft8

    # stage 4: cross-encoder rerankers and their ensemble
    python src/rerank.py $RERANK_ARGS --tag ce_deberta --epochs 2
    python src/rerank.py $RERANK_ARGS --tag ce_bert --model bert-base-uncased --epochs 1
    python src/ensemble.py

    # figures
    python src/plot_curves.py
    python src/visualize_tsne.py --models zero-shot=microsoft/mpnet-base fine-tuned=checkpoints/dense_ft8
fi

python src/plot_stages.py

# final submission: single DeBERTa reranker over the hybrid top-50
cp outputs/submission_ce_deberta.csv 2023320336_final.csv
echo "wrote 2023320336_final.csv"

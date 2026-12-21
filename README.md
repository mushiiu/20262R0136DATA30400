# DATA304 Final Project: Which Product Are These Reviews About?

Given 5 reviews of one product, retrieve the product among 50,000 catalog items (metric: Recall@10).

**Final system:** BM25 + fine-tuned bi-encoder hybrid retrieval, then a DeBERTa-v3 cross-encoder reranker over the hybrid top-50.
**Validation Recall@10 0.718, Kaggle public Recall@10 0.7469.**

## Setup
```bash
git clone https://github.com/mushiiu/20262R0136DATA30400.git
cd 20262R0136DATA30400
pip install -r requirements.txt
# put catalog.json, train_gold.json, test_queries.json, category_taxonomy.txt into ./data/
```

## Reproduce
```bash
bash run.sh                 # full pipeline: trains every model (about 20 GPU hours on one NVIDIA L4)
SKIP_TRAIN=1 bash run.sh    # inference only with the trained checkpoints (about 5 GPU hours)
```
Both write the final submission to `2023320336_final.csv` (a copy of `outputs/submission_ce_deberta.csv`).
Validation results of every run are appended to `outputs/experiment_log.txt`.

## Pipeline
| Stage | Script | What it does |
|---|---|---|
| 0 | `src/inspect_data.py` | Data statistics and sanity checks |
| 1 | `src/bm25_baseline.py` | BM25 (k1 1.2, b 0.75) over title, store, features and description; top-100 candidates |
| 2 | `src/train_biencoder.py` | mpnet-base bi-encoder: each review encoded separately and averaged; list-wise contrastive loss with in-batch negatives (tau 0.05); top-200 candidates |
| 3 | `src/hybrid.py` | Per-query min-max fusion of BM25 and dense scores (alpha 0.8, chosen on validation; RRF compared) |
| - | `src/taxonomy.py`, `src/category_gcn.py` | Category classifier with label embeddings refined by a LabelGCN over the taxonomy (ablation, no gain) |
| 4 | `src/rerank.py` | deberta-v3-base cross-encoder over the hybrid top-50; list-wise softmax loss over 1 positive + 15 hard negatives (near-duplicate titles filtered); final score = CE score + beta x hybrid score (beta 1.0) |
| - | `src/ensemble.py` | Ensemble of the DeBERTa and BERT rerankers (ablation, no gain on Kaggle) |
| - | `src/plot_curves.py`, `src/visualize_tsne.py`, `src/plot_stages.py` | Figures in `figures/` |

## Results
| Method | Val R@10 | Kaggle R@10 |
|---|---|---|
| BM25 | 0.318 | 0.3555 |
| Dense zero-shot (mpnet-base) | 0.010 | 0.0092 |
| Bi-encoder fine-tuned, 8 epochs | see log | 0.6016 |
| Hybrid BM25 + dense | 0.606 | 0.6249 |
| **Cross-encoder reranker (final)** | **0.718** | **0.7469** |

Validation = 2,000 training groups held out with seed 42.

## Large files
Trained checkpoints (`checkpoints/dense_ft8`, `checkpoints/ce_deberta`) and the cached training-split candidates are in
`final_checkpoints.zip`: <https://drive.google.com/file/d/18cd9lIFrxyRK8vLKankOiX2ezQCaqn_m/view?usp=sharing>.
`SKIP_TRAIN=1 bash run.sh` downloads it automatically.

## Reproducibility
- All scripts fix seeds (`random`, `numpy`, `torch`, `torch.cuda`) to 42.
- Backbones are plain pretrained models (`microsoft/mpnet-base`, `microsoft/deberta-v3-base`, `bert-base-uncased`) fine-tuned only on the provided training data. No external data.
- No LLM API calls are used.
- Hardware used: AWS SageMaker `ml.g6.2xlarge` (NVIDIA L4 24 GB).

# DATA304 Final Project — Which Product Are These Reviews About?

Match 5 user reviews to one of 50,000 catalog products (metric: Recall@10).

## Setup
```bash
git clone https://github.com/<YOUR_GITHUB_ID>/20262R0136DATA30400.git
cd 20262R0136DATA30400
pip install -r requirements.txt
# put catalog.json, train_gold.json, test_queries.json, category_taxonomy.txt into ./data/
```

## Reproduce the final submission
```bash
bash run.sh
```
The final file is written to `outputs/` (rename to `<studentID>_final.csv` for Kaggle).

## Pipeline
| Step | Script | What it does |
|---|---|---|
| 1 | `src/inspect_data.py` | Data statistics / sanity checks |
| 2 | `src/bm25_baseline.py` | BM25 lexical retrieval, top-100 candidates |
| 3 | `src/train_biencoder.py` | Dense bi-encoder (mpnet-base): zero-shot and contrastive fine-tuning |

## Large files
Trained checkpoints (if any) are hosted at: <Google Drive link — add later>

## Reproducibility
All scripts fix seeds (`random`, `numpy`, `torch`, `torch.cuda`) to 42.
No external LLM API calls are used. (If any are added, prompts/outputs are stored in `llm_logs/`.)

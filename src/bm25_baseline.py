"""BM25 lexical retrieval baseline. Query = concatenation of the 5 reviews, document = product metadata.

Outputs
  outputs/bm25_val_top100.npy, outputs/bm25_test_top100.npy  (catalog row indices, used as candidates for later stages)
  outputs/submission_bm25.csv
"""
import argparse
import os

import numpy as np

from utils import (OUT_DIR, bm25_search, drop_rows, excluded_rows, load_all, query_text, report,
                   set_seed, train_val_split, write_submission)

p = argparse.ArgumentParser()
p.add_argument("--k1", type=float, default=1.2)
p.add_argument("--b", type=float, default=0.75)
p.add_argument("--topk", type=int, default=100)
args = p.parse_args()

set_seed(42)
catalog, train, test, _ = load_all()
tr, val = train_val_split(train)
cat_ids = np.array([c["item_id"] for c in catalog])
os.makedirs(OUT_DIR, exist_ok=True)

v_idx, v_sc = bm25_search(catalog, [query_text(t) for t in val], args.topk, args.k1, args.b)
gold = [t["item_id"] for t in val]
report(f"BM25 k1={args.k1} b={args.b} (val)", [list(cat_ids[r]) for r in v_idx], gold)
# Optional variant: products that already appear as training answers are removed from the candidates.
mask = excluded_rows(catalog, [t["item_id"] for t in tr])
report(f"BM25 k1={args.k1} b={args.b} exclude-train (val)", [list(cat_ids[r]) for r in drop_rows(v_idx, mask)], gold)
np.save(os.path.join(OUT_DIR, "bm25_val_top100.npy"), v_idx)
np.save(os.path.join(OUT_DIR, "bm25_val_scores.npy"), v_sc)

t_idx, t_sc = bm25_search(catalog, [query_text(t) for t in test], args.topk, args.k1, args.b)
np.save(os.path.join(OUT_DIR, "bm25_test_top100.npy"), t_idx)
np.save(os.path.join(OUT_DIR, "bm25_test_scores.npy"), t_sc)
write_submission(os.path.join(OUT_DIR, "submission_bm25.csv"),
                 [t["query_id"] for t in test], [list(cat_ids[r]) for r in t_idx])

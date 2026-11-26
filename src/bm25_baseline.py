"""BM25 lexical retrieval baseline. Query = concatenation of the 5 reviews, document = product metadata.

Outputs
  outputs/bm25_val_top100.npy, outputs/bm25_test_top100.npy  (catalog row indices, used as candidates for later stages)
  outputs/submission_bm25.csv
"""
import argparse
import os

import bm25s
import numpy as np
import Stemmer

from utils import (OUT_DIR, load_all, item_text, query_text, report, set_seed,
                   train_val_split, write_submission)

p = argparse.ArgumentParser()
p.add_argument("--k1", type=float, default=1.2)
p.add_argument("--b", type=float, default=0.75)
p.add_argument("--topk", type=int, default=100)
args = p.parse_args()

set_seed(42)
catalog, train, test, _ = load_all()
_, val = train_val_split(train)
cat_ids = np.array([c["item_id"] for c in catalog])

stemmer = Stemmer.Stemmer("english")
corpus_tok = bm25s.tokenize([item_text(c) for c in catalog], stopwords="en", stemmer=stemmer, show_progress=False)
retriever = bm25s.BM25(k1=args.k1, b=args.b)
retriever.index(corpus_tok, show_progress=False)


def search(instances):
    q_tok = bm25s.tokenize([query_text(t) for t in instances], stopwords="en", stemmer=stemmer, show_progress=False)
    idx, scores = retriever.retrieve(q_tok, k=args.topk, show_progress=False, n_threads=-1)
    return idx, scores


os.makedirs(OUT_DIR, exist_ok=True)
v_idx, v_sc = search(val)
report(f"BM25 k1={args.k1} b={args.b} (val)", [list(cat_ids[r]) for r in v_idx], [t["item_id"] for t in val])
np.save(os.path.join(OUT_DIR, "bm25_val_top100.npy"), v_idx)
np.save(os.path.join(OUT_DIR, "bm25_val_scores.npy"), v_sc)

t_idx, t_sc = search(test)
np.save(os.path.join(OUT_DIR, "bm25_test_top100.npy"), t_idx)
np.save(os.path.join(OUT_DIR, "bm25_test_scores.npy"), t_sc)
write_submission(os.path.join(OUT_DIR, "submission_bm25.csv"),
                 [t["query_id"] for t in test], [list(cat_ids[r]) for r in t_idx])

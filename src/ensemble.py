"""Ensemble of two cross-encoder rerankers combined with first-stage scores.

The per-query cross-encoder scores of both models are z-normalised and mixed
with weight w for the second model; the mix is then fused with the first-stage
scores through rerank.combine (weight beta). Both w and beta are chosen on the
validation split, then applied to the test queries.
"""
import argparse

import numpy as np

from utils import load_json_any, train_val_split, write_submission, report
from rerank import combine, recall10, get_qid, BETAS

WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]


def zscore(x):
    m = x.mean(axis=1, keepdims=True)
    s = x.std(axis=1, keepdims=True) + 1e-6
    return (x - m) / s


def load_ce(tag, split, n_rows):
    ce = np.load(f"outputs/{tag}_{split}_ce.npy").astype(np.float32)
    return ce.reshape(n_rows, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default="hybrid_dense_ft8")
    ap.add_argument("--ce_a", default="ce_deberta")
    ap.add_argument("--ce_b", default="ce_bert")
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--tag", default="ens_ce")
    args = ap.parse_args()

    catalog = load_json_any("data/catalog.json")
    train = load_json_any("data/train_gold.json")
    test = load_json_any("data/test_queries.json")
    _, val = train_val_split(train, n_val=2000, seed=42)
    item_ids = [it["item_id"] for it in catalog]
    row_of = {iid: i for i, iid in enumerate(item_ids)}
    val_gold = [row_of[x["item_id"]] for x in val]

    cv = np.load(f"outputs/{args.cand}_val_top100.npy")
    cv_s = np.load(f"outputs/{args.cand}_val_scores.npy")
    ct = np.load(f"outputs/{args.cand}_test_top100.npy")
    ct_s = np.load(f"outputs/{args.cand}_test_scores.npy")

    a_v, b_v = load_ce(args.ce_a, "val", len(cv)), load_ce(args.ce_b, "val", len(cv))
    a_t, b_t = load_ce(args.ce_a, "test", len(ct)), load_ce(args.ce_b, "test", len(ct))

    # sanity check: single models must reproduce the numbers from rerank.py
    for name, ce in [(args.ce_a, a_v), (args.ce_b, b_v)]:
        best = max(recall10(combine(cv, cv_s, ce, b, args.top_k)[0], val_gold) for b in BETAS)
        print(f"check {name} alone (best beta): val R@10 {best:.4f}")

    za_v, zb_v = zscore(a_v), zscore(b_v)
    results = []
    for w in WEIGHTS:
        ce = za_v + w * zb_v
        row = [recall10(combine(cv, cv_s, ce, b, args.top_k)[0], val_gold) for b in BETAS]
        results.append(row)
        print(f"w={w:<5} " + "  ".join(f"b{b}:{r:.4f}" for b, r in zip(BETAS, row)))
    results = np.array(results)
    wi, bi = np.unravel_index(int(np.argmax(results)), results.shape)
    w, beta = WEIGHTS[wi], BETAS[bi]
    print(f"best: w={w} beta={beta} val R@10={results[wi, bi]:.4f}")

    rows_v, _ = combine(cv, cv_s, za_v + w * zb_v, beta, args.top_k)
    report(f"{args.tag} ({args.ce_a}+{w}*{args.ce_b}) on {args.cand} top{args.top_k} beta={beta}",
           [[item_ids[r] for r in row] for row in rows_v], [x["item_id"] for x in val])

    rows_t, _ = combine(ct, ct_s, zscore(a_t) + w * zscore(b_t), beta, args.top_k)
    np.save(f"outputs/{args.tag}_test_top100.npy", rows_t)
    write_submission(f"outputs/submission_{args.tag}.csv", [get_qid(x, i) for i, x in enumerate(test)],
                     [[item_ids[r] for r in row] for row in rows_t], k=10)
    print(f"saved outputs/submission_{args.tag}.csv")


if __name__ == "__main__":
    main()

"""Hybrid search: fuse BM25 and dense bi-encoder rankings.

For every query, the candidate set is the union of the BM25 top-100 and the dense
top-200 lists saved by bm25_baseline.py and train_biencoder.py. Two fusion rules are
compared, each with a weight alpha (0 = BM25 only, 1 = dense only):

  score  : alpha * minmax(dense score) + (1 - alpha) * minmax(BM25 score)
           (a candidate missing from one list gets 0 for that part)
  rrf    : alpha / (k + dense rank) + (1 - alpha) / (k + BM25 rank)
           (reciprocal rank fusion; a missing candidate gets 0 for that part)

alpha and the rule are chosen on the validation split only, then applied to the
test queries.

Outputs:
  outputs/hybrid_<dense_tag>_{val,test}_top100.npy   fused ranked catalog rows (+ _scores.npy)
  outputs/submission_hybrid_<dense_tag>.csv
  figures/hybrid_alpha_sweep.png                      validation R@10 vs alpha

Example:
  python src/hybrid.py --dense_tag dense_ft5
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import load_json_any, report, train_val_split, write_submission  # noqa: E402

SERIES_COLORS = ["#257de0", "#f47230"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def records(data):
    """Return a list of records whether the JSON was a list or a dict keyed by id."""
    if isinstance(data, dict):
        out = []
        for key, value in data.items():
            value = dict(value)
            value.setdefault("item_id", key)
            out.append(value)
        return out
    return list(data)


def minmax(x):
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    return (x - lo) / np.maximum(hi - lo, 1e-9)


def build_union(b_rows, b_sc, d_rows, d_sc, rrf_k):
    """Per query, align both lists on the union of their candidates.

    Returns padded arrays (n_queries x width): candidate rows (-1 = padding) and,
    for each candidate, normalised BM25 score, normalised dense score, BM25 RRF
    term and dense RRF term (0 when the candidate is absent from that list).
    """
    n = len(b_rows)
    width = b_rows.shape[1] + d_rows.shape[1]
    rows = np.full((n, width), -1, dtype=np.int64)
    feats = np.zeros((4, n, width), dtype=np.float32)
    b_norm, d_norm = minmax(b_sc.astype(np.float32)), minmax(d_sc.astype(np.float32))
    b_rrf = 1.0 / (rrf_k + np.arange(1, b_rows.shape[1] + 1))
    d_rrf = 1.0 / (rrf_k + np.arange(1, d_rows.shape[1] + 1))
    for q in range(n):
        union, inv = np.unique(np.concatenate([b_rows[q], d_rows[q]]), return_inverse=True)
        nb = b_rows.shape[1]
        bi, di = inv[:nb], inv[nb:]
        rows[q, :len(union)] = union
        feats[0, q, bi] = b_norm[q]
        feats[1, q, di] = d_norm[q]
        feats[2, q, bi] = b_rrf
        feats[3, q, di] = d_rrf
    return rows, feats


def fuse(rows, feats, rule, alpha, k):
    """Top-k fused catalog rows and their fused scores."""
    if rule == "score":
        s = alpha * feats[1] + (1 - alpha) * feats[0]
    else:
        s = alpha * feats[3] + (1 - alpha) * feats[2]
    s = np.where(rows >= 0, s, -np.inf)
    top = np.argsort(-s, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(rows, top, 1), np.take_along_axis(s, top, 1)


def recall(ranked_rows, gold_rows, k):
    return float((ranked_rows[:, :k] == gold_rows[:, None]).any(1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--fig_dir", default="figures")
    ap.add_argument("--dense_tag", default="dense_ft5")
    ap.add_argument("--rrf_k", type=int, default=60)
    ap.add_argument("--topk", type=int, default=100, help="fused candidates kept per query")
    args = ap.parse_args()

    catalog = records(load_json_any(os.path.join(args.data_dir, "catalog.json")))
    train = records(load_json_any(os.path.join(args.data_dir, "train_gold.json")))
    test = records(load_json_any(os.path.join(args.data_dir, "test_queries.json")))
    cat_ids = np.array([str(r["item_id"]) for r in catalog])
    row_of = {iid: i for i, iid in enumerate(cat_ids)}
    _, val = train_val_split(train)
    gold_ids = [str(t["item_id"]) for t in val]
    gold_rows = np.array([row_of[g] for g in gold_ids])

    def load(name):
        return np.load(os.path.join(args.out_dir, name))

    sets = {}
    for split in ("val", "test"):
        b_rows, b_sc = load(f"bm25_{split}_top100.npy"), load(f"bm25_{split}_scores.npy")
        d_rows = load(f"{args.dense_tag}_{split}_top200.npy")
        d_sc = load(f"{args.dense_tag}_{split}_scores.npy")
        sets[split] = (b_rows, d_rows, build_union(b_rows, b_sc, d_rows, d_sc, args.rrf_k))

    # Sanity check: the saved rankings must line up with this catalog order and split.
    b_rows, d_rows, (rows, feats) = sets["val"]
    print(f"check  BM25 val R@10 = {recall(b_rows, gold_rows, 10):.4f}   "
          f"{args.dense_tag} val R@10 = {recall(d_rows, gold_rows, 10):.4f}  "
          "(should equal the numbers in experiment_log.txt)")

    alphas = np.round(np.arange(0, 1.0001, 0.05), 2)
    sweep = {}
    for rule in ("score", "rrf"):
        sweep[rule] = []
        for a in alphas:
            top, _ = fuse(rows, feats, rule, a, 10)
            sweep[rule].append(recall(top, gold_rows, 10))
        best = int(np.argmax(sweep[rule]))
        print(f"{rule:5s}: best alpha = {alphas[best]:.2f}  val R@10 = {sweep[rule][best]:.4f}")

    rule = max(sweep, key=lambda r: max(sweep[r]))
    alpha = float(alphas[int(np.argmax(sweep[rule]))])
    print(f"chosen: rule = {rule}, alpha = {alpha:.2f}")

    tag = f"hybrid_{args.dense_tag}"
    for split in ("val", "test"):
        _, _, (rows, feats) = sets[split]
        top, sc = fuse(rows, feats, rule, alpha, args.topk)
        np.save(os.path.join(args.out_dir, f"{tag}_{split}_top{args.topk}.npy"), top)
        np.save(os.path.join(args.out_dir, f"{tag}_{split}_scores.npy"), sc.astype(np.float32))
        if split == "val":
            report(f"{tag} {rule} alpha={alpha:.2f} (val)",
                   [list(cat_ids[r]) for r in top], gold_ids)
        else:
            qids = [t.get("query_id", t.get("id")) for t in test]
            sub = os.path.join(args.out_dir, f"submission_{tag}.csv")
            write_submission(sub, qids, [list(cat_ids[r]) for r in top])
            print(f"Saved {sub}")

    # Figure: validation R@10 as a function of alpha for both fusion rules.
    os.makedirs(args.fig_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    labels = {"score": "Weighted min-max scores", "rrf": f"Reciprocal rank fusion (k={args.rrf_k})"}
    for i, r in enumerate(("score", "rrf")):
        ax.plot(alphas, sweep[r], color=SERIES_COLORS[i], linewidth=2, marker="o",
                markersize=4, markeredgecolor="white", markeredgewidth=1, label=labels[r])
    best_val = max(sweep[rule])
    ax.scatter([alpha], [best_val], s=70, facecolors="none", edgecolors=TEXT, linewidths=1.2,
               zorder=4)
    ax.annotate(f"chosen: alpha={alpha:.2f}, R@10={best_val:.3f}", (alpha, best_val),
                textcoords="offset points", xytext=(10, -4), ha="left", va="top", fontsize=8, color=TEXT)
    ax.set_ylim(None, best_val * 1.08)
    ax.set_xlabel("alpha  (0 = BM25 only, 1 = dense only)", color=TEXT)
    ax.set_ylabel("Validation R@10", color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_2)
    ax.legend(frameon=False, fontsize=8, loc="lower center")
    ax.set_title(f"Hybrid search: BM25 + {args.dense_tag}", fontsize=11, color=TEXT, loc="left")
    fig.tight_layout()
    out = os.path.join(args.fig_dir, "hybrid_alpha_sweep.png")
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

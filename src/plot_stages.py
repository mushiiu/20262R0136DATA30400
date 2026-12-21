"""Stage-by-stage comparison figures for the retrieval pipeline.

1. figures/recall_at_k.png  - validation Recall@k (k = 1..100) of every stage.
2. figures/stage_staircase.png - validation and Kaggle Recall@10 per stage.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils import load_json_any, train_val_split

KS = np.arange(1, 101)

# Kaggle public Recall@10 per stage; validation values are computed from the saved rankings
# (zero-shot has no saved ranking, so its value comes from experiment_log.txt).
STAGES = [
    ("BM25", "BM25", 0.3555),
    ("Dense\nzero-shot", 0.0100, 0.0092),
    ("Dense\nfine-tuned", "Dense fine-tuned (dense_ft8)", 0.6016),
    ("Hybrid\nBM25+dense", "Hybrid BM25+dense", 0.6249),
    ("Cross-encoder\nrerank", "Cross-encoder rerank (top-50)", 0.7469),
]


def recall_curve(rows, gold):
    rows = np.asarray(rows)[:, :KS[-1]]
    hit = rows == np.asarray(gold)[:, None]
    first = np.where(hit.any(1), hit.argmax(1), KS[-1] + 1)
    return np.array([(first < k).mean() for k in KS])


def dense_rows(tag, n=100):
    q = np.load(f"outputs/groups_{tag}_val.npy").astype(np.float32)
    d = np.load(f"outputs/{tag}_catalog_emb.npy").astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-8
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-8
    out = []
    for i in range(0, len(q), 256):
        s = q[i:i + 256] @ d.T
        top = np.argpartition(-s, n, axis=1)[:, :n]
        order = np.take_along_axis(s, top, 1).argsort(1)[:, ::-1]
        out.append(np.take_along_axis(top, order, 1))
    return np.concatenate(out)


def main():
    os.makedirs("figures", exist_ok=True)
    catalog = load_json_any("data/catalog.json")
    _, val = train_val_split(load_json_any("data/train_gold.json"), n_val=2000, seed=42)
    row_of = {it["item_id"]: i for i, it in enumerate(catalog)}
    gold = [row_of[x["item_id"]] for x in val]

    curves = {
        "BM25": np.load("outputs/bm25_val_top100.npy"),
        "Dense fine-tuned (dense_ft8)": dense_rows("dense_ft8"),
        "Hybrid BM25+dense": np.load("outputs/hybrid_dense_ft8_val_top100.npy"),
        "Cross-encoder rerank (top-50)": np.load("outputs/ce_deberta_val_top100.npy"),
    }
    r10 = {}
    plt.figure(figsize=(6.4, 4.2))
    for name, rows in curves.items():
        r = recall_curve(rows, gold)
        r10[name] = r[9]
        print(f"{name}: R@1 {r[0]:.4f}  R@10 {r[9]:.4f}  R@50 {r[49]:.4f}  R@100 {r[99]:.4f}")
        plt.plot(KS, r, label=name, linewidth=1.8)
    plt.axvline(10, color="grey", linestyle="--", linewidth=0.8)
    plt.xscale("log")
    plt.xlabel("k (log scale)")
    plt.ylabel("Validation Recall@k")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8, loc="lower right")
    plt.title("Recall@k of each pipeline stage")
    plt.tight_layout()
    plt.savefig("figures/recall_at_k.png", dpi=150)
    plt.close()

    names = [s[0] for s in STAGES]
    x = np.arange(len(STAGES))
    plt.figure(figsize=(7.2, 4.0))
    val_r10 = [r10[s[1]] if isinstance(s[1], str) else s[1] for s in STAGES]
    b1 = plt.bar(x - 0.2, val_r10, 0.4, label="Validation R@10")
    b2 = plt.bar(x + 0.2, [s[2] for s in STAGES], 0.4, label="Kaggle public R@10")
    for bars in (b1, b2):
        for b in bars:
            plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                     f"{b.get_height():.3f}", ha="center", fontsize=7)
    plt.xticks(x, names, fontsize=8)
    plt.ylabel("Recall@10")
    plt.ylim(0, 0.85)
    plt.legend(fontsize=8)
    plt.title("Recall@10 after each stage")
    plt.tight_layout()
    plt.savefig("figures/stage_staircase.png", dpi=150)
    plt.close()
    print("saved figures/recall_at_k.png and figures/stage_staircase.png")


if __name__ == "__main__":
    main()

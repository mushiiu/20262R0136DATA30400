"""Category signal for re-ranking: label-embedding classifier refined by a LabelGCN.

Pipeline
  1. Encode review groups (mean of per-review embeddings) and category path texts
     with the fine-tuned bi-encoder. Product embeddings are loaded from the
     catalog embedding file written by train_biencoder.py.
  2. Train a category classifier on the training split. Reviews and products
     live in the same embedding space, so one classifier is trained on both
     (review-group embedding -> category, product embedding -> category).
     Three variants are compared:
       plain : linear softmax classifier
       label : logits = <projected input, label embedding> / tau,
               label embeddings initialised from category text
       gcn   : same as label, but label embeddings are refined by a 2-layer
               GCN over the taxonomy (edges between sibling categories)
  3. Re-rank the candidate list (e.g. hybrid top-100):
        score = minmax(base score) + lambda * sum_c P(c | reviews) * P(c | product)
     Products from the training data use their known category (smoothed);
     all other products use the predicted distribution. lambda is chosen on
     the validation split.

Usage:
    python src/category_gcn.py --dense_tag dense_ft8 --cand hybrid_dense_ft8 --use_llm
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from taxonomy import label_adjacency, load_taxonomy, path_key, split_path  # noqa: E402
from utils import (get_reviews, item_text, load_json_any, report,  # noqa: E402
                   set_seed, train_val_split, write_submission)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LAMBDAS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]


# ----------------------------------------------------------------------------- data
def as_list(x):
    return list(x.values()) if isinstance(x, dict) else list(x)


def get_qid(inst, i):
    for k in ("query_id", "qid", "id"):
        if k in inst:
            return inst[k]
    return i


# ----------------------------------------------------------------------------- encoder
@torch.no_grad()
def encode_texts(model, tok, texts, max_len, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt").to(DEVICE)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        e = (h.float() * m).sum(1) / m.sum(1).clamp(min=1e-6)
        out.append(F.normalize(e, dim=-1).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def encode_groups(model, tok, insts, max_len, cache):
    """Review-group embedding = normalized mean of normalized per-review embeddings."""
    if os.path.exists(cache):
        return np.load(cache)
    texts, owner = [], []
    for gi, inst in enumerate(insts):
        revs = [r for r in get_reviews(inst) if str(r).strip()] or [""]
        texts.extend(str(r) for r in revs)
        owner.extend([gi] * len(revs))
    emb = encode_texts(model, tok, texts, max_len)
    owner = np.asarray(owner)
    G = np.zeros((len(insts), emb.shape[1]), dtype=np.float32)
    np.add.at(G, owner, emb)
    G /= np.linalg.norm(G, axis=1, keepdims=True).clip(1e-6)
    np.save(cache, G)
    return G


# ----------------------------------------------------------------------------- classifier
class CategoryClassifier(nn.Module):
    def __init__(self, mode, label_emb, A_hat, tau=0.05):
        super().__init__()
        self.mode, self.tau = mode, tau
        d, C = label_emb.shape[1], label_emb.shape[0]
        if mode == "plain":
            self.fc = nn.Linear(d, C)
            return
        self.proj = nn.Linear(d, d)
        nn.init.eye_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.E = nn.Parameter(torch.tensor(label_emb))
        if mode == "gcn":
            self.register_buffer("A", torch.tensor(A_hat))
            self.W1 = nn.Linear(d, d)
            self.W2 = nn.Linear(d, d)
            nn.init.zeros_(self.W2.weight)  # starts identical to the "label" variant
            nn.init.zeros_(self.W2.bias)

    def label_embeddings(self):
        if self.mode == "gcn":
            h = F.relu(self.A @ self.W1(self.E))
            return self.E + self.A @ self.W2(h)  # residual GCN
        return self.E

    def forward(self, x):
        if self.mode == "plain":
            return self.fc(x)
        q = F.normalize(self.proj(x), dim=-1)
        L = F.normalize(self.label_embeddings(), dim=-1)
        return q @ L.T / self.tau


def topk_acc(logits, y, ks=(1, 5)):
    y = torch.as_tensor(y, device=logits.device)
    top = logits.topk(max(ks), dim=1).indices
    return {k: (top[:, :k] == y[:, None]).any(1).float().mean().item() for k in ks}


def train_classifier(mode, label_emb, A_hat, X, y, Xv, yv, epochs, lr, wd, patience, bs=256):
    set_seed(42)
    model = CategoryClassifier(mode, label_emb, A_hat).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    X, y = torch.tensor(X, device=DEVICE), torch.tensor(y, device=DEVICE)
    Xv = torch.tensor(Xv, device=DEVICE)
    g = torch.Generator(device="cpu").manual_seed(42)
    best, best_state, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X), generator=g).to(DEVICE)
        tot = 0.0
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(model(X[idx]), y[idx], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            acc = topk_acc(model(Xv), yv)
        print(f"  [{mode}] epoch {ep:2d} loss {tot / len(X):.4f}  val top1 {acc[1]:.4f} top5 {acc[5]:.4f}")
        if acc[1] > best:
            best, best_state, bad = acc[1], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict_proba(model, X, bs=4096):
    out = []
    for i in range(0, len(X), bs):
        out.append(F.softmax(model(torch.tensor(X[i:i + bs], device=DEVICE)), dim=-1).cpu())
    return torch.cat(out).numpy().astype(np.float32)


# ----------------------------------------------------------------------------- re-ranking
def minmax_rows(S):
    lo, hi = S.min(1, keepdims=True), S.max(1, keepdims=True)
    return (S - lo) / np.clip(hi - lo, 1e-9, None)


def category_scores(Pq, cand_rows, prod_proba, known):
    """sum_c P(c|query) P(c|product) for every candidate, using known categories when available."""
    n, k = cand_rows.shape
    out = np.zeros((n, k), dtype=np.float32)
    for i in range(n):
        Pd = prod_proba[cand_rows[i]].copy()
        for j, r in enumerate(cand_rows[i]):
            c = known.get(int(r))
            if c is not None:
                Pd[j] *= 0.2
                Pd[j, c] += 0.8
        out[i] = Pd @ Pq[i]
    return out


def rerank(cand_rows, base, cat, lam):
    S = minmax_rows(base) + lam * cat
    order = np.argsort(-S, axis=1, kind="stable")
    return np.take_along_axis(cand_rows, order, 1), np.take_along_axis(S, order, 1)


def recall10(rows, gold_rows):
    return float(np.mean([g in r[:10] for r, g in zip(rows, gold_rows)]))


# ----------------------------------------------------------------------------- figures
def plot_label_tsne(E_before, E_after, keys, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    tops = [split_path(k)[0] for k in keys]
    uniq, counts = np.unique(tops, return_counts=True)
    keep = list(uniq[np.argsort(-counts)][:10])
    colors = {t: plt.cm.tab10(i) for i, t in enumerate(keep)}
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, E, title in [(axes[0], E_before, "Label embeddings: category text only"),
                         (axes[1], E_after, "Label embeddings: after LabelGCN")]:
        Z = TSNE(n_components=2, perplexity=min(30, len(E) - 1), init="pca",
                 random_state=42).fit_transform(E)
        for t in keep:
            m = np.array([x == t for x in tops])
            ax.scatter(Z[m, 0], Z[m, 1], s=14, color=colors[t], label=t)
        m = np.array([x not in keep for x in tops])
        if m.any():
            ax.scatter(Z[m, 0], Z[m, 1], s=10, color="lightgrey", label="other")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5), title="top-level category")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


def plot_lambda_sweep(sweeps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, vals in sweeps.items():
        ax.plot(LAMBDAS, vals, marker="o", label=name)
    ax.set_xlabel("lambda (weight of category score)")
    ax.set_ylabel("Validation Recall@10")
    ax.set_title("Category re-ranking: effect of lambda")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense_tag", default="dense_ft8")
    ap.add_argument("--cand", default="hybrid_dense_ft8",
                    help="prefix of outputs/<cand>_{val,test}_top100.npy and _scores.npy")
    ap.add_argument("--use_llm", action="store_true", help="append llm/category_descriptions.json to label text")
    ap.add_argument("--review_len", type=int, default=128)
    ap.add_argument("--label_len", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)
    os.makedirs("figures", exist_ok=True)
    suffix = "_llm" if args.use_llm else ""

    # ---- data
    catalog = as_list(load_json_any("data/catalog.json"))
    train = as_list(load_json_any("data/train_gold.json"))
    test = as_list(load_json_any("data/test_queries.json"))
    tr, val = train_val_split(train, n_val=2000, seed=42)
    row_of = {it["item_id"]: r for r, it in enumerate(catalog)}
    item_ids = [it["item_id"] for it in catalog]

    keys = load_taxonomy("data/category_taxonomy.txt")
    key_idx = {k: i for i, k in enumerate(keys)}
    A_hat, n_edges = label_adjacency(keys)
    print(f"{len(keys)} categories, {n_edges} sibling edges")

    def cat_of(inst):
        return key_idx.get(path_key(inst.get("category_path", "")), -1)

    tr_y = np.array([cat_of(x) for x in tr])
    val_y = np.array([cat_of(x) for x in val])
    print(f"train-split instances with a known category: {(tr_y >= 0).sum()}/{len(tr)}; "
          f"val: {(val_y >= 0).sum()}/{len(val)}")

    # ---- embeddings
    from transformers import AutoModel, AutoTokenizer
    ckpt = os.path.join("checkpoints", args.dense_tag)
    tok = AutoTokenizer.from_pretrained(ckpt)
    enc = AutoModel.from_pretrained(ckpt).to(DEVICE).eval()

    label_texts = [k for k in keys]
    if args.use_llm:
        with open("llm/category_descriptions.json", encoding="utf-8") as f:
            desc = json.load(f)
        label_texts = [f"{k}. {desc.get(k, '')}".strip() for k in keys]
    E0 = encode_texts(enc, tok, label_texts, args.label_len)

    Q_tr = encode_groups(enc, tok, tr, args.review_len, f"outputs/groups_{args.dense_tag}_trainsplit.npy")
    Q_val = encode_groups(enc, tok, val, args.review_len, f"outputs/groups_{args.dense_tag}_val.npy")
    Q_te = encode_groups(enc, tok, test, args.review_len, f"outputs/groups_{args.dense_tag}_test.npy")
    P_all = np.load(f"outputs/{args.dense_tag}_catalog_emb.npy").astype(np.float32)
    P_all /= np.linalg.norm(P_all, axis=1, keepdims=True).clip(1e-6)
    del enc
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # training set: review groups + their gold products, same labels
    m = tr_y >= 0
    tr_rows = np.array([row_of[x["item_id"]] for x in tr])
    X = np.concatenate([Q_tr[m], P_all[tr_rows[m]]])
    y = np.concatenate([tr_y[m], tr_y[m]])
    mv = val_y >= 0
    val_rows = np.array([row_of[x["item_id"]] for x in val])

    # known product categories: train split only for validation, all training data for test
    known_val = {int(r): int(c) for r, c in zip(tr_rows, tr_y) if c >= 0}
    known_test = dict(known_val)
    known_test.update({int(r): int(c) for r, c in zip(val_rows, val_y) if c >= 0})

    # ---- candidates
    cv = np.load(f"outputs/{args.cand}_val_top100.npy")
    cv_s = np.load(f"outputs/{args.cand}_val_scores.npy").astype(np.float32)
    ct = np.load(f"outputs/{args.cand}_test_top100.npy")
    ct_s = np.load(f"outputs/{args.cand}_test_scores.npy").astype(np.float32)
    assert len(cv) == len(val) and len(ct) == len(test), "candidate files do not match the split sizes"
    base_r10 = recall10(cv, val_rows)
    print(f"base candidates {args.cand}: val R@10 = {base_r10:.4f}")

    log = open("outputs/experiment_log.txt", "a", encoding="utf-8")
    sweeps, results, models = {}, {}, {}
    for mode in ["plain", "label", "gcn"]:
        print(f"\n== classifier: {mode}{suffix}")
        model = train_classifier(mode, E0, A_hat, X, y, Q_val[mv], val_y[mv],
                                 args.epochs, args.lr, args.wd, args.patience)
        models[mode] = model
        with torch.no_grad():
            acc_q = topk_acc(model(torch.tensor(Q_val[mv], device=DEVICE)), val_y[mv])
            acc_p = topk_acc(model(torch.tensor(P_all[val_rows[mv]], device=DEVICE)), val_y[mv])
        line = (f"[category {mode}{suffix} (val)] reviews top1={acc_q[1]:.4f} top5={acc_q[5]:.4f} "
                f"products top1={acc_p[1]:.4f} top5={acc_p[5]:.4f}")
        print(line)
        log.write(line + "\n")

        prod_proba = predict_proba(model, P_all)
        Pq_val, Pq_te = predict_proba(model, Q_val), predict_proba(model, Q_te)
        cat_val = category_scores(Pq_val, cv, prod_proba, known_val)
        sweep = [recall10(rerank(cv, cv_s, cat_val, lam)[0], val_rows) for lam in LAMBDAS]
        sweeps[f"{mode}{suffix}"] = sweep
        best_lam = LAMBDAS[int(np.argmax(sweep))]
        print("  lambda sweep (val R@10): " + "  ".join(f"{l}:{r:.4f}" for l, r in zip(LAMBDAS, sweep)))
        print(f"  best lambda = {best_lam}  ->  val R@10 {max(sweep):.4f} (base {base_r10:.4f})")

        rows_v, s_v = rerank(cv, cv_s, cat_val, best_lam)
        tag = f"cat_{mode}{suffix}"
        report(f"{tag} lambda={best_lam}", [[item_ids[r] for r in row] for row in rows_v],
               [x["item_id"] for x in val])
        cat_te = category_scores(Pq_te, ct, prod_proba, known_test)
        rows_t, s_t = rerank(ct, ct_s, cat_te, best_lam)
        np.save(f"outputs/{tag}_val_top100.npy", rows_v)
        np.save(f"outputs/{tag}_val_scores.npy", s_v.astype(np.float32))
        np.save(f"outputs/{tag}_test_top100.npy", rows_t)
        np.save(f"outputs/{tag}_test_scores.npy", s_t.astype(np.float32))
        write_submission(f"outputs/submission_{tag}.csv", [get_qid(x, i) for i, x in enumerate(test)],
                         [[item_ids[r] for r in row] for row in rows_t], k=10)
        results[mode] = (acc_q[1], acc_q[5], best_lam, max(sweep))
    log.close()

    # ---- figures
    with torch.no_grad():
        E_after = models["gcn"].label_embeddings().cpu().numpy()
    plot_label_tsne(E0, E_after, keys, f"figures/label_tsne{suffix}.png")
    plot_lambda_sweep(sweeps, f"figures/category_lambda_sweep{suffix}.png")

    print("\nSummary (validation)")
    print(f"{'variant':<12}{'top1':>8}{'top5':>8}{'lambda':>8}{'R@10':>8}")
    print(f"{'none':<12}{'':>8}{'':>8}{'':>8}{base_r10:>8.4f}")
    for mode, (a1, a5, lam, r) in results.items():
        print(f"{mode + suffix:<12}{a1:>8.4f}{a5:>8.4f}{lam:>8}{r:>8.4f}")


if __name__ == "__main__":
    main()

"""Cross-encoder re-ranking of the top candidates.

The cross-encoder reads (review group, product text) jointly and outputs one
relevance score. It is trained with a list-wise softmax loss over one gold
product and several negatives per review group.

Negatives come from the dense and BM25 candidate lists of the training split.
Candidates whose title is almost identical to the gold title (other size,
colour or seller of the same product) are skipped, because they behave like
false negatives.

At inference the top `--top_k` candidates of `--cand` are re-scored; the final
score is  z-score(cross-encoder) + beta * minmax(first-stage score),  with beta
chosen on the validation split.

Usage:
    python src/rerank.py --cand cat_gcn_llm --dense_tag dense_ft8 --tag ce_deberta
    python src/rerank.py --cand cat_gcn_llm --tag ce_deberta --predict_only   # reuse checkpoint
"""
import argparse
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (get_reviews, item_text, load_json_any, report,  # noqa: E402
                   set_seed, train_val_split, write_submission)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BETAS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]


def as_list(x):
    return list(x.values()) if isinstance(x, dict) else list(x)


def get_qid(inst, i):
    for k in ("query_id", "qid", "id"):
        if k in inst:
            return inst[k]
    return i


def title_tokens(item):
    return set(re.findall(r"[a-z0-9]+", str(item.get("title", "")).lower()))


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def query_string(inst):
    return " | ".join(str(r).strip() for r in get_reviews(inst) if str(r).strip())


# ----------------------------------------------------------------------------- tokenization
class PairBuilder:
    """Pre-tokenizes queries and documents once, then builds padded pair batches."""

    def __init__(self, tok, q_len, max_len):
        self.tok, self.q_len, self.max_len = tok, q_len, max_len

    def ids(self, texts, max_len):
        out = []
        for i in range(0, len(texts), 2048):
            out.extend(self.tok(texts[i:i + 2048], add_special_tokens=False, truncation=True,
                                max_length=max_len)["input_ids"])
        return out

    def batch(self, q_ids_list, d_ids_list):
        seqs, types = [], []
        for q, d in zip(q_ids_list, d_ids_list):
            d = d[:max(0, self.max_len - len(q) - 3)]
            # [CLS] query [SEP] document [SEP]  (same layout for BERT and DeBERTa-v3)
            seqs.append([self.tok.cls_token_id] + q + [self.tok.sep_token_id] + d + [self.tok.sep_token_id])
            types.append([0] * (len(q) + 2) + [1] * (len(d) + 1))
        L = max(len(s) for s in seqs)
        pad = self.tok.pad_token_id
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        tt = torch.zeros((len(seqs), L), dtype=torch.long)
        am = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, (s, t) in enumerate(zip(seqs, types)):
            ids[i, :len(s)] = torch.tensor(s)
            tt[i, :len(t)] = torch.tensor(t)
            am[i, :len(s)] = 1
        return {"input_ids": ids.to(DEVICE), "token_type_ids": tt.to(DEVICE), "attention_mask": am.to(DEVICE)}


# ----------------------------------------------------------------------------- scoring
@torch.no_grad()
def score_candidates(model, pb, q_ids, d_ids, cand_rows, top_k, bs=128):
    model.eval()
    n = len(cand_rows)
    pairs = [(i, j) for i in range(n) for j in range(top_k)]
    out = np.zeros((n, top_k), dtype=np.float32)
    t0 = time.time()
    for s in range(0, len(pairs), bs):
        chunk = pairs[s:s + bs]
        enc = pb.batch([q_ids[i] for i, _ in chunk], [d_ids[cand_rows[i, j]] for i, j in chunk])
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            logits = model(**enc).logits.squeeze(-1).float().cpu().numpy()
        for (i, j), v in zip(chunk, logits):
            out[i, j] = v
        if (s // bs) % 500 == 0:
            print(f"    scored {s + len(chunk)}/{len(pairs)} pairs  ({time.time() - t0:.0f}s)", flush=True)
    return out


def combine(cand_rows, base_scores, ce, beta, top_k):
    """Re-order the first top_k candidates; the rest keep their first-stage order."""
    b = base_scores[:, :top_k]
    b = (b - b.min(1, keepdims=True)) / np.clip(b.max(1, keepdims=True) - b.min(1, keepdims=True), 1e-9, None)
    z = (ce - ce.mean(1, keepdims=True)) / np.clip(ce.std(1, keepdims=True), 1e-6, None)
    s = z + beta * b
    order = np.argsort(-s, axis=1, kind="stable")
    head = np.take_along_axis(cand_rows[:, :top_k], order, 1)
    return np.concatenate([head, cand_rows[:, top_k:]], 1), np.take_along_axis(s, order, 1)


def recall10(rows, gold_rows):
    return float(np.mean([g in r[:10] for r, g in zip(rows, gold_rows)]))


# ----------------------------------------------------------------------------- training negatives
def train_candidates(dense_tag, tr, n=100):
    """Dense top-n for the training split (from cached review-group embeddings) + BM25 top-100."""
    lists = []
    gpath = f"outputs/groups_{dense_tag}_trainsplit.npy"
    if os.path.exists(gpath):
        G = torch.tensor(np.load(gpath), device=DEVICE)
        P = torch.tensor(np.load(f"outputs/{dense_tag}_catalog_emb.npy").astype(np.float32), device=DEVICE)
        P = F.normalize(P, dim=-1)
        rows = []
        for i in range(0, len(G), 1024):
            rows.append((G[i:i + 1024] @ P.T).topk(n, dim=1).indices.cpu().numpy())
        lists.append(np.concatenate(rows))
        print(f"dense negatives from {gpath}")
    if os.path.exists("outputs/bm25_trainsplit_top100.npy"):
        b = np.load("outputs/bm25_trainsplit_top100.npy")
        if len(b) == len(tr):
            lists.append(b)
            print("BM25 negatives from outputs/bm25_trainsplit_top100.npy")
    if not lists:
        sys.exit("No training candidates found: run category_gcn.py first (it caches review-group "
                 "embeddings) or provide outputs/bm25_trainsplit_top100.npy")
    return lists


def build_negative_pools(tr, gold_rows, cand_lists, catalog, depth, max_jacc):
    tt = {}
    pools, skipped = [], 0
    for i, g in enumerate(gold_rows):
        gt = tt.setdefault(g, title_tokens(catalog[g]))
        pool, seen = [], {g}
        for cl in cand_lists:
            for r in cl[i][:depth]:
                r = int(r)
                if r in seen:
                    continue
                seen.add(r)
                if jaccard(gt, tt.setdefault(r, title_tokens(catalog[r]))) >= max_jacc:
                    skipped += 1
                    continue
                pool.append(r)
        pools.append(pool)
    print(f"negative pools: mean size {np.mean([len(p) for p in pools]):.1f}, "
          f"near-duplicates skipped {skipped}")
    return pools


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--tag", default="ce_deberta")
    ap.add_argument("--cand", default="cat_gcn_llm", help="prefix of outputs/<cand>_{val,test}_top100.npy")
    ap.add_argument("--dense_tag", default="dense_ft8")
    ap.add_argument("--top_k", type=int, default=30, help="candidates re-scored per query")
    ap.add_argument("--n_neg", type=int, default=7)
    ap.add_argument("--neg_depth", type=int, default=50)
    ap.add_argument("--max_jacc", type=float, default=0.6, help="skip negatives with title Jaccard >= this")
    ap.add_argument("--q_len", type=int, default=320)
    ap.add_argument("--max_len", type=int, default=448)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=4, help="review groups per step (x (1+n_neg) pairs)")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--val_sub", type=int, default=500, help="val queries used for per-epoch model selection")
    ap.add_argument("--predict_only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)

    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    catalog = as_list(load_json_any("data/catalog.json"))
    train = as_list(load_json_any("data/train_gold.json"))
    test = as_list(load_json_any("data/test_queries.json"))
    tr, val = train_val_split(train, n_val=2000, seed=42)
    row_of = {it["item_id"]: r for r, it in enumerate(catalog)}
    item_ids = [it["item_id"] for it in catalog]
    tr_gold = [row_of[x["item_id"]] for x in tr]
    val_gold = [row_of[x["item_id"]] for x in val]

    ckpt_dir = os.path.join("checkpoints", args.tag)
    src = ckpt_dir if args.predict_only else args.model
    tok = AutoTokenizer.from_pretrained(src)
    pb = PairBuilder(tok, args.q_len, args.max_len)
    print("tokenizing ...")
    d_ids = pb.ids([item_text(it, max_chars=3000) for it in catalog], args.max_len)
    q_val = pb.ids([query_string(x) for x in val], args.q_len)
    q_te = pb.ids([query_string(x) for x in test], args.q_len)

    cv = np.load(f"outputs/{args.cand}_val_top100.npy")
    cv_s = np.load(f"outputs/{args.cand}_val_scores.npy").astype(np.float32)
    ct = np.load(f"outputs/{args.cand}_test_top100.npy")
    ct_s = np.load(f"outputs/{args.cand}_test_scores.npy").astype(np.float32)
    ceiling = float(np.mean([g in r[:args.top_k] for r, g in zip(cv, val_gold)]))
    print(f"first stage {args.cand}: val R@10 {recall10(cv, val_gold):.4f}, "
          f"R@{args.top_k} (re-ranking ceiling) {ceiling:.4f}")

    if not args.predict_only:
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).float().to(DEVICE)
        q_tr = pb.ids([query_string(x) for x in tr], args.q_len)
        pools = build_negative_pools(tr, tr_gold, train_candidates(args.dense_tag, tr), catalog,
                                     args.neg_depth, args.max_jacc)
        steps = args.epochs * (len(tr) // (args.bs * args.accum))
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sch = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)
        rng = random.Random(args.seed)
        sub = list(range(min(args.val_sub, len(val))))
        best = -1.0
        log = open("outputs/experiment_log.txt", "a", encoding="utf-8")
        for ep in range(1, args.epochs + 1):
            model.train()
            order = list(range(len(tr)))
            rng.shuffle(order)
            t0, run_loss = time.time(), 0.0
            for s in range(0, len(order) - args.bs + 1, args.bs):
                idx = order[s:s + args.bs]
                qs, ds = [], []
                for i in idx:
                    pool = pools[i]
                    negs = rng.sample(pool, args.n_neg) if len(pool) >= args.n_neg else \
                        pool + rng.sample(range(len(catalog)), args.n_neg - len(pool))
                    for d in [tr_gold[i]] + negs:  # gold first -> target index 0
                        qs.append(q_tr[i])
                        ds.append(d_ids[d])
                enc = pb.batch(qs, ds)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                    logits = model(**enc).logits.view(len(idx), 1 + args.n_neg).float()
                loss = F.cross_entropy(logits, torch.zeros(len(idx), dtype=torch.long, device=DEVICE))
                (loss / args.accum).backward()
                run_loss += loss.item()
                step = s // args.bs + 1
                if step % args.accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sch.step()
                    opt.zero_grad()
                if step % 200 == 0:
                    print(f"  epoch {ep} step {step}/{len(order) // args.bs} loss {run_loss / 200:.4f} "
                          f"({time.time() - t0:.0f}s)", flush=True)
                    run_loss = 0.0
            ce = score_candidates(model, pb, [q_val[i] for i in sub], d_ids, cv[sub], args.top_k)
            r10 = recall10(combine(cv[sub], cv_s[sub], ce, 0.0, args.top_k)[0], [val_gold[i] for i in sub])
            line = f"[{args.tag} epoch {ep} (val{len(sub)})] R@10={r10:.4f}"
            print(line)
            log.write(line + "\n")
            log.flush()
            if r10 > best:
                best = r10
                model.save_pretrained(ckpt_dir)
                tok.save_pretrained(ckpt_dir)
        log.close()
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).float().to(DEVICE)
    print("scoring validation ...")
    ce_v = score_candidates(model, pb, q_val, d_ids, cv, args.top_k)
    sweep = [recall10(combine(cv, cv_s, ce_v, b, args.top_k)[0], val_gold) for b in BETAS]
    beta = BETAS[int(np.argmax(sweep))]
    print("  beta sweep (val R@10): " + "  ".join(f"{b}:{r:.4f}" for b, r in zip(BETAS, sweep)))
    rows_v, s_v = combine(cv, cv_s, ce_v, beta, args.top_k)
    report(f"{args.tag} on {args.cand} top{args.top_k} beta={beta}",
           [[item_ids[r] for r in row] for row in rows_v], [x["item_id"] for x in val])
    np.save(f"outputs/{args.tag}_val_top100.npy", rows_v)
    np.save(f"outputs/{args.tag}_val_ce.npy", ce_v)

    print("scoring test ...")
    ce_t = score_candidates(model, pb, q_te, d_ids, ct, args.top_k)
    np.save(f"outputs/{args.tag}_test_ce.npy", ce_t)
    rows_t, _ = combine(ct, ct_s, ce_t, beta, args.top_k)
    np.save(f"outputs/{args.tag}_test_top100.npy", rows_t)
    write_submission(f"outputs/submission_{args.tag}.csv", [get_qid(x, i) for i, x in enumerate(test)],
                     [[item_ids[r] for r in row] for row in rows_t], k=10)
    print(f"saved outputs/submission_{args.tag}.csv")


if __name__ == "__main__":
    main()

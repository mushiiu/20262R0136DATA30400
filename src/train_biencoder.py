"""Dense retrieval with a bi-encoder fine-tuned by contrastive learning-to-rank.

Query  = the 5 reviews of a product. Two encodings are supported:
           --q_mode mean   : each review encoded separately (up to --review_len tokens), vectors averaged
           --q_mode concat : reviews joined into one text (up to --concat_len tokens)
Doc    = product text (title | store | features | description), up to --doc_len tokens.
Score  = cosine similarity of mean-pooled embeddings.
Loss   = list-wise softmax cross-entropy over in-batch negatives (+ optional hard negatives), temperature --tau.

--epochs 0 evaluates the pretrained encoder without fine-tuning (zero-shot dense retrieval).

Outputs (prefix = --tag)
  checkpoints/<tag>/                      best model (by validation Recall@10)
  outputs/<tag>_{val,test}_top200.npy     ranked catalog rows (+ _scores.npy)
  outputs/<tag>_catalog_emb.npy           catalog embeddings (float16)
  outputs/submission_<tag>.csv
"""
import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from utils import (OUT_DIR, ROOT, bm25_search, drop_rows, excluded_rows, get_reviews, item_text, load_all,
                   query_text, report, set_seed, train_val_split, write_submission)

p = argparse.ArgumentParser()
p.add_argument("--model", default="microsoft/mpnet-base")
p.add_argument("--tag", default="dense")
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--warmup", type=float, default=0.1)
p.add_argument("--tau", type=float, default=0.05)
p.add_argument("--q_mode", choices=["mean", "concat"], default="mean")
p.add_argument("--review_len", type=int, default=128)
p.add_argument("--concat_len", type=int, default=512)
p.add_argument("--doc_len", type=int, default=256)
p.add_argument("--min_reviews", type=int, default=3, help="training augmentation: keep a random 3..5 reviews")
p.add_argument("--hard_neg", type=int, default=0, help="1 = add one hard negative per query")
p.add_argument("--neg_file", default="", help="npy of ranked catalog rows for the training split (default: BM25)")
p.add_argument("--neg_range", type=int, default=50, help="hard negatives are sampled from the top-N candidates")
p.add_argument("--grad_ckpt", type=int, default=0, help="1 = gradient checkpointing (less memory, slower)")
p.add_argument("--eval_bs", type=int, default=256)
p.add_argument("--init", default="", help="start from a saved checkpoint directory")
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

set_seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
device = "cuda" if torch.cuda.is_available() else "cpu"
amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda")
ckpt_dir = os.path.join(ROOT, "checkpoints", args.tag)
os.makedirs(OUT_DIR, exist_ok=True)

catalog, train, test, _ = load_all()
tr, val = train_val_split(train)
cat_ids = np.array([c["item_id"] for c in catalog])
row_of = {iid: i for i, iid in enumerate(cat_ids)}
doc_texts = [item_text(c) for c in catalog]
tr_mask = excluded_rows(catalog, [t["item_id"] for t in tr])

src = args.init or args.model
tok = AutoTokenizer.from_pretrained(src)
model = AutoModel.from_pretrained(src).to(device)
if args.grad_ckpt:
    model.gradient_checkpointing_enable()


def embed(texts, max_len):
    """Mean-pooled, L2-normalised embeddings for a list of strings (gradients follow model.training)."""
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
    with torch.autocast(**amp):
        out = model(**enc).last_hidden_state
    m = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
    emb = (out * m).sum(1) / m.sum(1).clamp(min=1e-6)
    return F.normalize(emb.float(), dim=-1)


def embed_queries(review_lists):
    """review_lists: list (one per query) of review strings -> (n, d) embeddings."""
    if args.q_mode == "concat":
        return embed([" ".join(r) for r in review_lists], args.concat_len)
    flat, owner = [], []
    for qi, revs in enumerate(review_lists):
        revs = [r for r in revs if r.strip()] or [""]
        flat += revs
        owner += [qi] * len(revs)
    e = embed(flat, args.review_len)
    owner = torch.tensor(owner, device=device)
    summed = torch.zeros(len(review_lists), e.size(1), device=device).index_add_(0, owner, e)
    counts = torch.bincount(owner, minlength=len(review_lists)).clamp(min=1).unsqueeze(1)
    return F.normalize(summed / counts, dim=-1)


@torch.no_grad()
def encode_catalog():
    model.eval()
    order = np.argsort([len(t) for t in doc_texts])  # length-sorted batches are faster
    embs = torch.zeros(len(doc_texts), model.config.hidden_size, device=device)
    for s in range(0, len(order), args.eval_bs):
        ids = order[s:s + args.eval_bs]
        embs[torch.as_tensor(ids, device=device)] = embed([doc_texts[i] for i in ids], args.doc_len)
    return embs


@torch.no_grad()
def search(instances, cat_emb, k=200):
    model.eval()
    bs = max(1, args.eval_bs // (5 if args.q_mode == "mean" else 2))
    all_idx, all_sc = [], []
    for s in range(0, len(instances), bs):
        q = embed_queries([get_reviews(t) for t in instances[s:s + bs]])
        sc, idx = (q @ cat_emb.T).topk(k, dim=1)
        all_idx.append(idx.cpu().numpy())
        all_sc.append(sc.float().cpu().numpy())
    return np.concatenate(all_idx), np.concatenate(all_sc)


def evaluate(name):
    cat_emb = encode_catalog()
    v_idx, v_sc = search(val, cat_emb)
    gold = [t["item_id"] for t in val]
    report(f"{name} (val)", [list(cat_ids[r]) for r in v_idx], gold)
    report(f"{name} exclude-train (val)", [list(cat_ids[r]) for r in drop_rows(v_idx, tr_mask)], gold)
    r10 = np.mean([g in set(cat_ids[r[:10]]) for r, g in zip(v_idx, gold)])
    return r10, cat_emb, v_idx, v_sc


# ---------------------------------------------------------------- training
best = -1.0
if args.epochs > 0:
    negs = None
    if args.hard_neg:
        if args.neg_file:
            negs = np.load(args.neg_file)
        else:
            cache = os.path.join(OUT_DIR, "bm25_trainsplit_top100.npy")
            if os.path.exists(cache):
                negs = np.load(cache)
            else:
                negs, _ = bm25_search(catalog, [query_text(t) for t in tr], 100)
                np.save(cache, negs)
        assert len(negs) == len(tr), "negative file must follow the training-split order"

    pos_rows = np.array([row_of[t["item_id"]] for t in tr])
    steps_per_epoch = len(tr) // args.batch_size
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps_per_epoch * args.epochs),
                                            steps_per_epoch * args.epochs)
    rng = random.Random(args.seed)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr))
        t0, run = time.time(), 0.0
        for step in range(steps_per_epoch):
            b = perm[step * args.batch_size:(step + 1) * args.batch_size]
            reviews = []
            for i in b:  # augmentation: random subset and order of the reviews
                r = get_reviews(tr[i])[:]
                rng.shuffle(r)
                reviews.append(r[:rng.randint(min(args.min_reviews, len(r)), len(r))] or r)
            doc_rows = list(pos_rows[b])
            if negs is not None:
                for i in b:
                    cands = [c for c in negs[i][:args.neg_range] if c != pos_rows[i]]
                    doc_rows.append(rng.choice(cands))
            q = embed_queries(reviews)
            d = embed([doc_texts[r] for r in doc_rows], args.doc_len)
            logits = q @ d.T / args.tau
            # a sampled hard negative can coincide with another query's positive: never punish the true pair
            same = torch.as_tensor(np.array(doc_rows)[None, :] == pos_rows[b][:, None], device=device)
            same[torch.arange(len(b)), torch.arange(len(b))] = False
            logits = logits.masked_fill(same, -1e4)
            loss = F.cross_entropy(logits, torch.arange(len(b), device=device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
            if (step + 1) % 50 == 0:
                print(f"epoch {ep} step {step + 1}/{steps_per_epoch} loss {run / 50:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                run = 0.0
        r10, *_ = evaluate(f"{args.tag} epoch {ep}")
        if r10 > best:
            best = r10
            model.save_pretrained(ckpt_dir)
            tok.save_pretrained(ckpt_dir)
            print(f"saved best checkpoint (R@10={r10:.4f}) -> {ckpt_dir}", flush=True)
    model = AutoModel.from_pretrained(ckpt_dir).to(device)

# ---------------------------------------------------------------- final retrieval
name = args.tag + (" zero-shot" if args.epochs == 0 else " best")
_, cat_emb, v_idx, v_sc = evaluate(name)
np.save(os.path.join(OUT_DIR, f"{args.tag}_val_top200.npy"), v_idx)
np.save(os.path.join(OUT_DIR, f"{args.tag}_val_scores.npy"), v_sc)
np.save(os.path.join(OUT_DIR, f"{args.tag}_catalog_emb.npy"), cat_emb.half().cpu().numpy())

t_idx, t_sc = search(test, cat_emb)
np.save(os.path.join(OUT_DIR, f"{args.tag}_test_top200.npy"), t_idx)
np.save(os.path.join(OUT_DIR, f"{args.tag}_test_scores.npy"), t_sc)
write_submission(os.path.join(OUT_DIR, f"submission_{args.tag}.csv"),
                 [t["query_id"] for t in test], [list(cat_ids[r]) for r in t_idx])

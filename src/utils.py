"""Shared helpers: seeding, data loading, text construction, evaluation and submission writing."""
import json
import os
import random

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(ROOT, "outputs"))


def set_seed(seed: int = 42):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_json_any(path):
    """Loads a .json file that is either one JSON array/object or JSON Lines."""
    with open(path, encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[" or head == "{":
            try:
                obj = json.load(f)
                if isinstance(obj, dict):  # e.g. {"item_id": {...}} or {"data": [...]}
                    vals = list(obj.values())
                    if len(vals) == 1 and isinstance(vals[0], list):
                        return vals[0]
                    return [dict(v, item_id=k) if isinstance(v, dict) and "item_id" not in v else v
                            for k, v in obj.items()]
                return obj
            except json.JSONDecodeError:
                f.seek(0)
        return [json.loads(line) for line in f if line.strip()]


def as_text(x):
    """Metadata fields may be str, list of str, or empty."""
    if x is None:
        return ""
    if isinstance(x, (list, tuple)):
        return " ".join(as_text(v) for v in x)
    if isinstance(x, dict):
        return " ".join(as_text(v) for v in x.values())
    return str(x)


def get_reviews(inst):
    """Returns the 5 review strings of an instance (handles str or dict reviews)."""
    revs = inst.get("reviews") or inst.get("review_texts") or []
    out = []
    for r in revs:
        if isinstance(r, dict):
            out.append((as_text(r.get("title", "")) + ". " + as_text(r.get("text", r.get("review", "")))).strip(". "))
        else:
            out.append(as_text(r))
    return out


def item_text(item, max_chars=None):
    """Product text = title + store + features + description (title first as the most informative field)."""
    parts = [as_text(item.get("title")), as_text(item.get("store")),
             as_text(item.get("features")), as_text(item.get("description"))]
    t = " | ".join(p for p in parts if p.strip())
    return t[:max_chars] if max_chars else t


def query_text(inst, max_chars=None):
    t = " ".join(get_reviews(inst))
    return t[:max_chars] if max_chars else t


def load_all():
    catalog = load_json_any(os.path.join(DATA_DIR, "catalog.json"))
    train = load_json_any(os.path.join(DATA_DIR, "train_gold.json"))
    test = load_json_any(os.path.join(DATA_DIR, "test_queries.json"))
    tax_path = os.path.join(DATA_DIR, "category_taxonomy.txt")
    taxonomy = [l.strip() for l in open(tax_path, encoding="utf-8") if l.strip()] if os.path.exists(tax_path) else []
    return catalog, train, test, taxonomy


def train_val_split(train, n_val=2000, seed=42):
    """Fixed validation split. Validation queries are searched against the full catalog."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(train))
    val = [train[i] for i in idx[:n_val]]
    tr = [train[i] for i in idx[n_val:]]
    return tr, val


def recall_at_k(ranked_ids, gold_ids, k=10):
    """ranked_ids: list of ranked item_id lists; gold_ids: list of gold item_ids."""
    hit = sum(1 for r, g in zip(ranked_ids, gold_ids) if g in r[:k])
    return hit / max(len(gold_ids), 1)


def report(name, ranked_ids, gold_ids):
    msg = (f"[{name}] R@1={recall_at_k(ranked_ids, gold_ids, 1):.4f}  "
           f"R@10={recall_at_k(ranked_ids, gold_ids, 10):.4f}  "
           f"R@50={recall_at_k(ranked_ids, gold_ids, 50):.4f}  "
           f"R@100={recall_at_k(ranked_ids, gold_ids, 100):.4f}")
    print(msg)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "experiment_log.txt"), "a") as f:
        f.write(msg + "\n")
    return msg


def write_submission(path, query_ids, ranked_ids, k=10):
    """Writes a CSV with columns query_id,item_id_1,...,item_id_10 (10 distinct ids per query)."""
    import csv
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, k + 1)])
        for q, r in zip(query_ids, ranked_ids):
            seen, top = set(), []
            for i in r:  # enforce 10 DISTINCT ids
                if i not in seen:
                    seen.add(i); top.append(i)
                if len(top) == k:
                    break
            w.writerow([q] + [str(i) for i in top])
    print("wrote", path)


def bm25_search(catalog, query_texts, k=100, k1=1.2, b=0.75):
    """BM25 over product texts (stemming + English stopwords). Returns (indices, scores), shape (n_queries, k)."""
    import bm25s
    import Stemmer
    stemmer = Stemmer.Stemmer("english")
    corpus_tok = bm25s.tokenize([item_text(c) for c in catalog], stopwords="en", stemmer=stemmer, show_progress=False)
    retriever = bm25s.BM25(k1=k1, b=b)
    retriever.index(corpus_tok, show_progress=False)
    q_tok = bm25s.tokenize(list(query_texts), stopwords="en", stemmer=stemmer, show_progress=False)
    idx, scores = retriever.retrieve(q_tok, k=k, show_progress=False, n_threads=-1)
    return idx, scores


def excluded_rows(catalog, item_ids):
    """Boolean mask over catalog rows whose item_id is in item_ids."""
    item_ids = set(item_ids)
    return np.array([c["item_id"] in item_ids for c in catalog])


def drop_rows(ranked_rows, mask):
    """Removes masked catalog rows from each ranked list (keeps order)."""
    return [[r for r in rows if not mask[r]] for rows in ranked_rows]

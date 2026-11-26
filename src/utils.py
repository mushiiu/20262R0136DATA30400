"""Shared helpers: seeding, loading the 4 data files, building texts, evaluation."""
import json
import os
import random

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(ROOT, "outputs"))


def set_seed(seed: int = 42):
    """Required by the project spec (reproducibility)."""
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
    """Product text = title + store + features + description (title first: most informative)."""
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
    """Fixed local validation split. Val queries are still searched against the FULL catalog."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(train))
    val = [train[i] for i in idx[:n_val]]
    tr = [train[i] for i in idx[n_val:]]
    return tr, val


def recall_at_k(ranked_ids, gold_ids, k=10):
    """ranked_ids: list of lists of item_ids; gold_ids: list of item_ids. The official metric."""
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
    """Format guess: query_id,item_ids (space separated). CHECK against the dummy baseline file."""
    import csv
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "item_ids"])
        for q, r in zip(query_ids, ranked_ids):
            seen, top = set(), []
            for i in r:  # enforce 10 DISTINCT ids
                if i not in seen:
                    seen.add(i); top.append(i)
                if len(top) == k:
                    break
            w.writerow([q, " ".join(map(str, top))])
    print("wrote", path)

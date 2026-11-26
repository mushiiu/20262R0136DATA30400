"""Day 1 EDA: understand the data before modeling. Paste the printed output back to Claude."""
from collections import Counter

import numpy as np

from utils import get_reviews, item_text, load_all

catalog, train, test, taxonomy = load_all()

print("=== sizes ===")
print("catalog", len(catalog), "| train", len(train), "| test", len(test), "| taxonomy", len(taxonomy))

print("\n=== keys / one example each ===")
print("catalog keys:", list(catalog[0].keys()))
print("train keys:  ", list(train[0].keys()))
print("test keys:   ", list(test[0].keys()))
print("catalog[0]:", {k: str(v)[:150] for k, v in catalog[0].items()})
print("train[0] review type / count:", type(train[0].get("reviews")).__name__, len(get_reviews(train[0])))
# NOTE: review text is never printed, so this output is safe to share (project privacy rule).
print("train[0] item_id / category:", train[0].get("item_id"), "|", train[0].get("category_path"))

print("\n=== structure checks (these decide our tricks) ===")
cat_ids = [c["item_id"] for c in catalog]
train_ids = [t["item_id"] for t in train]
print("unique catalog ids:", len(set(cat_ids)))
print("unique train item_ids:", len(set(train_ids)), "of", len(train_ids))
print("train ids all in catalog:", set(train_ids) <= set(cat_ids))
print("reviews per instance:", Counter(len(get_reviews(t)) for t in train).most_common(3))

print("\n=== empty metadata fields ===")
for f in ["title", "store", "features", "description"]:
    empty = sum(1 for c in catalog if not str(c.get(f) or "").strip() or c.get(f) in ([], {}))
    print(f"{f:12s} empty: {empty} ({empty / len(catalog):.1%})")

print("\n=== text lengths (words) ===")
il = [len(item_text(c).split()) for c in catalog]
ql = [len(" ".join(get_reviews(t)).split()) for t in train]
print("item text  median/p90:", int(np.median(il)), int(np.percentile(il, 90)))
print("5 reviews  median/p90:", int(np.median(ql)), int(np.percentile(ql, 90)))

print("\n=== categories ===")
cats = Counter(str(t.get("category_path")) for t in train)
print("distinct category paths in train:", len(cats))
print("top 5:", cats.most_common(5))
print("taxonomy sample:", taxonomy[:3])

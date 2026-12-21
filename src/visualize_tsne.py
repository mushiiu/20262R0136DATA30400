"""t-SNE visualisation of review-group and product embeddings.

For each encoder given with --models, the script encodes a sample of held-out
(validation) instances: the review group (each review encoded separately, mean
pooled, then averaged over the reviews) and the gold product text. Both sets of
vectors are projected together into 2D with t-SNE and coloured by the top-level
category of the instance. Models are drawn side by side so the effect of
fine-tuning can be compared directly.

Outputs (in --out_dir):
    tsne_embeddings.png      one t-SNE panel per model
    similarity_hist.png      cosine(review group, gold product) vs
                             cosine(review group, random product), one panel per model
Embeddings are cached in --cache_dir so the plots can be redrawn without re-encoding.

Example:
    python src/visualize_tsne.py \
        --models zero-shot=microsoft/mpnet-base fine-tuned=checkpoints/dense_ft8
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import get_reviews, item_text, load_json_any, train_val_split  # noqa: E402

SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                 "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER_COLOR = "#b3b3b3"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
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


def top_level(category_path):
    """First element of a category path given as a list or a delimited string."""
    if isinstance(category_path, list):
        return str(category_path[0]) if category_path else "Unknown"
    if not category_path:
        return "Unknown"
    return re.split(r"\s*(?:>|\||/|::)\s*", str(category_path))[0].strip() or "Unknown"


def sample_instances(instances, n_cats, n_per_cat, seed):
    """Keep the n_cats most frequent top-level categories, up to n_per_cat each."""
    rng = np.random.RandomState(seed)
    idx = np.arange(len(instances))
    cats = np.array([top_level(instances[i].get("category_path")) for i in idx])
    names, counts = np.unique(cats, return_counts=True)
    keep = [n for n, _ in sorted(zip(names, counts), key=lambda t: -t[1])[:n_cats]]
    chosen = []
    for name in keep:
        pool = idx[cats == name]
        take = min(n_per_cat, len(pool))
        chosen.extend(rng.choice(pool, take, replace=False).tolist())
    return chosen, keep


# ----------------------------------------------------------------------------
# Encoding
# ----------------------------------------------------------------------------
def load_encoder(path, base_model, device):
    """Load an encoder from a Hugging Face name/folder or from a saved state dict."""
    if os.path.isdir(path) and os.path.exists(os.path.join(path, "config.json")):
        return AutoModel.from_pretrained(path).to(device).eval()
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.pt")) +
                       glob.glob(os.path.join(path, "*.bin")) +
                       glob.glob(os.path.join(path, "*.pth")))
        if not files:
            raise FileNotFoundError(f"No config.json or weight file in {path}")
        path = files[0]
    if os.path.isfile(path):
        model = AutoModel.from_pretrained(base_model)
        state = torch.load(path, map_location="cpu")
        for key in ("model_state_dict", "state_dict", "model"):
            if isinstance(state, dict) and key in state and isinstance(state[key], dict):
                state = state[key]
        cleaned = {}
        for k, v in state.items():
            for prefix in ("module.", "encoder.", "model.", "bert.", "mpnet."):
                if k.startswith(prefix):
                    k = k[len(prefix):]
            cleaned[k] = v
        result = model.load_state_dict(cleaned, strict=False)
        loaded = len(cleaned) - len(result.unexpected_keys)
        print(f"  loaded {loaded} tensors from {path} "
              f"(missing {len(result.missing_keys)}, unexpected {len(result.unexpected_keys)})")
        if loaded == 0:
            raise RuntimeError("No weights matched the model; check the checkpoint keys.")
        return model.to(device).eval()
    # Otherwise treat it as a model name on the hub.
    return AutoModel.from_pretrained(path).to(device).eval()


@torch.no_grad()
def encode(texts, model, tokenizer, max_len, batch_size, device):
    """Mean-pooled, L2-normalised embeddings."""
    out = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                          max_length=max_len, return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=(device == "cuda")):
            hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        emb = (hidden.float() * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        out.append(torch.nn.functional.normalize(emb, dim=-1).cpu())
    return torch.cat(out).numpy()


def encode_instances(instances, catalog, model, tokenizer, args, device):
    """Return (review-group embeddings, gold product embeddings)."""
    flat, owner = [], []
    for row, inst in enumerate(instances):
        for review in get_reviews(inst):
            flat.append(review)
            owner.append(row)
    review_emb = encode(flat, model, tokenizer, args.q_len, args.batch_size, device)
    owner = np.array(owner)
    groups = np.stack([review_emb[owner == r].mean(0) for r in range(len(instances))])
    groups /= np.linalg.norm(groups, axis=1, keepdims=True)

    docs = [item_text(catalog[inst["item_id"]]) for inst in instances]
    doc_emb = encode(docs, model, tokenizer, args.d_len, args.batch_size, device)
    return groups, doc_emb


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(TEXT_2)
    ax.spines["bottom"].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def plot_tsne(results, cat_names, cat_of, out_path, n_lines, seed):
    color_of = {c: SERIES_COLORS[i] if i < len(SERIES_COLORS) else OTHER_COLOR
                for i, c in enumerate(cat_names)}
    colors = np.array([color_of[c] for c in cat_of])
    n = len(cat_of)
    rng = np.random.RandomState(seed)
    line_idx = rng.choice(n, min(n_lines, n), replace=False)

    fig, axes = plt.subplots(1, len(results), figsize=(6.2 * len(results), 6.0), dpi=200)
    axes = np.atleast_1d(axes)
    for ax, (label, res) in zip(axes, results.items()):
        xy = res["xy"]
        q, d = xy[:n], xy[n:]
        for i in line_idx:
            ax.plot([q[i, 0], d[i, 0]], [q[i, 1], d[i, 1]], color=TEXT, linewidth=0.8,
                    alpha=0.7, zorder=1)
        ax.scatter(q[:, 0], q[:, 1], c=colors, s=9, alpha=0.75, linewidths=0, zorder=2)
        ax.scatter(d[:, 0], d[:, 1], c=colors, s=16, marker="x", linewidths=0.9,
                   alpha=0.85, zorder=2)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.set_title(f"{label}\nin-sample R@1 = {res['r1']:.3f}   "
                     f"cos(gold) = {res['cos_gold']:.2f}   cos(random) = {res['cos_rand']:.2f}",
                     fontsize=10, color=TEXT, loc="left")

    handles = [Line2D([], [], marker="o", linestyle="", color=color_of[c], markersize=6,
                      label=c) for c in cat_names]
    handles += [Line2D([], [], marker="o", linestyle="", color=TEXT_2, markersize=5,
                       label="review group"),
                Line2D([], [], marker="x", linestyle="", color=TEXT_2, markersize=6,
                       label="gold product"),
                Line2D([], [], color=TEXT, linewidth=0.8, label="matching pair")]
    fig.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)),
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("t-SNE of review-group and product embeddings (validation sample, "
                 "coloured by top-level category)", fontsize=12, color=TEXT, x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_similarity(results, out_path):
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 3.6), dpi=200,
                             sharey=False)
    axes = np.atleast_1d(axes)
    for ax, (label, res) in zip(axes, results.items()):
        lo = min(res["sim_gold"].min(), res["sim_rand"].min())
        hi = max(res["sim_gold"].max(), res["sim_rand"].max())
        bins = np.linspace(lo, hi, 40)
        ax.hist(res["sim_rand"], bins=bins, color=SERIES_COLORS[1], alpha=0.6,
                label="random product", edgecolor="white", linewidth=0.5)
        ax.hist(res["sim_gold"], bins=bins, color=SERIES_COLORS[0], alpha=0.6,
                label="gold product", edgecolor="white", linewidth=0.5)
        ax.set_title(label, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Cosine similarity to the review group", fontsize=9, color=TEXT)
        ax.set_ylabel("Count", fontsize=9, color=TEXT)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        style_axes(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--models", nargs="+",
                    default=["zero-shot=microsoft/mpnet-base",
                             "fine-tuned=checkpoints/dense_ft8"],
                    help="label=path pairs; path is a hub name, a model folder or a weight file")
    ap.add_argument("--base_model", default="microsoft/mpnet-base",
                    help="architecture used when a checkpoint is a plain state dict")
    ap.add_argument("--tokenizer", default="microsoft/mpnet-base")
    ap.add_argument("--n_cats", type=int, default=8)
    ap.add_argument("--n_per_cat", type=int, default=200)
    ap.add_argument("--q_len", type=int, default=128)
    ap.add_argument("--d_len", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--perplexity", type=float, default=30.0)
    ap.add_argument("--n_lines", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="figures")
    ap.add_argument("--cache_dir", default="outputs")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    train = records(load_json_any(os.path.join(args.data_dir, "train_gold.json")))
    catalog = {str(r["item_id"]): r for r in
               records(load_json_any(os.path.join(args.data_dir, "catalog.json")))}
    # Same held-out split as training, so the fine-tuned model has not seen these pairs.
    _, val = train_val_split(train)
    for inst in val:
        inst["item_id"] = str(inst["item_id"])

    chosen, cat_names = sample_instances(val, args.n_cats, args.n_per_cat, args.seed)
    instances = [val[i] for i in chosen]
    cat_of = [top_level(inst.get("category_path")) for inst in instances]
    print(f"{len(instances)} validation instances from {len(cat_names)} categories: "
          + ", ".join(cat_names))

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    results = {}
    rng = np.random.RandomState(args.seed)
    rand_perm = rng.permutation(len(instances))
    for spec in args.models:
        label, path = spec.split("=", 1)
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", label)
        cache = os.path.join(args.cache_dir, f"tsne_cache_{safe}.npz")
        if os.path.exists(cache):
            data = np.load(cache)
            q, d = data["q"], data["d"]
            print(f"[{label}] loaded cached embeddings from {cache}")
        else:
            print(f"[{label}] encoding with {path}")
            model = load_encoder(path, args.base_model, device)
            q, d = encode_instances(instances, catalog, model, tokenizer, args, device)
            np.savez(cache, q=q, d=d)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()

        sims = q @ d.T
        sim_gold = np.diag(sims)
        # Random product = gold product of a different instance in the sample.
        rand_idx = np.where(rand_perm == np.arange(len(q)), (rand_perm + 1) % len(q),
                            rand_perm)
        sim_rand = sims[np.arange(len(q)), rand_idx]
        r1 = float((sims.argmax(1) == np.arange(len(q))).mean())

        tsne = TSNE(n_components=2, perplexity=args.perplexity, metric="cosine",
                    init="pca", random_state=args.seed)
        xy = tsne.fit_transform(np.vstack([q, d]))
        results[label] = dict(xy=xy, sim_gold=sim_gold, sim_rand=sim_rand, r1=r1,
                              cos_gold=float(sim_gold.mean()),
                              cos_rand=float(sim_rand.mean()))
        print(f"[{label}] in-sample R@1={r1:.4f}  mean cos gold={sim_gold.mean():.3f}  "
              f"random={sim_rand.mean():.3f}")

    plot_tsne(results, cat_names, cat_of, os.path.join(args.out_dir, "tsne_embeddings.png"),
              args.n_lines, args.seed)
    plot_similarity(results, os.path.join(args.out_dir, "similarity_hist.png"))


if __name__ == "__main__":
    main()

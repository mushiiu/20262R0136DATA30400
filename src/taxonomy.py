"""Helpers for reading the category taxonomy and building the label graph."""
import re

import numpy as np

_SEPS = [" > ", ">", " / ", "/", "|"]


def split_path(path):
    """Split a category path string (or list) into a tuple of level names."""
    if isinstance(path, (list, tuple)):
        return tuple(str(p).strip() for p in path if str(p).strip())
    s = str(path).strip()
    for sep in _SEPS:
        if sep in s:
            return tuple(p.strip() for p in s.split(sep) if p.strip())
    return (s,)


def path_key(path):
    """Canonical string for a category path, used as a dictionary key."""
    return " > ".join(split_path(path))


def load_taxonomy(path="data/category_taxonomy.txt"):
    """Return the list of canonical category paths (file order, no duplicates)."""
    keys, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = re.sub(r"^\s*\d+[\t,:]\s*", "", line).strip()  # drop optional leading index
            if not line:
                continue
            k = path_key(line)
            if k not in seen:
                seen.add(k)
                keys.append(k)
    return keys


def label_adjacency(keys):
    """Normalized adjacency D^-1/2 (A + I) D^-1/2 over category paths.

    Two categories are connected when they share the same parent path
    (siblings in the taxonomy tree).
    """
    n = len(keys)
    parent_of = [" > ".join(split_path(k)[:-1]) for k in keys]
    groups = {}
    for i, p in enumerate(parent_of):
        groups.setdefault(p, []).append(i)
    A = np.eye(n, dtype=np.float32)
    n_edges = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        for i in members:
            for j in members:
                if i != j:
                    A[i, j] = 1.0
                    n_edges += 1
    d = A.sum(1)
    d_inv_sqrt = 1.0 / np.sqrt(d)
    A_hat = A * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]
    return A_hat, n_edges // 2

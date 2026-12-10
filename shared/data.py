"""Corpus preparation helpers: cleaning, de-duplication, stratified split, leakage check.

Everything here is deterministic given a seed and uses only numpy + stdlib, so the
same functions run in the loader (training/prepare_data.py), in the tests, and are
documented in the README.
"""
from __future__ import annotations

import hashlib
import html
import re
from typing import Dict, List, Sequence

import numpy as np

_URL = re.compile(r"https?://\S+")
_WS = re.compile(r"\s+")
# ag_news contains literal backslash line-break artefacts like "word \\ word".
_BACKSLASH = re.compile(r"\s*\\+\s*")


def clean_text(text: str) -> str:
    """Decode HTML entities, drop URLs and backslash artefacts, collapse whitespace."""
    t = html.unescape(str(text))
    t = _URL.sub(" ", t)
    t = _BACKSLASH.sub(" ", t)
    return _WS.sub(" ", t).strip()


def normalize_for_dedup(text: str) -> str:
    """Key used to detect duplicates: lowercase, alphanumerics only."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def text_sha256(text: str, salt: str = "") -> str:
    return hashlib.sha256((salt + text).encode("utf-8")).hexdigest()


def dedup_key(text: str) -> str:
    return text_sha256(normalize_for_dedup(text))


def stratified_split(
    labels: Sequence[int], fractions: Dict[str, float], seed: int
) -> List[str]:
    """Assign each example a split name, stratified by label, reproducibly.

    Each class is shuffled with its own seeded RNG and cut at the cumulative
    fractions, so class proportions are (almost exactly) preserved in every split.
    """
    names = list(fractions)
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1")
    labels = np.asarray(labels)
    out = [""] * len(labels)
    rng = np.random.default_rng(seed)
    for cls in sorted(set(labels.tolist())):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        cuts = np.cumsum([fractions[n] for n in names])[:-1]
        bounds = (cuts * len(idx)).round().astype(int)
        for name, part in zip(names, np.split(idx, bounds)):
            for i in part:
                out[int(i)] = name
    return out


def check_no_leakage(texts: Sequence[str], splits: Sequence[str]) -> None:
    """Raise if any (normalised) text appears in more than one split, or twice at all."""
    seen: Dict[str, str] = {}
    for t, s in zip(texts, splits):
        k = dedup_key(t)
        if k in seen:
            raise AssertionError(
                f"leakage: duplicate text in splits {seen[k]!r} and {s!r}: {t[:60]!r}"
            )
        seen[k] = s


def class_balance(labels: Sequence[int], splits: Sequence[str], class_names: Sequence[str]) -> dict:
    out: dict = {}
    for split in sorted(set(splits)):
        counts = {n: 0 for n in class_names}
        for l, s in zip(labels, splits):
            if s == split:
                counts[class_names[int(l)]] += 1
        out[split] = counts
    return out


def length_distribution(lengths: Sequence[int]) -> dict:
    a = np.asarray(lengths, dtype=float)
    if a.size == 0:
        return {}
    q = np.percentile(a, [5, 25, 50, 75, 95])
    return {
        "n": int(a.size), "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()),
        "p5": float(q[0]), "p25": float(q[1]), "p50": float(q[2]), "p75": float(q[3]), "p95": float(q[4]),
    }

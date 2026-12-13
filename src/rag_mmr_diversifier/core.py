"""Maximal Marginal Relevance selection."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True, slots=True)
class Candidate:
    id: str
    text: str
    relevance: float

    def vector(self):
        return Counter(_TOKEN.findall(self.text.lower()))


def _cosine_counts(a, b):
    if not a or not b:
        return 0.0
    dot = sum(a[t] * b[t] for t in set(a) & set(b))
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def mmr_select(candidates, top_k=5, lambda_mult=0.7):
    if not 0 <= lambda_mult <= 1:
        raise ValueError("lambda_mult must be in [0, 1]")
    pool = list(candidates)
    selected: list[Candidate] = []
    vectors = {c.id: c.vector() for c in pool}
    while pool and len(selected) < int(top_k):
        best = None
        best_score = -2.0
        for candidate in pool:
            redundancy = 0.0
            if selected:
                redundancy = max(
                    _cosine_counts(vectors[candidate.id], vectors[s.id]) for s in selected
                )
            score = lambda_mult * float(candidate.relevance) - (1 - lambda_mult) * redundancy
            if score > best_score:
                best = candidate
                best_score = score
        if best is None:
            break
        selected.append(best)
        pool.remove(best)
    return selected


def explain_mmr(candidates, selected_ids, lambda_mult=0.7):
    by_id = {c.id: c for c in candidates}
    out = []
    chosen = []
    for doc_id in selected_ids:
        candidate = by_id.get(doc_id)
        if candidate is None:
            continue
        redundancy = 0.0
        if chosen:
            redundancy = max(
                _cosine_counts(candidate.vector(), by_id[s].vector()) for s in chosen if s in by_id
            )
        score = lambda_mult * candidate.relevance - (1 - lambda_mult) * redundancy
        out.append(
            {
                "id": doc_id,
                "relevance": candidate.relevance,
                "redundancy": round(redundancy, 4),
                "mmr_score": round(score, 4),
            }
        )
        chosen.append(doc_id)
    return out

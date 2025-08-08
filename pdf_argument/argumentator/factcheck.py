from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class CrossRef:
    claim: str
    found_in_other: bool
    overlap_score: float  # 0..1 simple token overlap


def _tokenize(s: str) -> List[str]:
    return [t.lower() for t in s.split() if t.isalpha() or t.isalnum()]


def cross_reference_claims(alpha_claims: List[str], beta_text: str) -> List[CrossRef]:
    beta_tokens = set(_tokenize(beta_text))
    out: List[CrossRef] = []
    for c in alpha_claims:
        ctoks = _tokenize(c)
        if not ctoks:
            out.append(CrossRef(c, False, 0.0))
            continue
        overlap = sum(t in beta_tokens for t in ctoks) / len(ctoks)
        out.append(CrossRef(c, overlap > 0.15, overlap))
    return out



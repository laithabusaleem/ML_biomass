from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import re


STYLE_PRESETS: Dict[str, Dict[str, str]] = {
    "Academic": {
        "tone": "formal, evidence-driven, precise",
        "style": "Use citations-like phrasing and structured argumentation.",
    },
    "Casual": {
        "tone": "conversational, accessible",
        "style": "Use simple words, analogies, and friendly tone.",
    },
    "Political": {
        "tone": "persuasive, rhetorical",
        "style": "Use rhetorical questions and policy-oriented framing.",
    },
    "Sarcastic": {
        "tone": "witty, ironic",
        "style": "Use mild sarcasm; keep it respectful.",
    },
}


@dataclass
class Persona:
    name: str
    tone: str
    style: str
    claims: List[str]


def infer_claims(text: str, max_claims: int = 8) -> List[str]:
    # Naive claim extraction: split by sentences and pick informative ones
    sentences = re.split(r"(?<=[.!?])\s+", text)
    candidates = [s.strip() for s in sentences if len(s.strip()) > 40]
    # Prefer lines with strong verbs or data words
    scored = []
    for s in candidates:
        score = sum(int(k in s.lower()) for k in ["significant", "increase", "decrease", "evidence", "data", "study", "result", "impact", "should", "must"])
        scored.append((score, s))
    scored.sort(key=lambda x: (-x[0], -len(x[1])))
    return [s for _, s in scored[:max_claims]]


def build_persona(name: str, summary_text: str, style: str = "Academic") -> Persona:
    preset = STYLE_PRESETS.get(style, STYLE_PRESETS["Academic"])
    claims = infer_claims(summary_text)
    return Persona(name=name, tone=preset["tone"], style=preset["style"], claims=claims)



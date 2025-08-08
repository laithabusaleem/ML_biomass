from __future__ import annotations

from typing import Dict


def heuristic_argument_strength(text: str) -> float:
    """Very simple heuristic: length + presence of signal words.

    Returns a score in [0, 1].
    """
    if not text:
        return 0.0
    length_score = min(len(text) / 1200.0, 1.0)
    signal_words = [
        "evidence",
        "data",
        "study",
        "analysis",
        "statistically",
        "significant",
        "however",
        "therefore",
        "because",
    ]
    signal_score = sum(w in text.lower() for w in signal_words) / 10.0
    return max(0.0, min((length_score * 0.6 + signal_score * 0.4), 1.0))


def score_round(agent_alpha_text: str, agent_beta_text: str) -> Dict[str, float]:
    return {
        "alpha_strength": heuristic_argument_strength(agent_alpha_text),
        "beta_strength": heuristic_argument_strength(agent_beta_text),
    }



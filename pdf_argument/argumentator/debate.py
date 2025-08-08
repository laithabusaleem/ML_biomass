from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import os
import requests

from .agents import Persona
from .prompts import (
    SYSTEM_DEBATE_TEMPLATE,
    OPENING_STATEMENT_TEMPLATE,
    REBUTTAL_TEMPLATE,
    MODERATOR_SUMMARY_TEMPLATE,
    bulletify_claims,
)
from .scoring import score_round


@dataclass
class DebateRound:
    alpha_text: str
    beta_text: str
    scores: Dict[str, float]


@dataclass
class DebateTranscript:
    opening_alpha: str
    opening_beta: str
    rounds: List[DebateRound] = field(default_factory=list)
    moderator_summary: Optional[str] = None


def _format_template(template: str, persona: Persona) -> str:
    return template.format(
        agent_name=persona.name,
        tone=persona.tone,
        style=persona.style,
        claims_bulleted=bulletify_claims(persona.claims),
    )


def _generate_with_openrouter(prompt: str, model: str) -> Optional[str]:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return None
    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
            },
            json={
                "model": model or "openai/gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": SYSTEM_DEBATE_TEMPLATE},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception:
        return None


def _generate_with_openai(prompt: str, model: str) -> Optional[str]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model or "gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": SYSTEM_DEBATE_TEMPLATE},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]
    except Exception:
        return None


def _generate_text(prompt: str, provider: str, model_name: Optional[str]) -> str:
    provider = (provider or "stub").lower()
    if provider == "openrouter":
        out = _generate_with_openrouter(prompt, model_name or "openai/gpt-4o-mini")
        if out:
            return out
    elif provider == "openai":
        out = _generate_with_openai(prompt, model_name or "gpt-4o-mini")
        if out:
            return out
    # Fallback deterministic stub
    return prompt.split("\n", 1)[-1][:800]


def run_debate(
    alpha: Persona,
    beta: Persona,
    style: str = "Academic",
    num_rebuttal_rounds: int = 2,
    include_moderator_summary: bool = True,
    provider: str = "stub",
    model_name: Optional[str] = None,
) -> DebateTranscript:
    opening_alpha_prompt = _format_template(OPENING_STATEMENT_TEMPLATE, alpha)
    opening_beta_prompt = _format_template(OPENING_STATEMENT_TEMPLATE, beta)
    opening_alpha = _generate_text(opening_alpha_prompt, provider, model_name)
    opening_beta = _generate_text(opening_beta_prompt, provider, model_name)

    transcript = DebateTranscript(opening_alpha=opening_alpha, opening_beta=opening_beta)

    prev_alpha = opening_alpha
    prev_beta = opening_beta
    for _ in range(num_rebuttal_rounds):
        alpha_rebuttal_prompt = _format_template(REBUTTAL_TEMPLATE, alpha) + "\n" + prev_beta
        beta_rebuttal_prompt = _format_template(REBUTTAL_TEMPLATE, beta) + "\n" + prev_alpha
        alpha_text = _generate_text(alpha_rebuttal_prompt, provider, model_name)
        beta_text = _generate_text(beta_rebuttal_prompt, provider, model_name)
        scores = score_round(alpha_text, beta_text)
        transcript.rounds.append(DebateRound(alpha_text, beta_text, scores))
        prev_alpha, prev_beta = alpha_text, beta_text

    if include_moderator_summary:
        moderator_prompt = MODERATOR_SUMMARY_TEMPLATE
        transcript.moderator_summary = _generate_text(moderator_prompt, provider, model_name)

    return transcript



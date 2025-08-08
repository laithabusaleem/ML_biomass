from __future__ import annotations

SYSTEM_DEBATE_TEMPLATE = """
You are simulating a structured debate between two agents about a topic derived from two source documents.
Follow the requested style and structure, keep arguments grounded in the provided claims, and avoid fabrication.
"""

OPENING_STATEMENT_TEMPLATE = """
Agent {agent_name} (tone: {tone}; style: {style}) — Opening Statement
Claims:
{claims_bulleted}

Produce a 2-4 paragraph opening that captures the key position.
"""

REBUTTAL_TEMPLATE = """
Agent {agent_name} rebuts the other's points.
Reference specific claims when possible and address weaknesses or missing evidence.
Keep the tone: {tone}. Style: {style}. 1-3 paragraphs.
"""

MODERATOR_SUMMARY_TEMPLATE = """
Moderator: Provide a neutral summary of the key points from both agents.
Highlight areas of agreement, disagreement, and evidence strength.
"""

def bulletify_claims(claims: list[str]) -> str:
    return "\n".join(f"- {c}" for c in claims[:8])



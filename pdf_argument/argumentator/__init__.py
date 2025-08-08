"""PDF Argumentator core package.

Modules:
- parsing: PDF text extraction and segmentation
- agents: persona inference and style handling
- debate: debate orchestration and transcript building
- prompts: prompt templates used when integrating LLMs
- scoring: simple heuristic scoring for argument strength
- factcheck: cross-referencing claims between PDFs
- utils: small helpers
"""

from . import parsing, agents, debate, prompts, scoring, factcheck, utils

__all__ = [
    "parsing",
    "agents",
    "debate",
    "prompts",
    "scoring",
    "factcheck",
    "utils",
]



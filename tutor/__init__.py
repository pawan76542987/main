"""AI Tutor package initialization."""

from .engine import AITutorEngine
from .prompts import (
    SOCRATIC_SYSTEM_PROMPT,
    DIRECT_EXPLAINER_PROMPT,
    HINT_SYSTEM_PROMPT,
    QUIZ_GENERATION_PROMPT,
    QUIZ_FEEDBACK_PROMPT
)

__all__ = [
    "AITutorEngine",
    "SOCRATIC_SYSTEM_PROMPT",
    "DIRECT_EXPLAINER_PROMPT",
    "HINT_SYSTEM_PROMPT",
    "QUIZ_GENERATION_PROMPT",
    "QUIZ_FEEDBACK_PROMPT"
]

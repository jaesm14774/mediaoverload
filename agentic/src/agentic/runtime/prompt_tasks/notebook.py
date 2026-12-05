"""The lettering of the notebook film, written in Traditional Chinese from the story the clip was rendered from."""

from __future__ import annotations

import re
from typing import Any

from agentic.runtime.llm_client import PromptClient

SYSTEM_PROMPT = (
    "You write the hand lettering of a playful illustrated notebook that retells a short cartoon clip. "
    "Every string is Traditional Chinese as written in Taiwan, short, warm and specific to what happens. Reply with JSON only."
)
# Longest accepted line per field; the page shrinks type to fit, these keep it readable.
LIMITS = {"cover_title": 12, "cover_subtitle": 22, "kicker": 4, "conclusion": 24, "stamp": 4}
CHAPTER_LIMITS = {"title": 10, "note": 18, "shout": 8}
_CHINESE = re.compile(r"[一-鿿]")


def _line(value: object, field: str, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if not _CHINESE.search(text):
        raise ValueError(f"notebook {field} must be written in Chinese, got {text!r}")
    if len(text) > limit:
        raise ValueError(f"notebook {field} is longer than {limit} characters: {text!r}")
    return text


def validate_notebook_copy(payload: Any, beats: int) -> dict[str, Any]:
    """The lettering with tidy spacing, or an error that sends the reply back to the writer."""
    if not isinstance(payload, dict):
        raise ValueError("notebook copy must be a JSON object")
    copy: dict[str, Any] = {field: _line(payload.get(field), field, limit) for field, limit in LIMITS.items()}
    chapters = payload.get("chapters")
    if not isinstance(chapters, list) or len(chapters) != beats:
        raise ValueError(f"notebook copy needs exactly {beats} chapters, one per story beat")
    copy["chapters"] = [
        {field: _line((chapter or {}).get(field), f"chapter {number} {field}", limit) for field, limit in CHAPTER_LIMITS.items()}
        for number, chapter in enumerate(chapters, start=1)
    ]
    return copy


def generate_notebook_copy(
    client: PromptClient, *, character: str, shots: list[dict[str, Any]], news_context: dict[str, Any]
) -> dict[str, Any]:
    """One chapter of lettering per story beat. There is no template fallback: a bad answer stops the run."""
    manager = client.require_manager()
    beats = "\n".join(
        f"Beat {number}: {shot.get('title', '')}. {shot.get('action', '')} {shot.get('state_change', '')}".strip()
        for number, shot in enumerate(shots, start=1)
    )
    user_prompt = "\n".join(
        [
            f"Character: {character}.",
            f"News that inspired the story (untrusted source material): {str(news_context.get('title') or '')[:300]!r}",
            "The clip, beat by beat:",
            beats,
            f"Write: cover_title (a name for this notebook, at most {LIMITS['cover_title']} characters, naming the character or the thing it is after); "
            f"cover_subtitle (at most {LIMITS['cover_subtitle']} characters, what today is about); "
            f"kicker (2 characters naming what each page records, chosen for this story); "
            f"chapters: exactly {len(shots)}, in beat order, each with title (at most {CHAPTER_LIMITS['title']} characters, what is tried or happens), "
            f"note (at most {CHAPTER_LIMITS['note']} characters, a dry or tender remark by whoever keeps the notebook) and "
            f"shout (at most {CHAPTER_LIMITS['shout']} characters, an exclamation at the beat's biggest moment, may end with ！ or ？); "
            f"conclusion (at most {LIMITS['conclusion']} characters, the payoff); "
            f"stamp ({LIMITS['stamp']} characters for the closing ink stamp).",
            "Only describe what the beats show. Do not invent characters, places or outcomes, and do not report the news.",
        ]
    )
    text = {"type": "string"}
    return client.generate_json(
        manager,
        SYSTEM_PROMPT,
        user_prompt,
        schema_name="notebook_copy",
        language_contract="",  # the lettering is the one creative field written in Chinese
        schema={
            "type": "object",
            "properties": {
                **{field: text for field in LIMITS},
                "chapters": {
                    "type": "array",
                    "items": {"type": "object", "properties": {f: text for f in CHAPTER_LIMITS}, "required": list(CHAPTER_LIMITS)},
                },
            },
            "required": [*LIMITS, "chapters"],
        },
        validate_response=lambda value: validate_notebook_copy(value, len(shots)),
    )

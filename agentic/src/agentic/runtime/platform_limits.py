"""Length rules of the social platforms, shared by writing, packaging and publishing."""

from __future__ import annotations

THREADS_TEXT_MAX = 500

TWITTER_WEIGHTED_LIMIT = 280
# What a generated X version may weigh before its hashtags, leaving room for some.
TWITTER_CAPTION_WEIGHT_MAX = 230
# X counts these code point ranges as 1 and everything else, such as CJK and emoji, as 2.
_TWITTER_LIGHT_RANGES = ((0x0000, 0x10FF), (0x2000, 0x200D), (0x2010, 0x201F), (0x2032, 0x2037))


def _twitter_char_weight(char: str) -> int:
    code = ord(char)
    return 1 if any(low <= code <= high for low, high in _TWITTER_LIGHT_RANGES) else 2


def twitter_weight(text: str) -> int:
    return sum(map(_twitter_char_weight, text))


def join_post_text(caption: str, hashtags: str | None) -> str:
    return "\n\n".join(part for part in (str(caption or "").strip(), str(hashtags or "").strip()) if part)


def fit_twitter_hashtags(caption: str, hashtags: str) -> str:
    """Drop trailing hashtags until the post fits X; the words are never touched."""
    tags = str(hashtags or "").split()
    while tags and twitter_weight(join_post_text(caption, " ".join(tags))) > TWITTER_WEIGHTED_LIMIT:
        tags.pop()
    return " ".join(tags)


def fit_twitter_text(text: str) -> str:
    """Last guard at the publishing boundary for text that was not written to fit."""
    if twitter_weight(text) <= TWITTER_WEIGHTED_LIMIT:
        return text
    budget = TWITTER_WEIGHTED_LIMIT - 3
    kept: list[str] = []
    for char in text:
        budget -= _twitter_char_weight(char)
        if budget < 0:
            break
        kept.append(char)
    return "".join(kept).rstrip() + "..."

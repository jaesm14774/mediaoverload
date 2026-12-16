"""Pure checks for news selections used by creative runtime components."""

from __future__ import annotations

import re


class UnsuitableNewsError(ValueError):
    """The scene writer found nothing in the article a cute character can gently live through."""


# A tone-fit pick feeds cute characters. Harm, crime, scandal and disaster are not light material even in an
# allowed category, and neither are fortune-telling, drugs and treatments, or a roundup with no event of its own
# (12-16: a sexual-harassment drama, a weight-loss injection and "today's front pages" became loop props).
_HEAVY_TOPIC = re.compile(
    "性騷|性侵|猥褻|強暴|偷拍|外遇|不倫|殺|命案|身亡|死亡|喪命|遺體|車禍|墜樓|重傷|受傷|自殺|霸凌|虐|詐騙|毒品|"
    "槍|爆炸|火警|火災|地震|空襲|飛彈|戰爭|恐攻|綁架|失蹤|"
    "命理|運勢|星座|生肖|風水|算命|天赦日|犯太歲|"
    "藥|針劑|瘦瘦針|疫苗|健保給付|癌|"
    "頭版|一覽|懶人包|重點新聞"
)


def is_light_news(title: str, keyword: str) -> bool:
    """False when the headline or keywords name harm, crime, scandal, disaster, fortune-telling, drugs or a roundup."""
    return not _HEAVY_TOPIC.search(f"{title or ''} {keyword or ''}")


def is_usable_news_selection(title: str, keyword: str) -> bool:
    """A valid headline stays usable when keyword extraction is missing."""
    title_text = str(title or "").strip()
    if not title_text:
        return False
    if title_text.casefold() in {"...", "…", "n/a", "na", "null", "unknown", "untitled"}:
        return False
    return any(character.isalnum() for character in title_text)


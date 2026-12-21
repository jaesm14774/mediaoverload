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
    "告別式|痛失|病逝|辭世|追思|喪禮|"
    "命理|運勢|星座|生肖|風水|算命|天赦日|犯太歲|"
    "藥|針劑|瘦瘦針|疫苗|健保給付|癌|"
    "頭版|一覽|懶人包|重點新聞"
)


# A story needs people who want something from each other. This names a relationship in the headline or keywords;
# it is a filter for material with a human situation in it, not a list that chooses the theme (the news does).
_HUMAN_RELATION = re.compile(
    "媽媽|爸爸|母親|父親|父母|子女|兒子|女兒|孩子|孩童|母子|母女|父子|父女|親子|祖孫|阿嬤|阿媽|阿公|奶奶|爺爺|外婆|外公|"
    "婆婆|公公|媳婦|女婿|老公|老婆|丈夫|太太|夫妻|情侶|男友|女友|前任|閨蜜|好友|朋友|同事|鄰居|室友|師生|同學|"
    "兄弟|姊妹|姐妹|手足|家人|長輩|獨居|看護|寵物|毛孩|愛犬|愛貓"
)


_QUOTED_SPEECH = re.compile(r"[「“\"].{2,}?[」”\"]")
# A body that is about people talking to each other names the relationship again and again and quotes someone.
HUMAN_INTERACTION_MIN_MENTIONS = 3


def names_human_situation(title: str, keyword: str) -> bool:
    """True when the headline or keywords name people in a relationship (family, friends, neighbours, colleagues, a pet)."""
    return bool(_HUMAN_RELATION.search(f"{title or ''} {keyword or ''}"))


def shows_human_interaction(content: str) -> bool:
    """True when the article body keeps naming a relationship and quotes someone speaking, so there is a situation to seed."""
    text = str(content or "")
    return len(_HUMAN_RELATION.findall(text)) >= HUMAN_INTERACTION_MIN_MENTIONS and bool(_QUOTED_SPEECH.search(text))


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


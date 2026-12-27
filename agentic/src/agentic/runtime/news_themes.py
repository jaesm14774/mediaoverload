"""Find what the season is talking about from news history alone.

A season theme is a word that many different stories use this week, far more
than a month ago, that they still use in the last two days, and that also rose
in the same weeks of earlier years. No holiday calendar or word list is
involved.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import log
from typing import Any

from agentic.runtime.news_grounding import is_usable_news_selection
from agentic.runtime.news_selection import (
    CONCRETE_ACTION_TERMS,
    NewsCandidateDecision,
    is_traceable_news,
)


SEASON_THEME_SHARE = 1 / 3
"""How often a run takes the season theme instead of ordinary news selection."""

YEAR = timedelta(days=364)  # keeps the weekday
EARLIER_YEARS = 2
RECENT_DAYS = 7
# A week's total keeps a festival ranked days after it is over. Two days, not
# one: on a quiet day a small live theme has only a couple of headlines.
LATEST_WINDOW = timedelta(hours=48)
ARTICLE_FRESHNESS = timedelta(hours=72)
MIN_RECENT_SHARE = 0.003
MIN_RECENT_ARTICLES = 3
MIN_LIFT = 3.0
# Above this, most headlines with the word also share another phrase: one story retold.
MAX_COMPANION_SHARE = 0.15
TERM_LENGTHS = (2, 3, 4)

_CHINESE_RUN = re.compile(r"[一-鿿]+")


@dataclass(frozen=True, slots=True)
class SeasonTheme:
    term: str
    article_count: int
    weight: float


def season_windows(reference_time: datetime) -> dict[str, Any]:
    """The publication windows a theme is judged over, as (start, end) pairs."""
    now = reference_time
    return {
        "recent": (now - timedelta(days=RECENT_DAYS), now),
        "latest": (now - LATEST_WINDOW, now),
        "baseline": (now - timedelta(days=56), now - timedelta(days=28)),
        # Two weeks either side of the date: lunar holidays move between years.
        "earlier_years": [
            (
                (now - YEAR * age - timedelta(days=14), now - YEAR * age + timedelta(days=14)),
                (now - YEAR * age - timedelta(days=70), now - YEAR * age - timedelta(days=35)),
            )
            for age in range(1, EARLIER_YEARS + 1)
        ],
    }


def _title_terms(title: str) -> set[str]:
    return {
        run[start:start + size]
        for run in _CHINESE_RUN.findall(title)
        for size in TERM_LENGTHS
        for start in range(len(run) - size + 1)
    }


def _lift(count: int, titles: list[str], term: str, quiet: list[str]) -> float:
    quiet_count = sum(1 for title in quiet if term in title)
    return (count / len(titles)) / ((quiet_count + 1) / len(quiet))


def _companion_share(term: str, titles: list[str]) -> float:
    """The share of the term's headlines that also carry one same other phrase."""
    companions: Counter[str] = Counter()
    for title in titles:
        rest = "".join(filter(str.isalnum, title)).replace(term, "|")
        companions.update(
            {
                rest[start:start + 3]
                for start in range(len(rest) - 2)
                if "|" not in rest[start:start + 3]
            }
        )
    return max(companions.values(), default=0) / len(titles)


def find_season_themes(
    *,
    recent: list[str],
    latest: list[str],
    baseline: list[str],
    earlier_years: list[tuple[list[str], list[str]]],
) -> list[SeasonTheme]:
    """Rank the words that are this season's topic, strongest first.

    Every argument holds headlines. Each earlier year is (the same weeks,
    the weeks well before them); without that history nothing is claimed.
    """
    if not recent or not latest or not baseline or not earlier_years:
        return []
    if any(not season or not quiet for season, quiet in earlier_years):
        return []

    headlines_by_term: dict[str, list[str]] = {}
    for title in recent:
        for term in _title_terms(title):
            headlines_by_term.setdefault(term, []).append(title)
    needed = max(MIN_RECENT_ARTICLES, MIN_RECENT_SHARE * len(recent))

    candidates: list[tuple[SeasonTheme, list[str]]] = []
    for term, headlines in headlines_by_term.items():
        count = len(headlines)
        if count < needed:
            continue
        if sum(1 for title in latest if term in title) < MIN_RECENT_SHARE * len(latest):
            continue
        lift = _lift(count, recent, term, baseline)
        if lift < MIN_LIFT:
            continue
        if any(
            _lift(sum(1 for title in season if term in title), season, term, quiet) < MIN_LIFT
            for season, quiet in earlier_years
        ):
            continue
        if _companion_share(term, headlines) > MAX_COMPANION_SHARE:
            continue
        candidates.append((SeasonTheme(term, count, count * log(lift)), headlines))

    themes: list[SeasonTheme] = []
    covered: set[str] = set()
    for theme, headlines in sorted(candidates, key=lambda item: (-item[0].weight, item[0].term)):
        # A fragment of a stronger word covers mostly the same headlines.
        if len(covered.intersection(headlines)) > len(set(headlines)) / 2:
            continue
        themes.append(theme)
        covered.update(headlines)
    return themes


def select_season_article(
    rows: list[dict[str, Any]],
    themes: list[SeasonTheme],
    *,
    reference_time: datetime,
    rng: Any,
) -> NewsCandidateDecision | None:
    """Draw a theme by strength, then one recent article whose headline names it."""
    fresh = [
        row
        for row in rows
        if isinstance(row.get("created_at"), datetime)
        and timedelta(0) <= reference_time - row["created_at"] <= ARTICLE_FRESHNESS
        and is_usable_news_selection(row.get("title", ""), row.get("keyword", ""))
        and is_traceable_news(row)
    ]
    about = {
        theme.term: [row for row in fresh if theme.term in str(row.get("title"))]
        for theme in themes
    }
    offered = [theme for theme in themes if about[theme.term]]
    if not offered:
        return None
    theme = rng.choices(offered, weights=[item.weight for item in offered], k=1)[0]
    articles = about[theme.term]
    happenings = [
        row
        for row in articles
        if any(action in str(row.get("title")) for action in CONCRETE_ACTION_TERMS)
    ]
    selected = rng.choice(happenings or articles)
    return NewsCandidateDecision(
        selected=selected,
        reason="season_theme",
        event_title=str(selected.get("title") or "").strip(),
        evidence={
            "season_theme": theme.term,
            "theme_article_count": theme.article_count,
            "themes": "、".join(item.term for item in themes),
        },
    )


def season_theme_clause(news_context: Any) -> str:
    """The instruction that keeps a season visible; empty for ordinary news."""
    theme = str((news_context or {}).get("season_theme") or "").strip()
    if not theme:
        return ""
    # No "right now": a series keeps this article long after its season.
    return (
        f"Season topic: the headline belongs to '{theme}', a topic that comes round every year. "
        "If it is a festival or a time of the year, make it recognisable at a glance in every picture and scene "
        "through concrete, visible things that belong to it, in the setting, clothing or action. "
        "If it is a yearly event, show that event's own setting and activity. If it is neither, ignore this line. "
        "Never rely on words, signs or logos to say it."
    )

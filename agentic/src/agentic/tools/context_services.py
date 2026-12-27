from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import random
import re
import tempfile
import textwrap
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from agentic.runtime.contracts import DEFAULT_DISCORD_REVIEW_TIMEOUT_SECONDS
from agentic.runtime.news_grounding import (
    is_light_news,
    names_human_situation,
    shows_human_interaction,
    is_usable_news_selection,
)
from agentic.runtime.news_selection import (
    is_traceable_news,
    select_news_candidate,
    select_random_news_inspiration,
)
from agentic.runtime.news_themes import (
    SEASON_THEME_SHARE,
    find_season_themes,
    season_windows,
    select_season_article,
)

# How many candidate articles a story-card pick reads before it gives up (one body fetch each).
HUMAN_SITUATION_PROBES = 40

REVIEW_MEDIA_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".mov", ".avi", ".webm", ".mkv", ".m4v"}
REVIEW_DOCUMENT_EXTENSIONS = {".md", ".txt"}
MAX_REVIEW_FILE_BYTES = 200 * 1024 * 1024
REVIEW_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm", ".mkv", ".m4v"}
# Discord's upload limit for servers without boosts; used when the channel does not report one.
DEFAULT_DISCORD_UPLOAD_LIMIT_BYTES = 10 * 1024 * 1024


def _load_env_once() -> None:
    if getattr(_load_env_once, "_loaded", False):
        return
    for env_path in ("media_overload.env", ".env"):
        path = Path(env_path)
        if path.exists():
            load_dotenv(path)
            break
    setattr(_load_env_once, "_loaded", True)


def _logger() -> logging.Logger:
    return logging.getLogger(os.getenv("AGENTIC_RUN_LOGGER_NAME", "mediaoverload.agentic"))


@dataclass(slots=True)
class NewsSelection:
    title: str
    keyword: str
    category: str = ""
    created_at: str = ""
    content: str = ""
    url: str = ""
    source: str = ""
    selection_reason: str = "regular_fallback"
    event_title: str = ""
    selection_evidence: dict[str, Any] | None = None
    season_theme: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "keyword": self.keyword,
            "category": self.category,
            "created_at": self.created_at,
            "content": self.content,
            "url": self.url,
            "source": self.source,
            "selection_reason": self.selection_reason,
            "event_title": self.event_title,
            "selection_evidence": dict(self.selection_evidence or {}),
            "season_theme": self.season_theme,
        }


class NewsContextService:
    DEFAULT_EXCLUDE_CATEGORIES = (
        "政治",
        "兩岸",
        "美股雷達",
        "A股港股",
        "財經雲",
        "股市",
        "台股新聞",
        "理財",
        "股票",
        "大陸房市",
        "美股",
        "港股",
        "A股",
        "債券",
        "新股上市",
        "指數",
        "外資",
        "法人",
        "主力",
        "台股盤勢",
        "大陸政經",
        "幣圈",
        "美股預估",
        "ETF",
        "外匯",
    )
    # A cute character should not play in crime, accident, geopolitical or election news.
    # This is a tone-fit filter for stories that fuse news with a character, not a variety list.
    TONE_FIT_EXCLUDE_CATEGORIES = (*DEFAULT_EXCLUDE_CATEGORIES, "社會", "國際", "全球", "選舉")

    def __init__(self) -> None:
        _load_env_once()

    def is_configured(self) -> bool:
        return all(
            os.getenv(key)
            for key in ("mysql_host", "mysql_port", "mysql_user", "mysql_password", "mysql_db_name")
        )

    def _connect(self) -> Any:
        import pymysql

        return pymysql.connect(
            host=os.getenv("mysql_host"),
            port=int(os.getenv("mysql_port", "3306")),
            user=os.getenv("mysql_user"),
            password=os.getenv("mysql_password"),
            database=os.getenv("mysql_db_name"),
            charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
        )

    def news_by_url(self, article_url: str) -> NewsSelection:
        """Load one specific article so two runs can work from the same news."""
        if not self.is_configured():
            raise RuntimeError("MySQL is not configured; cannot look up the pinned news.")
        connection = self._connect()
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT title, keyword, category, created_at, content,
                           article_url AS url, source
                    FROM news_ch.news
                    WHERE article_url = %s
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    [article_url],
                )
                row = cursor.fetchone()
        finally:
            connection.close()
        if row is None:
            raise ValueError(f"No news article found for url {article_url!r}")
        return NewsSelection(
            title=str(row.get("title") or "").strip(),
            keyword=str(row.get("keyword") or "").strip(),
            category=str(row.get("category") or "").strip(),
            created_at=str(row.get("created_at") or "").strip(),
            content=str(row.get("content") or "").strip(),
            url=str(row.get("url") or "").strip(),
            source=str(row.get("source") or "").strip(),
            selection_reason="pinned_by_url",
        )

    def select_news(
        self,
        *,
        lookback_days: int = 7,
        limit: int = 5000,
        exclude_categories: list[str] | None = None,
        include_categories: list[str] | None = None,
        random_inspiration: bool = False,
        human_situation: bool = False,
        random_source: Any | None = None,
    ) -> NewsSelection | None:
        if not self.is_configured():
            _logger().info("news.fetch.skipped | reason=mysql_not_configured")
            return None

        categories = list(exclude_categories or self.DEFAULT_EXCLUDE_CATEGORIES)
        reference_time = datetime.now()
        chooser = random_source or random.SystemRandom()
        if not human_situation and chooser.random() < SEASON_THEME_SHARE:
            themed = self._select_season_news(categories, reference_time, chooser)
            if themed is not None:
                return themed
        date_filter = (reference_time - timedelta(days=max(1, int(lookback_days)))).strftime("%Y-%m-%d %H:%M:%S")
        six_hours_ago = (reference_time - timedelta(hours=6)).strftime("%Y-%m-%d %H:%M:%S")
        one_day_ago = (reference_time - timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")
        two_days_ago = (reference_time - timedelta(hours=48)).strftime("%Y-%m-%d %H:%M:%S")
        current_time = reference_time.strftime("%Y-%m-%d %H:%M:%S")
        excluded_category_pattern = self._category_pattern(categories)
        query = """
            SELECT id, title, keyword, category, created_at, article_url AS url, source
            FROM news_ch.news
            WHERE category IS NOT NULL
              AND category NOT REGEXP %s
              AND category REGEXP %s
              AND created_at >= %s
              AND created_at <= %s
            ORDER BY created_at DESC, id DESC
            LIMIT %s
        """
        params: list[Any] = [
            excluded_category_pattern,
            self._category_pattern(include_categories) if include_categories else ".",
            date_filter,
            current_time,
            max(1, int(limit)),
        ]
        volume_query = """
            SELECT
                SUM(created_at >= %s) AS total_6h,
                SUM(created_at >= %s) AS total_24h,
                SUM(created_at >= %s AND created_at < %s) AS total_previous_24h
            FROM news_ch.news
            WHERE created_at >= %s AND created_at < %s
        """
        volume_params = [
            six_hours_ago,
            one_day_ago,
            two_days_ago,
            one_day_ago,
            two_days_ago,
            current_time,
        ]
        ptt_query = """
            SELECT title, board, created_at, create_time, comment_count, like_count,
                   neutral_count, dislike_count
            FROM ptt_article
            WHERE created_at >= %s AND created_at < %s
            ORDER BY created_at DESC, id DESC
            LIMIT %s
        """
        ptt_params = [two_days_ago, current_time, 3000]

        _logger().info("news.fetch.start | lookback_days=%s | limit=%s", lookback_days, limit)
        connection = self._connect()
        ptt_rows: list[dict[str, Any]] = []
        news_volume: dict[str, int] = {"6h": 0, "24h": 0, "previous_24h": 0}
        try:
            with connection.cursor() as cursor:
                cursor.execute(query, params)
                rows = list(cursor.fetchall() or [])
                if not random_inspiration:
                    cursor.execute(volume_query, volume_params)
                    volume_row = cursor.fetchone() or {}
                    news_volume = {
                        "6h": int(volume_row.get("total_6h") or 0),
                        "24h": int(volume_row.get("total_24h") or 0),
                        "previous_24h": int(volume_row.get("total_previous_24h") or 0),
                    }
                    try:
                        cursor.execute(ptt_query, ptt_params)
                        ptt_rows = list(cursor.fetchall() or [])
                    except Exception as exc:
                        _logger().warning(
                            "news.fetch.ptt_unavailable | error=%s", type(exc).__name__
                        )
            rows = [
                row
                for row in rows
                if is_usable_news_selection(row.get("title", ""), row.get("keyword", ""))
                and is_traceable_news(row)
                and (not random_inspiration or is_light_news(row.get("title", ""), row.get("keyword", "")))
                and (not human_situation or names_human_situation(row.get("title", ""), ""))
            ]
            if not rows:
                _logger().info("news.fetch.empty | reason=no_traceable_usable_news_rows")
                return None
            if human_situation:
                decision = self._pick_with_human_interaction(connection, rows, random_source)
                if decision is None:
                    _logger().info("news.fetch.empty | reason=no_article_with_human_interaction")
                    return None
                return self._complete_selection(connection, decision)
            decision = (
                select_random_news_inspiration(rows, rng=random_source)
                if random_inspiration
                else select_news_candidate(
                    rows,
                    ptt_rows=ptt_rows,
                    news_volume=news_volume,
                    reference_time=reference_time,
                )
            )
            return self._complete_selection(connection, decision)
        finally:
            connection.close()

    @staticmethod
    def _category_pattern(categories: list[str]) -> str:
        return (
            r"(^|[;；,，|])\s*(?:"
            + "|".join(re.escape(category) for category in categories)
            + r")\s*($|[;；,，|])"
        )

    def _select_season_news(
        self, categories: list[str], reference_time: datetime, chooser: Any
    ) -> NewsSelection | None:
        """An article about this season's topic, or None when the news shows no season."""
        # A season post is a cheerful one, whatever the caller would otherwise allow.
        pattern = self._category_pattern(
            list(dict.fromkeys([*categories, *self.TONE_FIT_EXCLUDE_CATEGORIES]))
        )
        windows = season_windows(reference_time)
        query = """
            SELECT {columns}
            FROM news_ch.news
            WHERE category IS NOT NULL
              AND category NOT REGEXP %s
              AND created_at >= %s
              AND created_at < %s
        """
        connection = self._connect()
        try:
            with connection.cursor() as cursor:

                def titles(window: tuple[datetime, datetime]) -> list[str]:
                    cursor.execute(query.format(columns="title"), [pattern, *window])
                    return [str(row.get("title") or "") for row in cursor.fetchall()]

                cursor.execute(
                    query.format(
                        columns="id, title, keyword, category, created_at, article_url AS url, source"
                    ),
                    [pattern, *windows["recent"]],
                )
                rows = list(cursor.fetchall() or [])
                themes = find_season_themes(
                    recent=[str(row.get("title") or "") for row in rows],
                    latest=titles(windows["latest"]),
                    baseline=titles(windows["baseline"]),
                    earlier_years=[
                        (titles(season), titles(quiet))
                        for season, quiet in windows["earlier_years"]
                    ],
                )
            decision = select_season_article(
                rows, themes, reference_time=reference_time, rng=chooser
            )
            if decision is None:
                _logger().info("news.season.none | themes=%s", len(themes))
                return None
            return self._complete_selection(connection, decision)
        finally:
            connection.close()

    @staticmethod
    def _pick_with_human_interaction(connection: Any, rows: list[dict[str, Any]], rng: Any | None) -> Any | None:
        """Draw articles at random until one body shows people in a relationship talking; None when none does."""
        remaining = list(rows)
        for _ in range(HUMAN_SITUATION_PROBES):
            if not remaining:
                break
            decision = select_random_news_inspiration(remaining, rng=rng)
            remaining.remove(decision.selected)
            with connection.cursor() as cursor:
                cursor.execute("SELECT content FROM news_ch.news WHERE id = %s", [decision.selected["id"]])
                content_row = cursor.fetchone() or {}
            if shows_human_interaction(content_row.get("content") or ""):
                return decision
        return None

    def _complete_selection(self, connection: Any, decision: Any) -> NewsSelection:
        """Load the chosen article's body, record the choice and return it."""
        selected = decision.selected
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT content FROM news_ch.news WHERE id = %s",
                [selected["id"]],
            )
            content_row = cursor.fetchone()
        if content_row is None:
            raise RuntimeError(
                "Selected news article disappeared before its content could be loaded."
            )
        selected["content"] = content_row.get("content")

        _logger().info("news.fetch.title | %s", str(selected.get("title") or "").strip())
        _logger().info(
            "news.fetch.selected | reason=%s | event_title=%s | evidence=%s | title=%s | keyword=%s | category=%s | source=%s | url=%s",
            decision.reason,
            decision.event_title,
            decision.evidence or {},
            str(selected.get("title") or "").strip(),
            str(selected.get("keyword") or "").strip(),
            str(selected.get("category") or "").strip(),
            str(selected.get("source") or "").strip(),
            str(selected.get("url") or selected.get("article_url") or "").strip(),
        )
        return NewsSelection(
            title=str(selected.get("title") or "").strip(),
            keyword=str(selected.get("keyword") or "").strip(),
            category=str(selected.get("category") or "").strip(),
            created_at=str(selected.get("created_at") or "").strip(),
            content=str(selected.get("content") or "").strip(),
            url=str(selected.get("url") or selected.get("article_url") or "").strip(),
            source=str(selected.get("source") or "").strip(),
            selection_reason=decision.reason,
            event_title=decision.event_title,
            selection_evidence=decision.evidence,
            season_theme=str((decision.evidence or {}).get("season_theme") or ""),
        )


class CharacterGroupSelectionError(RuntimeError):
    """Raised when a configured character group cannot produce a character."""


@dataclass(frozen=True, slots=True)
class CharacterGroupCandidate:
    name: str
    role_description: str = ""
    keywords: str = ""
    ability: str = ""
    status: int = 1
    weight: float = 1.0
    group_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role_description": self.role_description,
            "keywords": self.keywords,
            "ability": self.ability,
            "status": self.status,
            "weight": self.weight,
            **({"group_name": self.group_name} if self.group_name else {}),
        }


@dataclass(frozen=True, slots=True)
class CharacterGroupSelection:
    group_name: str
    selected_character: str
    candidates: tuple[CharacterGroupCandidate, ...]
    selection_source: str = "group_weighted_random"

    @property
    def selected_profile(self) -> dict[str, str]:
        for candidate in self.candidates:
            if candidate.name == self.selected_character:
                return {
                    "role_description": candidate.role_description,
                    "keywords": candidate.keywords,
                    "ability": candidate.ability,
                }
        return {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": "group",
            "subject_mode": "single",
            "group_name": self.group_name,
            "selected_character": self.selected_character,
            "candidate_count": len(self.candidates),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "selected_profile": self.selected_profile,
            "selection_source": self.selection_source,
        }


@dataclass(frozen=True, slots=True)
class CharacterPairSelection:
    """Select a primary subject from the configured group and a secondary subject.

    When ``is_same_group`` is true, both slots use the configured group.  When
    it is false, only the secondary slot uses the global active pool.  Sampling
    remains with replacement, so the two slots may still resolve to the same
    character when the global pool includes the configured group.
    """

    group_name: str
    is_same_group: bool
    selected_subjects: tuple[CharacterGroupCandidate, CharacterGroupCandidate]
    candidates: tuple[CharacterGroupCandidate, ...]
    secondary_candidates: tuple[CharacterGroupCandidate, ...]
    selection_source: str = "pair_weighted_random_with_replacement"

    @staticmethod
    def _subject_payload(candidate: CharacterGroupCandidate, role: str, group_name: str) -> dict[str, Any]:
        profile = {
            "role_description": candidate.role_description,
            "keywords": candidate.keywords,
            "ability": candidate.ability,
        }
        return {
            "role": role,
            "name": candidate.name,
            "group_name": candidate.group_name or group_name,
            "status": candidate.status,
            "weight": candidate.weight,
            "profile": profile,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": "two_character_interaction",
            "subject_mode": "two_character_interaction",
            "group_name": self.group_name,
            "is_same_group": self.is_same_group,
            "candidate_count": len(self.candidates),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "secondary_candidate_count": len(self.secondary_candidates),
            "secondary_candidates": [
                candidate.to_dict() for candidate in self.secondary_candidates
            ],
            "subjects": [
                self._subject_payload(self.selected_subjects[0], "primary", self.group_name),
                self._subject_payload(self.selected_subjects[1], "secondary", self.group_name),
            ],
            "selection_source": self.selection_source,
        }


class CharacterGroupSelectionService:
    """Select active, positively weighted roles from ``anime.anime_roles``."""

    _QUERY = """
        SELECT role_name_en, role_description, keywords, ability, status, weight
        FROM anime.anime_roles
        WHERE group_name = %s
          AND status = 1
          AND COALESCE(weight, 0) > 0
          AND COALESCE(role_name_en, '') != ''
        ORDER BY id
    """
    _GLOBAL_QUERY = """
        SELECT group_name, role_name_en, role_description, keywords, ability, status, weight
        FROM anime.anime_roles
        WHERE status = 1
          AND COALESCE(weight, 0) > 0
          AND COALESCE(role_name_en, '') != ''
        ORDER BY id
    """

    def __init__(self) -> None:
        _load_env_once()

    @staticmethod
    def is_configured() -> bool:
        return all(
            os.getenv(key)
            for key in ("mysql_host", "mysql_port", "mysql_user", "mysql_password", "mysql_db_name")
        )

    def get_candidates(self, group_name: str) -> tuple[CharacterGroupCandidate, ...]:
        normalized_group = str(group_name or "").strip()
        if not normalized_group:
            raise CharacterGroupSelectionError("Character group_name cannot be empty")
        if not self.is_configured():
            raise CharacterGroupSelectionError(
                f"Character group '{normalized_group}' requires configured MySQL connection settings"
            )

        import pymysql

        connection = pymysql.connect(
            host=os.getenv("mysql_host"),
            port=int(os.getenv("mysql_port", "3306")),
            user=os.getenv("mysql_user"),
            password=os.getenv("mysql_password"),
            database=os.getenv("mysql_db_name"),
            charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
        )
        try:
            with connection.cursor() as cursor:
                cursor.execute(self._QUERY, [normalized_group])
                rows = list(cursor.fetchall() or [])
        finally:
            connection.close()

        return self._parse_candidates(rows)

    @staticmethod
    def _parse_candidates(rows: list[dict[str, Any]]) -> tuple[CharacterGroupCandidate, ...]:
        candidates: list[CharacterGroupCandidate] = []
        for row in rows:
            name = str(row.get("role_name_en") or "").strip()
            try:
                weight = float(row.get("weight") or 0)
            except (TypeError, ValueError):
                weight = 0.0
            try:
                status = int(row.get("status") or 0)
            except (TypeError, ValueError):
                status = 0
            if not name or status != 1 or weight <= 0:
                continue
            candidates.append(
                CharacterGroupCandidate(
                    name=name,
                    role_description=str(row.get("role_description") or "").strip()[:1200],
                    keywords=str(row.get("keywords") or "").strip()[:500],
                    ability=str(row.get("ability") or "").strip()[:500],
                    status=status,
                    weight=weight,
                    group_name=str(row.get("group_name") or "").strip(),
                )
            )
        return tuple(candidates)

    def get_all_candidates(self) -> tuple[CharacterGroupCandidate, ...]:
        """Return every active, positively weighted role across all groups."""

        if not self.is_configured():
            raise CharacterGroupSelectionError(
                "Global character selection requires configured MySQL connection settings"
            )

        import pymysql

        connection = pymysql.connect(
            host=os.getenv("mysql_host"),
            port=int(os.getenv("mysql_port", "3306")),
            user=os.getenv("mysql_user"),
            password=os.getenv("mysql_password"),
            database=os.getenv("mysql_db_name"),
            charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
        )
        try:
            with connection.cursor() as cursor:
                cursor.execute(self._GLOBAL_QUERY, [])
                rows = list(cursor.fetchall() or [])
        finally:
            connection.close()
        return self._parse_candidates(rows)

    @staticmethod
    def _weighted_choice(
        candidates: tuple[CharacterGroupCandidate, ...],
        *,
        rng: random.Random | None = None,
    ) -> CharacterGroupCandidate:
        chooser = rng or random
        total_weight = sum(candidate.weight for candidate in candidates)
        threshold = chooser.uniform(0, total_weight)
        cumulative = 0.0
        selected = candidates[-1]
        for candidate in candidates:
            cumulative += candidate.weight
            if threshold <= cumulative:
                selected = candidate
                break
        return selected

    def select_random_character(
        self,
        group_name: str,
        *,
        rng: random.Random | None = None,
    ) -> CharacterGroupSelection:
        normalized_group = str(group_name or "").strip()
        candidates = self.get_candidates(normalized_group)
        if not candidates:
            raise CharacterGroupSelectionError(
                f"Character group '{normalized_group}' has no active role with weight > 0"
            )
        selected = self._weighted_choice(candidates, rng=rng)
        return CharacterGroupSelection(
            group_name=normalized_group,
            selected_character=selected.name,
            candidates=candidates,
        )

    def select_named_character(
        self,
        group_name: str,
        character_name: str,
    ) -> CharacterGroupSelection:
        """Resolve the configured role without applying the group's random weights."""

        normalized_group = str(group_name or "").strip()
        normalized_name = str(character_name or "").strip()
        candidates = self.get_candidates(normalized_group)
        if not normalized_name:
            raise CharacterGroupSelectionError(
                f"Character group '{normalized_group}' requires a configured character name"
            )
        selected = next(
            (candidate for candidate in candidates if candidate.name.casefold() == normalized_name.casefold()),
            None,
        )
        if selected is None:
            raise CharacterGroupSelectionError(
                f"Character '{normalized_name}' is not an active role in group '{normalized_group}'"
            )
        return CharacterGroupSelection(
            group_name=normalized_group,
            selected_character=selected.name,
            candidates=candidates,
            selection_source="fixed_config_role",
        )

    def select_pair(
        self,
        group_name: str | None,
        *,
        is_same_group: bool,
        rng: random.Random | None = None,
    ) -> CharacterPairSelection:
        """Select the primary from ``group_name`` and the secondary by scope."""

        normalized_group = str(group_name or "").strip()
        if not normalized_group:
            raise CharacterGroupSelectionError(
                "two_character_interaction requires group_name for the primary subject"
            )
        primary_candidates = self.get_candidates(normalized_group)
        if not primary_candidates:
            raise CharacterGroupSelectionError(
                f"two_character_interaction group '{normalized_group}' has no active role with weight > 0"
            )
        secondary_candidates = (
            primary_candidates if is_same_group else self.get_all_candidates()
        )
        if not secondary_candidates:
            raise CharacterGroupSelectionError(
                "two_character_interaction global active pool has no active role with weight > 0"
            )
        selected = (
            self._weighted_choice(primary_candidates, rng=rng),
            self._weighted_choice(secondary_candidates, rng=rng),
        )
        return CharacterPairSelection(
            group_name=normalized_group,
            is_same_group=is_same_group,
            selected_subjects=selected,
            candidates=primary_candidates,
            secondary_candidates=secondary_candidates,
            selection_source=(
                "pair_weighted_random_with_replacement"
                if is_same_group
                else "pair_primary_group_plus_global_random"
            ),
        )


@dataclass(slots=True)
class HumanReviewDecision:
    status: str
    selected_paths: list[str]
    edited_text: str
    reviewer: str = ""
    review_mode: str = "auto"
    session_id: str = ""
    session_path: str = ""
    fallback_reason: str = ""
    delivery: dict[str, Any] | None = None
    edit_requested: bool = False
    # The X version as the reviewer left it; empty when X is not being posted.
    x_post: str = ""

    @property
    def review_notes(self) -> str:
        """Why the reviewer turned it down, in their own words; empty when they gave no reason."""
        return str((self.delivery or {}).get("review_notes") or "").strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "selected_paths": self.selected_paths,
            "edited_text": self.edited_text,
            "reviewer": self.reviewer,
            "review_mode": self.review_mode,
            "session_id": self.session_id,
            "session_path": self.session_path,
            "fallback_reason": self.fallback_reason,
            "delivery": dict(self.delivery or {}),
            "edit_requested": self.edit_requested,
        }


class DiscordHumanReviewService:
    def __init__(
        self,
        output_root: Path,
        feedback_process: Callable[..., Awaitable[tuple[str | None, str | None, str | None, list[int] | None, dict[str, Any]]]]
        | None = None,
    ) -> None:
        _load_env_once()
        self.output_root = output_root
        self.review_root = output_root / "review_sessions"
        self.review_root.mkdir(parents=True, exist_ok=True)
        self.feedback_process = feedback_process or _run_discord_file_feedback_process

    def is_configured(self) -> bool:
        token = os.getenv("discord_review_bot_token")
        channel_id = os.getenv("discord_review_channel_id")
        return bool(token and channel_id)

    def _filter_media_paths(self, media_paths: list[str]) -> list[str]:
        """Keep the files that may be sent, named exactly as the caller named them so it can match its own list."""
        allowed_roots = [self.output_root.resolve()]
        for raw_root in str(os.getenv("discord_review_allowed_roots") or "").split(","):
            if raw_root.strip():
                allowed_roots.append(Path(raw_root.strip()).expanduser().resolve())
        filtered: dict[Path, str] = {}
        for raw_path in media_paths:
            try:
                resolved = Path(raw_path).resolve(strict=True)
                if not any(
                    resolved == root or root in resolved.parents
                    for root in allowed_roots
                ):
                    raise ValueError("outside allowed media root")
                if not resolved.is_file() or resolved.suffix.lower() not in REVIEW_MEDIA_EXTENSIONS:
                    raise ValueError("unsupported review media type")
                if resolved.stat().st_size > MAX_REVIEW_FILE_BYTES:
                    raise ValueError("review media file is too large")
            except (OSError, RuntimeError, ValueError) as exc:
                _logger().warning("discord.review.file_rejected | path=%s | reason=%s", raw_path, exc)
                continue
            filtered.setdefault(resolved, str(raw_path))
        return list(filtered.values())

    def _filter_document_paths(self, document_paths: list[str]) -> list[str]:
        allowed_roots = [self.output_root.resolve()]
        for raw_root in str(os.getenv("discord_review_allowed_roots") or "").split(","):
            if raw_root.strip():
                allowed_roots.append(Path(raw_root.strip()).expanduser().resolve())
        filtered: list[str] = []
        for raw_path in document_paths:
            try:
                resolved = Path(raw_path).resolve(strict=True)
                if not any(
                    resolved == root or root in resolved.parents
                    for root in allowed_roots
                ):
                    raise ValueError("outside allowed document root")
                if not resolved.is_file() or resolved.suffix.lower() not in REVIEW_DOCUMENT_EXTENSIONS:
                    raise ValueError("unsupported review document type")
                if resolved.stat().st_size > 10 * 1024 * 1024:
                    raise ValueError("review document is too large")
            except (OSError, RuntimeError, ValueError) as exc:
                _logger().warning("discord.review.document_rejected | path=%s | reason=%s", raw_path, exc)
                continue
            filtered.append(str(resolved))
        return list(dict.fromkeys(filtered))

    def review_candidates(
        self,
        *,
        text: str,
        context_text: str = "",
        media_paths: list[str],
        document_paths: list[str] | None = None,
        timeout_seconds: int = DEFAULT_DISCORD_REVIEW_TIMEOUT_SECONDS,
        allow_asset_selection: bool = True,
        allow_text_edit: bool = True,
        selection_mode: str = "multi",
        selection_required: bool = False,
        selection_limit: int | None = None,
        review_scope: str = "",
        allow_regenerate: bool = False,
        regenerate_current_segment: bool = False,
        allow_series_completion: bool = False,
        allow_series_discard: bool = False,
        x_post: str = "",
        ask_reason: bool = False,
    ) -> HumanReviewDecision:
        filtered_media_paths = self._filter_media_paths(media_paths)
        filtered_document_paths = self._filter_document_paths(document_paths or [])
        normalized_selection_limit = None
        if selection_limit is not None:
            normalized_selection_limit = max(1, int(selection_limit))
            if selection_mode == "single":
                normalized_selection_limit = 1
        if (not filtered_media_paths and not filtered_document_paths) or not self.is_configured():
            _logger().info(
                "discord.review.skipped | configured=%s | candidate_count=%s | document_count=%s",
                self.is_configured(),
                len(filtered_media_paths),
                len(filtered_document_paths),
            )
            return HumanReviewDecision(
                status="skipped",
                selected_paths=filtered_media_paths,
                edited_text=text,
                review_mode="auto",
                fallback_reason="discord review is not configured or no review files were found",
                x_post=x_post,
            )

        _logger().info(
            "discord.review.start | candidate_count=%s | document_count=%s | timeout_seconds=%s",
            len(filtered_media_paths),
            len(filtered_document_paths),
            timeout_seconds,
        )
        discord_text = _fit_discord_message(
            text,
            max_length=1900,
            allow_asset_selection=allow_asset_selection,
            review_scope=review_scope,
        )
        try:
            review_request = {
                "token": str(os.getenv("discord_review_bot_token")),
                "channel_id": int(str(os.getenv("discord_review_channel_id"))),
                "text": discord_text,
                "context_text": _fit_discord_message(context_text, max_length=500),
                "filepaths": filtered_media_paths,
                "timeout": float(timeout_seconds),
                "allow_asset_selection": allow_asset_selection,
                "allow_text_edit": allow_text_edit,
                "selection_mode": selection_mode,
                "selection_required": selection_required,
                "selection_limit": normalized_selection_limit,
                "allow_regenerate": allow_regenerate,
                "regenerate_current_segment": regenerate_current_segment,
                "allow_series_completion": allow_series_completion,
                "allow_series_discard": allow_series_discard,
            }
            if filtered_document_paths:
                review_request["document_paths"] = filtered_document_paths
            if x_post:
                review_request["x_post"] = x_post
            if ask_reason:
                review_request["ask_reason"] = True
            decision = asyncio.run(self.feedback_process(**review_request))
        except Exception as exc:
            _logger().exception("discord.review.error | error=%s", exc)
            decision = ("error", None, text, None, {"status": "error", "error": str(exc)})
        status, reviewer, edited_text, selected_indices, delivery = decision
        if not isinstance(delivery, dict):
            delivery = {}
        if edited_text is None:
            edited_text = text
        approved_x_post = str(delivery.get("x_post") or x_post)
        selected_paths = filtered_media_paths
        fallback_reason = ""
        review_mode = "discord"
        normalized_status = "approved"
        if status == "accept":
            if isinstance(selected_indices, list) and selected_indices:
                selected_paths = [
                    filtered_media_paths[index]
                    for index in selected_indices
                    if isinstance(index, int) and 0 <= index < len(filtered_media_paths)
                ]
        elif status == "reject":
            normalized_status = "rejected"
            selected_paths = []
        elif status == "regenerate":
            normalized_status = "regeneration_requested"
            selected_paths = []
        else:
            fallback_reason = {
                "timeout": "discord review timed out before any decision was received",
                "channel_unavailable": "discord review channel could not be resolved",
                "error": "discord review failed before a decision was received",
            }.get(str(status), "discord review did not return a valid human decision")
            normalized_status = "failed"
        session_id = uuid.uuid4().hex
        session_path = self.review_root / f"{session_id}.json"
        payload = {
            "created_at": datetime.now().isoformat(),
            "text": text,
            "discord_text": discord_text,
            "edited_text": edited_text,
            "x_post": approved_x_post,
            "media_paths": filtered_media_paths,
            "document_paths": filtered_document_paths,
            "selected_paths": selected_paths,
            "status": status,
            "reviewer": reviewer or "",
            "review_mode": review_mode,
            "review_scope": review_scope,
            "normalized_status": normalized_status,
            "fallback_reason": fallback_reason,
            "delivery": delivery,
        }
        session_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        _logger().info(
            "discord.review.end | status=%s | raw_status=%s | selected_count=%s | reviewer=%s | delivery=%s | message_id=%s | session=%s",
            normalized_status,
            str(status),
            len(selected_paths),
            str(reviewer or ""),
            str(delivery.get("status") or "unknown"),
            str(delivery.get("message_id") or ""),
            session_id,
        )
        return HumanReviewDecision(
            status=normalized_status,
            selected_paths=selected_paths,
            edited_text=str(edited_text),
            reviewer=str(reviewer or ""),
            review_mode=review_mode,
            session_id=session_id,
            session_path=str(session_path),
            fallback_reason=fallback_reason,
            delivery=delivery,
            edit_requested=str(status) == "edit" or bool(delivery.get("edit_requested")),
            x_post=approved_x_post,
        )


class DiscordRunNotificationService:
    """Send a concise operational result without opening a review interaction."""

    def __init__(self) -> None:
        _load_env_once()

    def is_configured(self, *, channel_env: str = "discord_review_channel_id") -> bool:
        return bool(os.getenv("discord_review_bot_token") and os.getenv(channel_env))

    def notify(
        self,
        text: str,
        media_paths: list[str] | None = None,
        *,
        channel_env: str = "discord_review_channel_id",
    ) -> dict[str, Any]:
        if not self.is_configured(channel_env=channel_env):
            return {
                "status": "skipped",
                "reason": f"discord notification channel is not configured: {channel_env}",
            }
        try:
            return asyncio.run(
                _run_discord_status_notification(
                    token=str(os.getenv("discord_review_bot_token")),
                    channel_id=int(str(os.getenv(channel_env))),
                    text=str(text or "").strip()[:1900],
                    media_paths=media_paths or [],
                )
            )
        except Exception as exc:
            _logger().exception("discord.notification.error | error=%s", exc)
            return {"status": "error", "error": str(exc)}


def _fit_discord_message(
    text: str,
    *,
    max_length: int = 1900,
    allow_asset_selection: bool = True,
    review_scope: str = "",
) -> str:
    normalized = str(text or "").strip()
    if len(normalized) <= max_length:
        return normalized

    lines = normalized.splitlines()
    compact_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        compact = " ".join(stripped.split())
        if compact.lower().startswith("goal:"):
            compact = "Goal: " + textwrap.shorten(compact[5:].strip(), width=280, placeholder="...")
        elif compact.lower().startswith("selection limit:"):
            compact = compact
        elif compact.lower().startswith("suggested ranking:"):
            compact = "Suggested picks:"
        elif compact[:2].isdigit() and ". " in compact:
            compact = textwrap.shorten(compact, width=220, placeholder="...")
        else:
            compact = textwrap.shorten(compact, width=180, placeholder="...")
        compact_lines.append(compact)

    compact_text = "\n".join(compact_lines)
    if len(compact_text) <= max_length:
        return compact_text
    return textwrap.shorten(compact_text, width=max_length, placeholder="...")


@dataclass(frozen=True)
class ReviewUploads:
    media_paths: list[str]
    document_paths: list[str]


def fit_review_uploads(
    media_paths: list[str],
    document_paths: list[str],
    *,
    limit_bytes: int,
    work_dir: Path,
) -> ReviewUploads:
    """Return files whose combined size fits one Discord message.

    Oversized pictures and videos are replaced by a smaller preview for display only;
    the caller keeps the original paths, so selection and publishing never see it.
    """
    document_bytes = sum(Path(path).stat().st_size for path in document_paths)
    if document_bytes + sum(Path(path).stat().st_size for path in media_paths) <= limit_bytes:
        return ReviewUploads(list(media_paths), list(document_paths))

    unfit = ValueError(f"review files cannot fit the {limit_bytes} byte upload limit")
    pictures = [path for path in media_paths if Path(path).suffix.lower() not in REVIEW_VIDEO_EXTENSIONS]
    # Pictures keep their size while they fit; past that each gets an equal share, and videos share what is left.
    if pictures and document_bytes + sum(Path(path).stat().st_size for path in pictures) > limit_bytes:
        share = (limit_bytes - document_bytes) // len(media_paths)
        previews: dict[str, str] = {}
        for index, raw_path in enumerate(pictures):
            if Path(raw_path).stat().st_size > share:
                preview = work_dir / f"{index}_{Path(raw_path).stem}_review_preview.jpg"
                if not _write_picture_preview(Path(raw_path), preview, max_bytes=share):
                    raise unfit
                previews[raw_path] = str(preview)
        media_paths = [previews.get(path, path) for path in media_paths]
        pictures = [previews.get(path, path) for path in pictures]
    video_count = len(media_paths) - len(pictures)
    fixed_bytes = document_bytes + sum(Path(path).stat().st_size for path in pictures)
    budget = (limit_bytes - fixed_bytes) // max(1, video_count)
    if video_count == 0:
        if fixed_bytes > limit_bytes:
            raise unfit
        return ReviewUploads(list(media_paths), list(document_paths))
    if budget <= 0:
        raise unfit
    from agentic.tools.ffmpeg_adapter import FFmpegAdapter

    uploads: list[str] = []
    for index, raw_path in enumerate(media_paths):
        path = Path(raw_path)
        if path.suffix.lower() not in REVIEW_VIDEO_EXTENSIONS or path.stat().st_size <= budget:
            uploads.append(raw_path)
            continue
        preview =work_dir / f"{index}_{path.stem}_review_preview.mp4"
        try:
            FFmpegAdapter().make_size_limited_preview(str(path), str(preview), max_bytes=budget)
        except ValueError as exc:
            raise ValueError(f"{unfit}: {exc}") from exc
        uploads.append(str(preview))
    total = document_bytes + sum(Path(path).stat().st_size for path in uploads)
    if total > limit_bytes:
        raise unfit
    return ReviewUploads(uploads, list(document_paths))


def _write_picture_preview(source: Path, preview: Path, *, max_bytes: int) -> bool:
    """Write a JPEG of the picture under max_bytes, shrinking it until it fits; False when it cannot."""
    from PIL import Image, UnidentifiedImageError

    preview.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(source) as image:
            picture = image.convert("RGB")
    except UnidentifiedImageError:
        return False
    while min(picture.size) >= 256:
        picture.save(preview, "JPEG", quality=90)
        if preview.stat().st_size <= max_bytes:
            return True
        picture = picture.resize((picture.width * 4 // 5, picture.height * 4 // 5), Image.Resampling.LANCZOS)
    return False


async def _notify_review_failure(channel: Any, exc: Exception) -> None:
    """Tell the reviewer the review could not be delivered, instead of leaving a dangling message."""
    if channel is None:
        return
    try:
        await channel.send(content=f"審核訊息送出失敗，請重新執行此集審核。原因：{type(exc).__name__}: {exc}"[:1900])
    except Exception:
        _logger().exception("discord.review.failure_notice.error")


async def _close_discord_client(client: Any, *, label: str) -> None:
    """Close discord.py and its HTTP session, including login-failure paths."""
    try:
        if not client.is_closed():
            await client.close()
    finally:
        # discord.py normally closes this session from Client.close(). Keep an
        # explicit idempotent close for failures during static_login/start and
        # for library versions that leave a connector alive after cancellation.
        http = getattr(client, "http", None)
        close = getattr(http, "close", None)
        if not callable(close):
            return
        try:
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception:
            _logger().exception("discord.%s.http_close.error", label)


async def _run_discord_file_feedback_process(
    *,
    token: str,
    channel_id: int,
    text: str,
    context_text: str = "",
    filepaths: list[str],
    document_paths: list[str] | None = None,
    timeout: float,
    allow_asset_selection: bool = True,
    allow_text_edit: bool = True,
    selection_mode: str = "multi",
    selection_required: bool = False,
    selection_limit: int | None = None,
    allow_regenerate: bool = False,
    regenerate_current_segment: bool = False,
    allow_series_completion: bool = False,
    allow_series_discard: bool = False,
    x_post: str = "",
    ask_reason: bool = False,
) -> tuple[str | None, str | None, str | None, list[int] | None, dict[str, Any]]:
    import discord
    from discord.ext import commands
    from agentic.tools.discord_review_view import create_discord_review_view


    intents = discord.Intents.default()
    intents.message_content = True
    bot = commands.Bot(command_prefix="!", intents=intents)
    completed = asyncio.Event()
    result: tuple[str | None, str | None, str | None, list[int] | None, dict[str, Any]] = (
        None,
        None,
        None,
        None,
        {},
    )

    @bot.event
    async def on_ready() -> None:
        nonlocal result
        channel = None
        message = None
        opened_files: list[Any] = []
        preview_dir = tempfile.TemporaryDirectory(prefix="discord_review_", ignore_cleanup_errors=True)
        try:
            channel = bot.get_channel(channel_id)
            if channel is None:
                try:
                    channel = await bot.fetch_channel(channel_id)
                except Exception:
                    _logger().exception("discord.review.fetch_channel.error | channel_id=%s", channel_id)
                    result = ("channel_unavailable", None, text, None, {"status": "channel_unavailable", "channel_id": channel_id})
                    completed.set()
                    return
            upload_limit = (
                getattr(getattr(channel, "guild", None), "filesize_limit", None)
                or DEFAULT_DISCORD_UPLOAD_LIMIT_BYTES
            )
            uploads = await asyncio.to_thread(
                fit_review_uploads,
                filepaths,
                list(document_paths or []),
                limit_bytes=int(upload_limit),
                work_dir=Path(preview_dir.name),
            )
            files = [discord.File(path) for path in uploads.media_paths]
            opened_files.extend(files)
            documents = [discord.File(path) for path in uploads.document_paths]
            opened_files.extend(documents)
            view = create_discord_review_view(
                files,
                text or "Review request",
                timeout=timeout,
                allow_asset_selection=allow_asset_selection,
                allow_text_edit=allow_text_edit,
                selection_mode=selection_mode,
                selection_required=selection_required,
                selection_limit=selection_limit,
                allow_regenerate=allow_regenerate,
                regenerate_current_segment=regenerate_current_segment,
                allow_series_completion=allow_series_completion,
                allow_series_discard=allow_series_discard,
                x_post=x_post,
                ask_reason=ask_reason,
            )
            if context_text.strip() or documents:
                await channel.send(
                    content=context_text or "審核文件附於此訊息。",
                    files=documents,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
            if x_post:
                view.x_message = await channel.send(
                    content=view.x_message_content(),
                    allowed_mentions=discord.AllowedMentions.none(),
                )
            message = await channel.send(
                content=text or "Review request",
                files=files,
                view=view,
                allowed_mentions=discord.AllowedMentions.none(),
            )
            view.message = message
            delivery = {
                "status": "sent",
                "message_id": str(getattr(message, "id", "") or ""),
                "channel_id": str(channel_id),
                "sent_at": datetime.now().isoformat(),
                "attachment_count": len(filepaths) + len(documents),
                "attachment_names": [Path(path).name for path in (document_paths or []) + filepaths],
                "edit_requested": False,
                "series_disposition": "",
            }
            _logger().info(
                "discord.review.delivered | channel_id=%s | message_id=%s | attachment_count=%s",
                channel_id,
                str(delivery.get("message_id") or ""),
                len(filepaths) + len(documents),
            )
            try:
                await asyncio.wait_for(view.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                await message.edit(
                    content=f"{text}\n\nTimed out.",
                    view=None,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                delivery["status"] = "sent_timeout"
                result = ("timeout", None, text, None, delivery)
            else:
                delivery["status"] = "decision_received" if view.result else "sent_no_decision"
                delivery["edit_requested"] = bool(view.edit_requested)
                delivery["series_disposition"] = str(view.series_disposition or "")
                delivery["x_post"] = view.x_post
                delivery["review_notes"] = view.review_notes
                result = (view.result, view.user_name, view.content, view.selected_files, delivery)
        except Exception as exc:
            _logger().exception("discord.review.on_ready.error")
            if message is None:
                await _notify_review_failure(channel, exc)
            result = ("error", None, text, None, {"status": "error", "channel_id": channel_id})
        finally:
            for opened in opened_files:
                opened.close()
            preview_dir.cleanup()
            completed.set()

    task = asyncio.create_task(bot.start(token))
    completed_wait = asyncio.create_task(completed.wait())
    try:
        done, _pending = await asyncio.wait(
            {task, completed_wait},
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if completed_wait in done:
            await completed_wait
        elif task in done:
            try:
                await task
            except Exception:
                _logger().exception("discord.review.bot.start.error")
            if not completed.is_set():
                result = ("error", None, text, None, {"status": "error", "reason": "bot_stopped_before_review"})
                completed.set()
        else:
            result = ("timeout", None, text, None, {"status": "timeout", "reason": "review_process_timeout"})
            completed.set()
    finally:
        if not completed_wait.done():
            completed_wait.cancel()
            try:
                await completed_wait
            except asyncio.CancelledError:
                pass
        await _close_discord_client(bot, label="review")
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        else:
            try:
                await task
            except Exception:
                _logger().exception("discord.review.bot.start.error")
    return result


async def _run_discord_status_notification(
    *,
    token: str,
    channel_id: int,
    text: str,
    media_paths: list[str] | None = None,
) -> dict[str, Any]:
    import discord

    intents = discord.Intents.none()
    client = discord.Client(intents=intents)
    result: dict[str, Any] = {"status": "error", "channel_id": str(channel_id)}

    @client.event
    async def on_ready() -> None:
        try:
            channel = client.get_channel(channel_id)
            if channel is None:
                channel = await client.fetch_channel(channel_id)
            files = [discord.File(path) for path in (media_paths or []) if Path(path).exists()]
            message = await channel.send(
                content=text or "MediaOverload run completed.",
                files=files,
                allowed_mentions=discord.AllowedMentions.none(),
            )
            result.update(
                {
                    "status": "sent",
                    "message_id": str(getattr(message, "id", "") or ""),
                    "channel_id": str(channel_id),
                    "attachment_count": len(files),
                    "sent_at": datetime.now().isoformat(),
                }
            )
            _logger().info(
                "discord.notification.delivered | channel_id=%s | message_id=%s",
                channel_id,
                str(result.get("message_id") or ""),
            )
        except Exception as exc:
            result.update({"status": "error", "error": str(exc)})
            _logger().exception("discord.notification.on_ready.error")
        finally:
            await _close_discord_client(client, label="notification")

    try:
        await asyncio.wait_for(client.start(token), timeout=30.0)
    except asyncio.TimeoutError:
        result.update({"status": "timeout", "reason": "notification_timeout"})
    finally:
        await _close_discord_client(client, label="notification")
    return result

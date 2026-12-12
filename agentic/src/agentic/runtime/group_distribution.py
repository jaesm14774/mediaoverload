"""Facebook distribution of one post: profile first, then each group hours apart, never the same words twice.

Meta ranks verbatim copies of one post as repetitive content, and a profile post that
trails its group copies collects almost no views. A plan therefore puts the profile
first, gives every group its own opening, spaces the groups out and keeps each group to
one post a day. Groups that bring no traffic stay in the file with ``enabled: false``
so the reason is kept next to the group.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping

from agentic.runtime.yaml_config import safe_yaml_load

PROFILE = "profile"
CONTENT_LINES = frozenset({"prompt", "counterintuitive", "news"})
_GROUP_ID = re.compile(r"[0-9]{5,20}")
_LATIN = re.compile(r"[A-Za-z]")
_CJK = re.compile(r"[㐀-鿿]")
GROUP_COOLDOWN = timedelta(days=1)
# Above this share of Latin letters the caption reads as an English prompt dump.
MAX_LATIN_SHARE = 0.5


class DistributionError(ValueError):
    """The post or the group file cannot be distributed as written."""


@dataclass(frozen=True)
class GroupTarget:
    group_id: str
    name: str
    lines: frozenset[str]
    enabled: bool = True
    disabled_reason: str = ""


@dataclass(frozen=True)
class GroupPost:
    """One post and the opening written for each group it goes to."""

    line: str
    hook: str
    body: str
    hashtags: str = ""
    openings: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ScheduledPost:
    target: str  # PROFILE or a group id
    name: str
    publish_at: datetime
    caption: str


@dataclass(frozen=True)
class DistributionPlan:
    posts: tuple[ScheduledPost, ...]
    skipped: tuple[tuple[str, str], ...]  # (group name, reason)


def load_group_targets(path: str | Path) -> list[GroupTarget]:
    data = safe_yaml_load(Path(path).read_text(encoding="utf-8")) or {}
    entries = data.get("facebook_groups")
    if not isinstance(entries, list):
        raise DistributionError(f"{path}: facebook_groups must be a list")
    targets: list[GroupTarget] = []
    for entry in entries:
        targets.append(_group_target(entry, path))
    ids = [target.group_id for target in targets]
    if len(ids) != len(set(ids)):
        raise DistributionError(f"{path}: a group id is listed twice")
    return targets


def _group_target(entry: Any, path: str | Path) -> GroupTarget:
    if not isinstance(entry, dict):
        raise DistributionError(f"{path}: every group must be a mapping")
    group_id = str(entry.get("id", "")).strip()
    name = str(entry.get("name", "")).strip()
    if not _GROUP_ID.fullmatch(group_id):
        raise DistributionError(f"{path}: group {name or '?'} needs a numeric id")
    if not name:
        raise DistributionError(f"{path}: group {group_id} needs a name")
    lines = frozenset(str(line).strip() for line in entry.get("lines") or ())
    unknown = lines - CONTENT_LINES
    if not lines or unknown:
        raise DistributionError(
            f"{path}: group {name} lines must be some of {sorted(CONTENT_LINES)}, got {sorted(lines)}"
        )
    enabled = bool(entry.get("enabled", True))
    reason = str(entry.get("disabled_reason", "")).strip()
    if not enabled and not reason:
        raise DistributionError(f"{path}: disabled group {name} needs a disabled_reason")
    return GroupTarget(group_id, name, lines, enabled, reason)


def compose_caption(opening: str, body: str, hashtags: str = "") -> str:
    """Chinese opening first; the English prompt belongs on the last image, not here."""
    opening = opening.strip()
    if not _CJK.search(opening.split("\n", 1)[0]):
        raise DistributionError("the first line must be a Chinese hook")
    if latin_share(f"{opening}\n{body}") > MAX_LATIN_SHARE:
        raise DistributionError("the caption is mostly English; put the English prompt on the last image")
    return "\n\n".join(part for part in (opening, body.strip(), hashtags.strip()) if part)


def _normalized(text: str) -> str:
    return re.sub(r"\s+", "", text)


def plan_distribution(
    post: GroupPost,
    groups: list[GroupTarget],
    *,
    start: datetime,
    spacing: timedelta = timedelta(hours=3),
    last_posted: Mapping[str, datetime] | None = None,
) -> DistributionPlan:
    if post.line not in CONTENT_LINES:
        raise DistributionError(f"unknown content line {post.line!r}")
    if spacing <= timedelta(0):
        raise DistributionError("groups must be spaced apart")
    last_posted = dict(last_posted or {})
    skipped: list[tuple[str, str]] = []
    chosen: list[GroupTarget] = []
    for group in groups:
        if not group.enabled:
            skipped.append((group.name, group.disabled_reason))
        elif post.line not in group.lines:
            skipped.append((group.name, f"does not take {post.line} posts"))
        else:
            chosen.append(group)

    seen = {_normalized(post.hook)}
    for group in chosen:
        opening = str(post.openings.get(group.group_id, "")).strip()
        if not opening:
            raise DistributionError(f"group {group.name} needs its own opening")
        if _normalized(opening) in seen:
            raise DistributionError(f"group {group.name} repeats an opening used elsewhere")
        seen.add(_normalized(opening))

    profile_at = start
    scheduled = [ScheduledPost(PROFILE, PROFILE, profile_at, compose_caption(post.hook, post.body, post.hashtags))]
    slot = profile_at
    for group in chosen:
        slot = slot + spacing
        earliest = last_posted.get(group.group_id)
        if earliest is not None:
            slot = max(slot, earliest + GROUP_COOLDOWN)
        caption = compose_caption(post.openings[group.group_id], post.body, post.hashtags)
        scheduled.append(ScheduledPost(group.group_id, group.name, slot, caption))
    return DistributionPlan(tuple(scheduled), tuple(skipped))


def latin_share(text: str) -> float:
    """Share of letters that are Latin, so a caption that is mostly an English prompt is caught."""
    latin = len(_LATIN.findall(text))
    cjk = len(_CJK.findall(text))
    return latin / (latin + cjk) if latin + cjk else 0.0

"""The daily Reel rule: 15 to 30 seconds, the conclusion on screen in the first second, one a day.

Facebook's dashboard shows viewers leaving at three seconds and Reels under ten seconds
cannot earn, so a Reel leads with its conclusion and lands in the length the dashboard
reports as the best performer.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable

MIN_SECONDS = 15.0
MAX_SECONDS = 30.0
CONCLUSION_BY = 1.0


@dataclass(frozen=True)
class ReelSegment:
    start: float
    end: float
    role: str  # "conclusion", "evidence", "cta", ...
    text: str = ""


def check_reel(duration: float, segments: Iterable[ReelSegment]) -> list[str]:
    problems: list[str] = []
    if not MIN_SECONDS <= duration <= MAX_SECONDS:
        problems.append(f"長度 {duration:.1f} 秒，要在 {MIN_SECONDS:.0f} 到 {MAX_SECONDS:.0f} 秒之間")
    opening = [s for s in segments if s.role == "conclusion" and s.start <= 0.0 + 1e-9]
    if not opening or not opening[0].text.strip():
        problems.append("開頭沒有結論字卡")
    elif opening[0].end < CONCLUSION_BY - 1e-9:
        problems.append("結論字卡停不到 1 秒")
    return problems


def reel_due(published_on: Iterable[date], today: date) -> bool:
    """True until a Reel has gone out today."""
    return today not in set(published_on)

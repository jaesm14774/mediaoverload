"""Hard gates a deal must pass before it is posted: official, deep, every link alive, not expired.

A deal that turns out to be unusable costs more trust than no deal at all. Each gate
below is checked against what was fetched, the post carries the time it was verified,
and a deal past its end is marked expired instead of quietly left up.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Mapping
from urllib.parse import urlsplit

import requests

DEFAULT_MIN_DISCOUNT = 0.5
EXPIRED_MARK = "【已過期】"


@dataclass(frozen=True)
class Deal:
    name: str
    official_domains: tuple[str, ...]
    source_url: str
    links: tuple[str, ...]
    list_price: float
    deal_price: float
    expires_at: datetime | None = None


@dataclass(frozen=True)
class LinkCheck:
    url: str
    status: int
    final_url: str


@dataclass(frozen=True)
class GateResult:
    failures: tuple[str, ...]
    verified_at: datetime

    @property
    def passed(self) -> bool:
        return not self.failures


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower().rstrip(".")


def _on_domain(url: str, domains: Iterable[str]) -> bool:
    host = _host(url)
    return any(host == domain or host.endswith(f".{domain}") for domain in (d.lower().strip(".") for d in domains))


def discount_ratio(deal: Deal) -> float:
    if deal.list_price <= 0:
        return 0.0
    return max(0.0, (deal.list_price - deal.deal_price) / deal.list_price)


def check_deal(
    deal: Deal,
    link_checks: Mapping[str, LinkCheck],
    *,
    now: datetime,
    min_discount: float = DEFAULT_MIN_DISCOUNT,
) -> GateResult:
    failures: list[str] = []
    if not deal.official_domains:
        failures.append("沒有列出官方網域")
    elif urlsplit(deal.source_url).scheme != "https" or not _on_domain(deal.source_url, deal.official_domains):
        failures.append("來源不是官方頁面")
    ratio = discount_ratio(deal)
    if ratio < min_discount:
        failures.append(f"折扣 {ratio:.0%}，不到 {min_discount:.0%}")
    links = (deal.source_url, *deal.links)
    for url in dict.fromkeys(links):
        check = link_checks.get(url)
        if check is None:
            failures.append(f"連結沒有打開驗證：{url}")
        elif not 200 <= check.status < 300:
            failures.append(f"連結打不開（{check.status}）：{url}")
        elif not (_on_domain(check.final_url, deal.official_domains) or _host(check.final_url) == _host(url)):
            failures.append(f"連結被導到別的網站：{url}")
    if deal.expires_at is not None and deal.expires_at <= now:
        failures.append("優惠已經過期")
    return GateResult(tuple(failures), now)


def open_links(urls: Iterable[str], *, timeout: float = 15.0, session: requests.Session | None = None) -> dict[str, LinkCheck]:
    """Open every link for real, following redirects, and record where it ended."""
    client = session or requests.Session()
    checks: dict[str, LinkCheck] = {}
    for url in dict.fromkeys(urls):
        try:
            response = client.get(url, timeout=timeout, allow_redirects=True, stream=True)
            checks[url] = LinkCheck(url, response.status_code, response.url)
            response.close()
        except requests.RequestException:
            checks[url] = LinkCheck(url, 0, url)
    return checks


def stamp_verified(text: str, result: GateResult) -> str:
    if not result.passed:
        raise ValueError("only a deal that passed every gate can be stamped")
    stamp = result.verified_at.strftime("%m/%d %H:%M")
    return f"{text.rstrip()}\n\n✅ {stamp} 已逐一打開連結驗證可用"


def mark_expired(text: str) -> str:
    return text if text.startswith(EXPIRED_MARK) else f"{EXPIRED_MARK}{text}"

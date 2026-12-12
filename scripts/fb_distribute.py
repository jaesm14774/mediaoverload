"""Plan and publish one post to the Facebook profile and groups, with the originality and deal gates.

    python scripts/fb_distribute.py plan --post posts/caught.yaml
    python scripts/fb_distribute.py publish-due --post posts/caught.yaml            # fills composers only
    python scripts/fb_distribute.py publish-due --post posts/caught.yaml --submit   # really posts

A post must pass the voice check (and, for a deal, every deal gate) before anything is
planned. The profile goes first; each group gets its own opening, hours later, at most
once a day. Disabled groups in the group file are skipped and listed with their reason.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "agentic" / "src"))

from agentic.runtime.deal_gates import Deal, check_deal, open_links, stamp_verified  # noqa: E402
from agentic.runtime.group_distribution import (  # noqa: E402
    PROFILE,
    DistributionError,
    GroupPost,
    load_group_targets,
    plan_distribution,
)
from agentic.runtime.voice_refine import load_voice_style, require_ready  # noqa: E402
from agentic.runtime.yaml_config import safe_yaml_load  # noqa: E402
from agentic.tools.prompt_card import render_prompt_card  # noqa: E402

TAIPEI = timezone(timedelta(hours=8))
DEFAULT_GROUPS = REPO_ROOT / "configs" / "social_media" / "facebook_groups.yaml"
DEFAULT_STYLE = REPO_ROOT / "configs" / "voice" / "style.yaml"
DEFAULT_STATE = REPO_ROOT / "output" / "fb_distribution"


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(str(value))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=TAIPEI)


def _load_ledger(state_dir: Path) -> dict:
    path = state_dir / "ledger.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"last_posted": {}, "published": []}


def _save_ledger(state_dir: Path, ledger: dict) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare(args: argparse.Namespace) -> tuple[dict, list, Path, list[str]]:
    """Read the post, run the voice and deal gates, render the prompt card and plan."""
    post_path = Path(args.post)
    spec = safe_yaml_load(post_path.read_text(encoding="utf-8")) or {}
    body = str(spec.get("body", "")).strip()
    hook = str(spec.get("hook", "")).strip()
    require_ready(f"{hook}\n{body}", str(spec.get("personal_note", "")), load_voice_style(args.style))

    now = _parse_time(args.now) or datetime.now(TAIPEI)
    deal_spec = spec.get("deal")
    if deal_spec:
        deal = Deal(
            name=str(deal_spec["name"]),
            official_domains=tuple(deal_spec.get("official_domains") or ()),
            source_url=str(deal_spec["source_url"]),
            links=tuple(deal_spec.get("links") or ()),
            list_price=float(deal_spec["list_price"]),
            deal_price=float(deal_spec["deal_price"]),
            expires_at=_parse_time(deal_spec.get("expires_at")),
        )
        result = check_deal(deal, open_links((deal.source_url, *deal.links)), now=now)
        if not result.passed:
            raise DistributionError("優惠沒有通過驗證：" + "；".join(result.failures))
        body = stamp_verified(body, result)

    key = f"{post_path.stem}-{hashlib.sha1(f'{hook}{body}'.encode()).hexdigest()[:8]}"
    state_dir = Path(args.state_dir)
    media = [str(Path(item)) for item in spec.get("media") or ()]
    if spec.get("prompt_en"):
        card = render_prompt_card(str(spec["prompt_en"]), state_dir / key / "prompt_card.png")
        media.append(str(card))

    ledger = _load_ledger(state_dir)
    last_posted = {target: _parse_time(at) for target, at in ledger["last_posted"].items()}
    post = GroupPost(
        line=str(spec.get("line", "")),
        hook=hook,
        body=body,
        hashtags=str(spec.get("hashtags", "")),
        openings={str(k): str(v) for k, v in (spec.get("openings") or {}).items()},
    )
    start = _parse_time(spec.get("start")) or now
    plan = plan_distribution(
        post,
        load_group_targets(args.groups),
        start=start,
        spacing=timedelta(hours=float(args.spacing_hours)),
        last_posted=last_posted,
    )
    return {"key": key, "plan": plan, "media": media, "now": now}, ledger["published"], state_dir, media


def cmd_plan(args: argparse.Namespace) -> int:
    prepared, _published, _state_dir, media = prepare(args)
    plan = prepared["plan"]
    for item in plan.posts:
        print(f"{item.publish_at:%m/%d %H:%M}  {item.name}")
        print("    " + item.caption.split("\n", 1)[0])
    for name, reason in plan.skipped:
        print(f"skip  {name}: {reason}")
    print(f"media: {len(media)} files" + (" (last one is the prompt card)" if media and "prompt_card" in media[-1] else ""))
    return 0


def cmd_publish_due(args: argparse.Namespace) -> int:
    from agentic.tools.browser_cdp import publish_via_browser

    prepared, published, state_dir, media = prepare(args)
    ledger = _load_ledger(state_dir)
    done = {(entry["post"], entry["target"]) for entry in published}
    for item in prepared["plan"].posts:
        if item.publish_at > prepared["now"] or (prepared["key"], item.target) in done:
            continue
        platform = "facebook_profile" if item.target == PROFILE else "facebook_group"
        result = publish_via_browser(
            platform,
            caption=item.caption,
            media_paths=media,
            submit=args.submit,
            group_id="" if item.target == PROFILE else item.target,
        )
        print(f"{item.name}: {result}")
        if args.submit:
            at = prepared["now"].isoformat()
            ledger["published"].append({"post": prepared["key"], "target": item.target, "at": at})
            ledger["last_posted"][item.target] = at
            _save_ledger(state_dir, ledger)
        # One post per run keeps the spacing even if the run was late.
        break
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("plan", cmd_plan), ("publish-due", cmd_publish_due)):
        command = sub.add_parser(name)
        command.add_argument("--post", required=True)
        command.add_argument("--groups", default=str(DEFAULT_GROUPS))
        command.add_argument("--style", default=str(DEFAULT_STYLE))
        command.add_argument("--state-dir", default=str(DEFAULT_STATE))
        command.add_argument("--spacing-hours", default="3")
        command.add_argument("--now", help="ISO time, Taipei if no offset; defaults to the clock")
        command.set_defaults(handler=handler)
    sub.choices["publish-due"].add_argument("--submit", action="store_true", help="really post; without it composers are only filled")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (DistributionError, ValueError) as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

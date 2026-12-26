"""Publish jobs: a post written ahead, approved in Discord, then sent to exactly the targets it names.

A job is a folder holding ``job.json`` and its media. Jobs reach this machine through a local inbox
folder, or a git branch that this machine fetches, so no credential ever leaves it. Nothing is
published until the reviewer presses accept in Discord, and a job id is never run twice.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from agentic.runtime.contracts import DEFAULT_DISCORD_REVIEW_TIMEOUT_SECONDS
from agentic.tools.context_services import (
    REVIEW_MEDIA_EXTENSIONS,
    DiscordHumanReviewService,
    DiscordRunNotificationService,
)
from agentic.tools.social_native import FACEBOOK_GROUP_PREFIX, is_facebook_group
from agentic.tools.social_services import SocialServiceTools

REPO_ROOT = Path(__file__).resolve().parents[4]
JOB_FILE = "job.json"
RESULT_FILE = "result.json"
GIT_JOBS_DIR = "jobs"
GROUP_TARGET_PREFIX = "fbgroup:"
API_PLATFORMS = ("facebook", "instagram_graph", "threads", "youtube")
BROWSER_PLATFORMS = ("twitter", "facebook_profile")
PLATFORM_LABELS = {
    "facebook_profile": "FB 個人",
    "facebook": "FB 粉專",
    "instagram_graph": "IG",
    "threads": "Threads",
    "twitter": "X",
    "youtube": "YouTube",
}
# Facebook treats back-to-back posts from one account as spam, so each group post waits this long
# after the previous Facebook post made through the browser.
DEFAULT_GROUP_GAP_SECONDS = 300
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
_GROUP_ID = re.compile(r"[0-9]{5,20}")


class JobError(ValueError):
    """The job cannot run as written; nothing was published."""


@dataclass(frozen=True)
class Group:
    group_id: str
    name: str
    short: str

    @property
    def platform_key(self) -> str:
        return f"{FACEBOOK_GROUP_PREFIX}{self.group_id}"


@dataclass(frozen=True)
class Target:
    """One place to post: the name the job used, the publisher key and its publisher config."""

    requested: str
    platform_key: str
    label: str
    config: dict[str, Any]


@dataclass
class PublishJob:
    job_id: str
    job_dir: Path
    account: str
    media: list[Path]
    caption: str
    hashtags: str
    targets: list[str]
    captions: dict[str, str] = field(default_factory=dict)
    params: dict[str, dict[str, Any]] = field(default_factory=dict)

    def caption_for(self, target: str) -> str:
        return self.captions.get(target) or self.caption


@dataclass
class JobSettings:
    repo_root: Path = REPO_ROOT
    output_root: Path = REPO_ROOT / "output"
    groups_file: Path | None = None
    review_timeout_seconds: int = DEFAULT_DISCORD_REVIEW_TIMEOUT_SECONDS
    group_gap_seconds: float = DEFAULT_GROUP_GAP_SECONDS
    inbox_dir: Path | None = None

    @property
    def jobs_root(self) -> Path:
        return self.output_root / "publish_jobs"

    @property
    def inbox(self) -> Path:
        return self.inbox_dir if self.inbox_dir is not None else self.jobs_root / "inbox"

    def run_dir(self, job_id: str) -> Path:
        return self.jobs_root / "runs" / job_id

    def resolved_groups_file(self) -> Path:
        if self.groups_file is not None:
            return self.groups_file
        configured = str(os.getenv("PUBLISH_GROUPS_FILE") or "").strip()
        if configured:
            return Path(configured).expanduser()
        return self.repo_root / "configs" / "social_media" / "facebook_groups.json"


def _logger() -> logging.Logger:
    return logging.getLogger(os.getenv("AGENTIC_RUN_LOGGER_NAME", "mediaoverload.agentic"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_groups(path: Path) -> list[Group]:
    """Read the local allowlist of groups the personal account is a member of; no file means no groups."""
    if not path.is_file():
        return []
    rows = json.loads(path.read_text(encoding="utf-8")).get("groups", [])
    groups: list[Group] = []
    for row in rows:
        group_id = str(row.get("id", "")).strip()
        if not _GROUP_ID.fullmatch(group_id):
            raise JobError(f"{path}: group id must be numeric: {group_id!r}")
        name = str(row.get("name") or row.get("short") or group_id).strip()
        groups.append(Group(group_id=group_id, name=name, short=str(row.get("short") or name).strip()))
    return groups


def _find_group(alias: str, groups: list[Group]) -> Group:
    matches = [group for group in groups if alias in {group.group_id, group.short, group.name}]
    if not matches:
        raise JobError(f"group {alias!r} is not in the local groups allowlist")
    if len({group.group_id for group in matches}) > 1:
        raise JobError(f"group {alias!r} matches more than one group in the allowlist")
    return matches[0]


def _allowed_media_roots(settings: JobSettings) -> list[Path]:
    roots = [settings.output_root.resolve()]
    for raw_root in str(os.getenv("discord_review_allowed_roots") or "").split(","):
        if raw_root.strip():
            roots.append(Path(raw_root.strip()).expanduser().resolve())
    return roots


def _resolve_media(job_dir: Path, raw: object, settings: JobSettings) -> Path:
    text = str(raw or "").strip()
    if not text:
        raise JobError("media entries must be non-empty paths")
    candidate = Path(text)
    if candidate.is_absolute():
        resolved = candidate.resolve()
        roots = _allowed_media_roots(settings)
    else:
        resolved = (job_dir / candidate).resolve()
        roots = [job_dir.resolve()]
    if not any(resolved == root or root in resolved.parents for root in roots):
        raise JobError(f"media path is outside the allowed folders: {text}")
    if not resolved.is_file():
        raise JobError(f"media file not found: {text}")
    if resolved.suffix.lower() not in REVIEW_MEDIA_EXTENSIONS:
        raise JobError(f"unsupported media type: {text}")
    return resolved


def _text_map(raw: object, field_name: str, targets: list[str]) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise JobError(f"{field_name} must be an object keyed by target")
    unknown = [key for key in raw if key not in targets]
    if unknown:
        raise JobError(f"{field_name} names targets the job does not post to: {', '.join(unknown)}")
    return {str(key): str(value) for key, value in raw.items() if str(value).strip()}


def load_job(job_dir: Path, settings: JobSettings) -> PublishJob:
    job_dir = Path(job_dir)
    job_id = job_dir.name
    if not _SAFE_NAME.fullmatch(job_id):
        raise JobError(f"job folder name must use letters, digits, '.', '_' or '-': {job_id!r}")
    job_path = job_dir / JOB_FILE
    if not job_path.is_file():
        raise JobError(f"{JOB_FILE} not found in {job_dir}")
    try:
        data = json.loads(job_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise JobError(f"{JOB_FILE} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise JobError(f"{JOB_FILE} must be a JSON object")

    account = str(data.get("account") or "").strip()
    if not _SAFE_NAME.fullmatch(account):
        raise JobError("account must name a character config, e.g. \"kirby\"")

    raw_targets = data.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise JobError("targets must be a non-empty list")
    targets = [str(target).strip() for target in raw_targets]
    if len(set(targets)) != len(targets):
        raise JobError("targets must not repeat")
    valid = set(API_PLATFORMS) | set(BROWSER_PLATFORMS)
    for target in targets:
        if target not in valid and not (
            target.startswith(GROUP_TARGET_PREFIX) and target.removeprefix(GROUP_TARGET_PREFIX).strip()
        ):
            raise JobError(
                f"unknown target {target!r}; use one of {', '.join(sorted(valid))} or fbgroup:<group>"
            )

    raw_media = data.get("media")
    if not isinstance(raw_media, list) or not raw_media:
        raise JobError("media must be a non-empty list; Discord approval needs something to show")
    media = list(dict.fromkeys(_resolve_media(job_dir, entry, settings) for entry in raw_media))

    caption = str(data.get("caption") or "")
    captions = _text_map(data.get("captions"), "captions", targets)
    missing = [target for target in targets if not (captions.get(target) or caption.strip())]
    if missing:
        raise JobError(f"no caption for: {', '.join(missing)}")

    raw_params = data.get("params") or {}
    if not isinstance(raw_params, dict) or not all(isinstance(value, dict) for value in raw_params.values()):
        raise JobError("params must map a target to an object of publisher options")
    unknown_params = [key for key in raw_params if key not in targets]
    if unknown_params:
        raise JobError(f"params names targets the job does not post to: {', '.join(unknown_params)}")

    return PublishJob(
        job_id=job_id,
        job_dir=job_dir,
        account=account,
        media=media,
        caption=caption,
        hashtags=str(data.get("hashtags") or ""),
        targets=targets,
        captions=captions,
        params={str(key): dict(value) for key, value in raw_params.items()},
    )


def _account_platforms(account: str, repo_root: Path) -> dict[str, dict[str, Any]]:
    config_path = repo_root / "configs" / "characters" / f"{account}.yaml"
    if not config_path.is_file():
        raise JobError(f"no character config for account {account!r}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    social = payload.get("social_media", {}) if isinstance(payload, dict) else {}
    raw_platforms = social.get("platforms", {}) if isinstance(social, dict) else {}
    return raw_platforms if isinstance(raw_platforms, dict) else {}


def _publisher_config(raw: object, repo_root: Path) -> dict[str, Any]:
    # A job names its targets explicitly, so the auto pipeline's "enabled" switch does not apply.
    config = {key: value for key, value in dict(raw or {}).items() if key != "enabled"}
    folder = str(config.get("config_folder_path") or "").strip()
    if folder.startswith("/app/"):
        config["config_folder_path"] = str(repo_root / folder.removeprefix("/app/"))
    return config


def resolve_targets(job: PublishJob, settings: JobSettings) -> list[Target]:
    """Turn the job's target names into publisher keys and configs; group posts always go last."""
    platforms = _account_platforms(job.account, settings.repo_root)
    groups: list[Group] | None = None
    resolved: list[Target] = []
    for requested in job.targets:
        if requested.startswith(GROUP_TARGET_PREFIX):
            if groups is None:
                groups = load_groups(settings.resolved_groups_file())
            group = _find_group(requested.removeprefix(GROUP_TARGET_PREFIX).strip(), groups)
            config = _publisher_config(platforms.get("facebook_profile"), settings.repo_root)
            resolved.append(Target(requested, group.platform_key, f"FB 社團：{group.short}", config))
            continue
        config = _publisher_config(platforms.get(requested), settings.repo_root)
        if requested in API_PLATFORMS and not config.get("config_folder_path"):
            raise JobError(f"account {job.account!r} has no {requested} credentials folder configured")
        resolved.append(Target(requested, requested, PLATFORM_LABELS[requested], config))
    keys = [target.platform_key for target in resolved]
    if len(set(keys)) != len(keys):
        raise JobError("two targets point at the same group")
    return sorted(resolved, key=lambda target: is_facebook_group(target.platform_key))


def stage_media(job: PublishJob, run_dir: Path) -> list[str]:
    """Copy the media under the output folder, in job order, so review and the Chrome bridge may read it."""
    media_dir = run_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    staged: list[str] = []
    for index, source in enumerate(job.media, start=1):
        destination = media_dir / f"{index:02d}_{source.name}"
        shutil.copyfile(source, destination)
        staged.append(str(destination))
    return staged


def review_document(job: PublishJob, targets: list[Target]) -> str:
    lines = [f"# 發文工作 {job.job_id}", "", f"帳號：{job.account}", ""]
    for target in targets:
        lines += [f"## {target.label}", "", job.caption_for(target.requested).strip()]
        if job.hashtags.strip():
            lines += ["", job.hashtags.strip()]
        if job.params.get(target.requested):
            lines += ["", "選項：" + json.dumps(job.params[target.requested], ensure_ascii=False)]
        lines.append("")
    return "\n".join(lines)


def review_text(job: PublishJob, targets: list[Target]) -> str:
    return "\n".join(
        [
            f"📤 發文工作 {job.job_id}（帳號 {job.account}）",
            "目標：" + "、".join(target.label for target in targets),
            "按接受就照下面的目標發出；每個平台的完整文案在附件。",
            "",
            job.caption.strip() or job.caption_for(targets[0].requested).strip(),
            job.hashtags.strip(),
        ]
    ).strip()


def _payload(job: PublishJob, target: Target, media_paths: list[str], *, dry_run: bool,
             delivery_variants: dict[str, Any]) -> dict[str, Any]:
    return {
        "media_paths": media_paths,
        "caption": job.caption_for(target.requested),
        "hashtags": job.hashtags,
        "platforms": [target.platform_key],
        "platform_configs": {target.platform_key: dict(target.config)},
        "platform_bundle": {
            target.platform_key: {
                "caption": job.caption_for(target.requested),
                "additional_params": dict(job.params.get(target.requested, {})),
            }
        },
        "delivery_variants": delivery_variants,
        "dry_run": dry_run,
    }


def _target_outcome(target: Target, outcome: dict[str, Any]) -> dict[str, Any]:
    key = target.platform_key
    receipt = dict((outcome.get("publish_receipts") or {}).get(key) or {})
    skipped = (outcome.get("skipped_platforms") or {}).get(key)
    if skipped:
        state = "skipped"
    elif (outcome.get("results") or {}).get(key):
        # A group post can wait in an admin queue: submitted, but not yet seen in the group.
        state = "published" if receipt.get("verified", True) else "submitted"
    elif receipt.get("status") == "unconfirmed":
        state = "unconfirmed"
    else:
        state = "failed"
    return {
        "target": target.requested,
        "label": target.label,
        "state": state,
        "error": (outcome.get("errors") or {}).get(key, ""),
        "skipped": skipped or "",
        "post_url": str((receipt.get("details") or {}).get("post_url") or ""),
        "receipt": receipt,
    }


def _write_result(run_dir: Path, result: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / RESULT_FILE).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


def is_done(job_id: str, settings: JobSettings) -> bool:
    return (settings.run_dir(job_id) / RESULT_FILE).is_file()


def notification_text(result: dict[str, Any]) -> str:
    icons = {"published": "✅", "submitted": "📨", "skipped": "⏭️", "unconfirmed": "❓", "failed": "❌"}
    lines = [f"發文工作 {result['job_id']}：{result['status']}"]
    if result.get("error"):
        lines.append(str(result["error"]))
    for entry in result.get("targets", []):
        detail = entry["post_url"] or entry["error"] or entry["skipped"]
        lines.append(f"{icons.get(entry['state'], '•')} {entry['label']} {detail}".rstrip())
    return "\n".join(lines)


def plan_job(job_dir: Path, settings: JobSettings) -> dict[str, Any]:
    """Check a job and show what each target would get, without Discord and without posting."""
    job = load_job(job_dir, settings)
    targets = resolve_targets(job, settings)
    tools = SocialServiceTools(settings.jobs_root / "dry_run")
    media_paths = [str(path) for path in job.media]
    return {
        "job_id": job.job_id,
        "status": "dry_run",
        "account": job.account,
        "already_done": is_done(job.job_id, settings),
        "targets": [
            {
                "target": target.requested,
                "label": target.label,
                "dispatch": tools.publish_social(
                    _payload(job, target, media_paths, dry_run=True, delivery_variants={})
                )["dispatch_plan"][target.platform_key],
            }
            for target in targets
        ],
    }


def run_job(
    job_dir: Path,
    settings: JobSettings,
    *,
    review: DiscordHumanReviewService,
    notify: Callable[[str], object],
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Review one job in Discord and, once accepted, post it to each target in turn. Never runs a job twice."""
    job_id = Path(job_dir).name
    if is_done(job_id, settings):
        raise JobError(f"job {job_id} already ran; give a new job a new folder name")
    run_dir = settings.run_dir(job_id)
    result: dict[str, Any] = {"job_id": job_id, "status": "in_progress", "started_at": _now(), "targets": []}
    # Claimed before anything else, so a crash mid-publish can never post the same job again.
    _write_result(run_dir, result)
    try:
        job = load_job(job_dir, settings)
        targets = resolve_targets(job, settings)
    except JobError as exc:
        result.update(status="invalid", error=str(exc), finished_at=_now())
        _write_result(run_dir, result)
        notify(notification_text(result))
        return result

    media_paths = stage_media(job, run_dir)
    document = run_dir / "review.md"
    document.write_text(review_document(job, targets), encoding="utf-8")
    decision = review.review_candidates(
        text=review_text(job, targets),
        media_paths=media_paths,
        document_paths=[str(document)],
        timeout_seconds=settings.review_timeout_seconds,
        allow_asset_selection=False,
        allow_text_edit=False,
    )
    result.update(review_status=decision.status, reviewer=decision.reviewer)
    if decision.status != "approved":
        # "skipped" means Discord was not configured: no approval, so nothing is posted.
        result.update(
            status="not_approved",
            error=decision.fallback_reason or f"review {decision.status}",
            finished_at=_now(),
        )
        _write_result(run_dir, result)
        if decision.status != "rejected":
            notify(notification_text(result))
        return result

    tools = SocialServiceTools(run_dir)
    processed = tools.process_media(
        {
            "media_paths": media_paths,
            "output_dir": str(run_dir / "publish_ready"),
            "platforms": [target.platform_key for target in targets],
        }
    )
    publish_media = [str(path) for path in processed["media_paths"]] or media_paths
    browser_facebook_posted = False
    for target in targets:
        if is_facebook_group(target.platform_key) and browser_facebook_posted:
            sleep(settings.group_gap_seconds)
        outcome = tools.publish_social(
            _payload(
                job, target, publish_media, dry_run=False,
                delivery_variants=processed.get("delivery_variants", {}),
            )
        )
        entry = _target_outcome(target, outcome)
        result["targets"].append(entry)
        _write_result(run_dir, result)
        if target.platform_key == "facebook_profile" or is_facebook_group(target.platform_key):
            browser_facebook_posted = browser_facebook_posted or entry["state"] != "skipped"
    states = {entry["state"] for entry in result["targets"]}
    result.update(
        status="published" if states <= {"published", "submitted", "skipped"} else "partial_failure",
        finished_at=_now(),
    )
    _write_result(run_dir, result)
    notify(notification_text(result))
    return result


def _git(repo_root: Path, *args: str) -> bytes:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), *args], capture_output=True, check=False, timeout=300
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.decode("utf-8", "replace").strip() or f"git {args[0]} failed")
    return completed.stdout


def import_git_jobs(branch: str, settings: JobSettings, *, remote: str = "origin") -> list[str]:
    """Fetch the jobs branch and copy every job folder that has not run yet into the inbox."""
    if not _SAFE_NAME.fullmatch(branch):
        raise JobError(f"unsafe branch name: {branch!r}")
    ref = f"refs/remotes/{remote}/{branch}"
    _git(settings.repo_root, "fetch", "--quiet", remote, f"+refs/heads/{branch}:{ref}")
    listing = _git(settings.repo_root, "ls-tree", "-r", "--name-only", ref, "--", f"{GIT_JOBS_DIR}/")
    files_by_job: dict[str, list[str]] = {}
    for path in listing.decode("utf-8").splitlines():
        parts = path.split("/")
        if len(parts) < 3 or parts[0] != GIT_JOBS_DIR or not _SAFE_NAME.fullmatch(parts[1]):
            continue
        if any(part in {"", ".", ".."} for part in parts[2:]):
            continue
        files_by_job.setdefault(parts[1], []).append(path)
    imported: list[str] = []
    for job_id, paths in sorted(files_by_job.items()):
        destination = settings.inbox / job_id
        if is_done(job_id, settings) or destination.exists() or f"{GIT_JOBS_DIR}/{job_id}/{JOB_FILE}" not in paths:
            continue
        staging = settings.inbox / f".{job_id}.partial"
        shutil.rmtree(staging, ignore_errors=True)
        for path in paths:
            target = staging / Path(*path.split("/")[2:])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_git(settings.repo_root, "show", f"{ref}:{path}"))
        staging.rename(destination)
        imported.append(job_id)
    return imported


def pending_jobs(settings: JobSettings) -> list[Path]:
    if not settings.inbox.is_dir():
        return []
    return [
        path
        for path in sorted(settings.inbox.iterdir())
        if path.is_dir() and _SAFE_NAME.fullmatch(path.name) and (path / JOB_FILE).is_file()
        and not is_done(path.name, settings)
    ]


def watch(
    settings: JobSettings,
    *,
    review: DiscordHumanReviewService,
    notify: Callable[[str], object],
    git_branch: str = "",
    interval_seconds: float = 120,
    once: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Poll for jobs and run each, oldest name first. With once=True it makes a single pass."""
    results: list[dict[str, Any]] = []
    while True:
        if git_branch:
            try:
                import_git_jobs(git_branch, settings)
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                _logger().warning("publish_jobs.git_import_failed | error=%s", exc)
        for job_dir in pending_jobs(settings):
            result = run_job(job_dir, settings, review=review, notify=notify, sleep=sleep)
            # A synced inbox folder gets the outcome next to the job it answers.
            (job_dir / RESULT_FILE).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            results.append(result)
        if once:
            return results
        sleep(interval_seconds)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m agentic.app.publish_jobs",
        description="Post prepared jobs to the targets they name, after Discord approval.",
    )
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "output")
    parser.add_argument("--groups-file", type=Path, help="Groups allowlist (default PUBLISH_GROUPS_FILE or "
                        "configs/social_media/facebook_groups.json)")
    parser.add_argument("--review-timeout", type=int, default=DEFAULT_DISCORD_REVIEW_TIMEOUT_SECONDS)
    parser.add_argument("--group-gap", type=float,
                        default=float(os.getenv("PUBLISH_GROUP_GAP_SECONDS") or DEFAULT_GROUP_GAP_SECONDS))
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Review and publish one job folder")
    run.add_argument("job_dir", type=Path)
    run.add_argument("--dry-run", action="store_true", help="Check the job and print each target's post")
    watch_cmd = commands.add_parser("watch", help="Keep picking up new jobs from the inbox")
    watch_cmd.add_argument("--inbox", type=Path, help="Job inbox folder (default OUTPUT/publish_jobs/inbox)")
    watch_cmd.add_argument("--git-branch", default="", help="Also import jobs from this branch of origin")
    watch_cmd.add_argument("--interval", type=float, default=120)
    watch_cmd.add_argument("--once", action="store_true")
    commands.add_parser("groups", help="List the groups a job may name")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv(REPO_ROOT / "media_overload.env", override=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    settings = JobSettings(
        output_root=args.output_root.resolve(),
        groups_file=args.groups_file,
        review_timeout_seconds=args.review_timeout,
        group_gap_seconds=args.group_gap,
    )
    if args.command == "groups":
        for group in load_groups(settings.resolved_groups_file()):
            print(f"fbgroup:{group.short}\t{group.group_id}\t{group.name}")
        return 0
    if args.command == "run" and args.dry_run:
        print(json.dumps(plan_job(args.job_dir, settings), indent=2, ensure_ascii=False))
        return 0
    review = DiscordHumanReviewService(settings.output_root)
    notify = DiscordRunNotificationService().notify
    if args.command == "run":
        result = run_job(args.job_dir, settings, review=review, notify=notify)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["status"] == "published" else 1
    if args.inbox is not None:
        settings.inbox_dir = args.inbox.resolve()
    watch(settings, review=review, notify=notify, git_branch=args.git_branch,
          interval_seconds=args.interval, once=args.once)
    return 0


if __name__ == "__main__":
    sys.exit(main())

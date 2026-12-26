from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from agentic.runtime.registry import ToolRegistry
from agentic.tools.social_native import is_facebook_group
from agentic.tools.publishing_adapter import (
    MediaPost,
    PublishingAdapter,
    build_dispatch_plan,
    merge_platform_delivery_variants,
)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm", ".mkv", ".m4v"}


class SocialServiceTools:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root
        self.output_root.mkdir(parents=True, exist_ok=True)
        self._publishing: PublishingAdapter | None = None

    def process_media(self, payload: dict[str, object]) -> dict[str, object]:
        service = self._publishing_service()
        media_paths = [str(path) for path in payload.get("media_paths", [])]
        output_dir = str(payload.get("output_dir") or (self.output_root / "publish_ready"))
        processed = service.process_media(media_paths=media_paths, output_dir=output_dir)
        delivery_variants = service.prepare_delivery_variants(
            media_paths=processed,
            output_dir=output_dir,
            platforms=[str(platform) for platform in payload.get("platforms", [])],
        )
        return {
            "media_paths": processed,
            "delivery_variants": delivery_variants,
            "output_dir": output_dir,
        }

    def publish_social(self, payload: dict[str, object]) -> dict[str, object]:
        media_paths = [str(path) for path in payload.get("media_paths", [])]
        caption = str(payload.get("caption", ""))
        hashtags = payload.get("hashtags")
        hashtags_str = str(hashtags) if isinstance(hashtags, str) else None
        platforms = [str(platform) for platform in payload.get("platforms", [])]
        raw_platform_bundle = payload.get("platform_bundle", {}) or {}
        platform_bundle = merge_platform_delivery_variants(
            raw_platform_bundle if isinstance(raw_platform_bundle, dict) else {},
            payload.get("delivery_variants", {}),
        )
        platform_configs = payload.get("platform_configs", {}) or {}
        dry_run = bool(payload.get("dry_run", False))
        publish_mode = str(payload.get("publish_mode") or "").strip().lower()
        dispatch_plan = build_dispatch_plan(
            media_paths=media_paths,
            caption=caption,
            hashtags=hashtags_str or "",
            platforms=platforms,
            platform_bundle=platform_bundle if isinstance(platform_bundle, dict) else {},
        )
        platform_content = self._platform_content_evidence(platform_bundle)
        if dry_run:
            return {
                "status": "dry_run",
                "publication_state": "not_attempted",
                "publicly_visible": False,
                "media_paths": media_paths,
                "caption": caption,
                "hashtags": hashtags_str,
                "platforms": platforms,
                "dispatch_plan": dispatch_plan,
                "platform_content": platform_content,
            }

        service = self._publishing_service()
        effective_platforms = platforms or list(dispatch_plan.keys())
        results: dict[str, bool] = {}
        errors: dict[str, str] = {}
        skipped_platforms: dict[str, str] = {}
        publish_receipts: dict[str, dict[str, object]] = {}
        global_additional_params = dict(payload.get("additional_params", {}) or {})
        global_additional_params.update(self._safe_poc_params(publish_mode))
        for platform in effective_platforms:
            platform_plan = dispatch_plan.get(platform, {})
            platform_media_paths = [str(path) for path in platform_plan.get("media_paths", media_paths)]
            if platform == "youtube" and not any(
                Path(path).suffix.lower() in VIDEO_EXTENSIONS for path in platform_media_paths
            ):
                skipped_platforms[platform] = "requires_video_media"
                continue
            platform_validation = platform_plan.get("validation", {})
            if (
                isinstance(platform_validation, dict)
                and platform_validation.get("is_platform_publish_ready") is False
            ):
                validation_issues = platform_validation.get("issues", [])
                issue_text = (
                    ",".join(str(issue) for issue in validation_issues if str(issue).strip())
                    if isinstance(validation_issues, list)
                    else ""
                )
                skipped_platforms[platform] = (
                    "platform_validation_failed"
                    + (f":{issue_text}" if issue_text else "")
                )
                continue
            platform_bundle_entry = platform_bundle.get(platform, {}) if isinstance(platform_bundle, dict) else {}
            bundle_additional_params = dict(
                platform_bundle_entry.get("additional_params", {}) or {}
            )
            if platform_bundle_entry.get("metadata_source") == "derived":
                # Explicit node parameters override generated defaults.
                platform_additional_params = {
                    **bundle_additional_params,
                    **global_additional_params,
                }
            else:
                # Explicit platform-bundle values override node parameters.
                platform_additional_params = {
                    **global_additional_params,
                    **bundle_additional_params,
                }
            content_strategy = platform_bundle_entry.get("content_strategy", {})
            if (
                platform == "youtube"
                and platform_bundle_entry.get("metadata_source") == "derived"
                and isinstance(content_strategy, dict)
                and content_strategy.get("synthetic_media_disclosed") is True
            ):
                # Generated-media disclosure is an intentional safety invariant.
                platform_additional_params["youtube_contains_synthetic_media"] = True
            platform_additional_params.update(self._safe_poc_params(publish_mode))
            try:
                platform_post = MediaPost(
                    media_paths=platform_media_paths,
                    caption=str(platform_plan.get("caption") or caption),
                    hashtags=str(platform_plan.get("hashtags", hashtags_str or "")),
                    additional_params=platform_additional_params,
                )
                platform_config = platform_configs.get(platform)
                if not isinstance(platform_config, dict):
                    raise RuntimeError(f"No configured publisher for platform: {platform}")
                service.register_platform(platform, dict(platform_config))
                platform_additional_params.update(self._safe_poc_platform_params(platform, publish_mode))
                platform_post.additional_params = platform_additional_params
                platform_result = service.publish(post=platform_post, platforms=[platform])
                results[platform] = bool(platform_result.get(platform))
                receipts = getattr(service, "get_publish_receipts", lambda: {})()
                receipt = receipts.get(platform) if isinstance(receipts, dict) else None
                if isinstance(receipt, dict):
                    publish_receipts[platform] = dict(receipt)
                if not results[platform]:
                    errors[platform] = f"RuntimeError: Publishing returned false for {platform}"
            except Exception as exc:
                results[platform] = False
                errors[platform] = f"{type(exc).__name__}: {exc}"
                receipts = getattr(service, "get_publish_receipts", lambda: {})()
                receipt = receipts.get(platform) if isinstance(receipts, dict) else None
                if isinstance(receipt, dict):
                    publish_receipts[platform] = dict(receipt)
        effective_platforms = [platform for platform in effective_platforms if platform not in skipped_platforms]
        publication_state, publicly_visible = self._publication_state(
            publish_mode=publish_mode,
            platforms=effective_platforms,
            results=results,
            errors=errors,
            receipts=publish_receipts,
        )
        status = "success" if not errors else "partial_failure"
        dispatch_status = "skipped" if skipped_platforms and not effective_platforms and not errors else status
        published_at = datetime.now(timezone.utc).isoformat()
        manifest_path = self._write_publish_manifest(
            published_at=published_at,
            payload=payload,
            media_paths=media_paths,
            platforms=effective_platforms,
            publish_mode=publish_mode,
            results=results,
            errors=errors,
            receipts=publish_receipts,
            publication_state=publication_state,
            publicly_visible=publicly_visible,
            skipped_platforms=skipped_platforms,
            status=status,
            platform_content=platform_content,
        )
        return {
            "status": status,
            "dispatch_status": dispatch_status,
            "publication_state": publication_state,
            "publicly_visible": publicly_visible,
            "results": results,
            "errors": errors,
            "skipped_platforms": skipped_platforms,
            "publish_receipts": publish_receipts,
            "manifest_path": manifest_path,
            "published_at": published_at,
            "media_paths": media_paths,
            "caption": caption,
            "hashtags": hashtags_str,
            "platforms": effective_platforms,
            "dispatch_plan": dispatch_plan,
            "platform_content": platform_content,
            "publish_mode": publish_mode,
        }

    @staticmethod
    def _platform_content_evidence(platform_bundle: object) -> dict[str, dict[str, object]]:
        if not isinstance(platform_bundle, dict):
            return {}
        evidence: dict[str, dict[str, object]] = {}
        for platform, raw_entry in platform_bundle.items():
            if not isinstance(raw_entry, dict):
                continue
            strategy = raw_entry.get("content_strategy", {})
            validation = raw_entry.get("validation", {})
            additional_params = raw_entry.get("additional_params", {})
            if not isinstance(strategy, dict):
                strategy = {}
            if not isinstance(validation, dict):
                validation = {}
            if not isinstance(additional_params, dict):
                additional_params = {}
            safe_metadata: dict[str, object] = {}
            for key in (
                "youtube_title",
                "youtube_description",
                "youtube_tags",
                "youtube_contains_synthetic_media",
                "facebook_use_reels",
                "facebook_title",
            ):
                if key in additional_params:
                    safe_metadata[key] = additional_params[key]
            evidence[str(platform)] = {
                "format": str(raw_entry.get("format") or ""),
                "caption": str(raw_entry.get("caption") or ""),
                "hashtags": str(raw_entry.get("hashtags") or ""),
                "media_paths": [str(path) for path in raw_entry.get("media_paths", [])]
                if isinstance(raw_entry.get("media_paths", []), list)
                else [],
                "delivery": [item for item in raw_entry.get("delivery", []) if isinstance(item, dict)]
                if isinstance(raw_entry.get("delivery", []), list)
                else [],
                "content_strategy": dict(strategy),
                "validation": dict(validation),
                "derived_metadata": safe_metadata,
            }
        return evidence

    @staticmethod
    def _write_publish_manifest(
        *,
        published_at: str,
        payload: dict[str, object],
        media_paths: list[str],
        platforms: list[str],
        publish_mode: str,
        results: dict[str, bool],
        errors: dict[str, str],
        receipts: dict[str, dict[str, object]],
        publication_state: str,
        publicly_visible: bool,
        skipped_platforms: dict[str, str],
        status: str,
        platform_content: dict[str, dict[str, object]],
    ) -> str | None:
        manifest_dir = str(payload.get("manifest_dir") or "").strip()
        if not manifest_dir:
            return None
        output_dir = Path(manifest_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = output_dir / "publish_manifest.json"
        manifest = {
            "created_at": published_at,
            "publish_mode": publish_mode,
            "platforms": platforms,
            "media_paths": media_paths,
            "results": results,
            "errors": errors,
            "publish_receipts": receipts,
            "status": status,
            "skipped_platforms": skipped_platforms,
            "publication_state": publication_state,
            "publicly_visible": publicly_visible,
            "platform_content": platform_content,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return str(manifest_path)

    @classmethod
    def _publication_state(
        cls,
        *,
        publish_mode: str,
        platforms: list[str],
        results: dict[str, bool],
        errors: dict[str, str],
        receipts: dict[str, dict[str, object]],
    ) -> tuple[str, bool]:
        """Separate transport success from actual public visibility.

        A platform API can accept an upload while leaving it private, as a
        draft, or as an unpublished Instagram container.  Those states must
        never be reported as a public publication.
        """
        public_count = sum(
            1 for platform in platforms if cls._receipt_is_public(receipts.get(platform))
        )
        if errors:
            if public_count:
                return "partially_published", False
            if any(receipt.get("status") == "unconfirmed" for receipt in receipts.values()):
                return "unconfirmed", False
            return "failed", False
        if not platforms:
            return "not_applicable", False
        if not all(results.get(platform, False) for platform in platforms):
            return "failed", False
        if publish_mode == "safe_poc":
            return "staged", False
        if len(receipts) < len(platforms):
            return "unknown", False
        if public_count == len(platforms):
            return "published", True
        if any(cls._receipt_is_non_public(receipts.get(platform)) for platform in platforms):
            return "staged", False
        return "uploaded_unverified", False

    @staticmethod
    def _receipt_is_public(receipt: dict[str, object] | None) -> bool:
        if not isinstance(receipt, dict) or not bool(receipt.get("verified")):
            return False
        visibility = str(receipt.get("visibility") or "").strip().lower()
        status = str(receipt.get("status") or "").strip().lower()
        return visibility in {"public", "published"} and status not in {
            "container_ready",
            "draft_ready",
            "uploaded_unverified",
        }

    @classmethod
    def _receipt_is_non_public(cls, receipt: dict[str, object] | None) -> bool:
        if not isinstance(receipt, dict):
            return False
        if cls._receipt_is_public(receipt):
            return False
        visibility = str(receipt.get("visibility") or "").strip().lower()
        status = str(receipt.get("status") or "").strip().lower()
        return visibility in {"private", "draft", "container_only", "container_ready"} or status in {
            "draft_ready",
            "container_ready",
        }

    @staticmethod
    def _safe_poc_params(publish_mode: str) -> dict[str, object]:
        if publish_mode != "safe_poc":
            return {}
        return {
            "youtube_privacy_status": "private",
            "facebook_video_state": "DRAFT",
            "facebook_use_reels": True,
            "instagram_publish_mode": "container_only",
            "threads_publish_mode": "container_only",
        }

    @staticmethod
    def _safe_poc_platform_params(platform: str, publish_mode: str) -> dict[str, object]:
        if publish_mode != "safe_poc":
            return {}
        normalized = str(platform).lower().strip()
        if normalized in {"twitter", "x", "facebook_profile"} or is_facebook_group(normalized):
            raise RuntimeError(
                f"{normalized} publishing is disabled in safe_poc because it has no private/draft publish state"
            )
        return {}

    def _publishing_service(self) -> PublishingAdapter:
        if self._publishing is None:
            self._publishing = PublishingAdapter()
        return self._publishing


def register_social_service_tools(tool_registry: ToolRegistry, output_root: Path) -> None:
    tools = SocialServiceTools(output_root=output_root)
    tool_registry.register("publish.process_media", tools.process_media, "Prepare media files for social publishing")
    tool_registry.register("publish.social", tools.publish_social, "Publish prepared media to configured social platforms")

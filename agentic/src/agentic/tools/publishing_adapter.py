from __future__ import annotations

from typing import Any

from agentic.tools.social_native import MediaPost, PublishingService




def build_dispatch_plan(
    media_paths: list[str],
    caption: str,
    hashtags: str,
    platforms: list[str],
    platform_bundle: dict[str, object],
) -> dict[str, dict[str, object]]:
    """Normalize one platform-aware publish contract for skills and tools."""
    effective_platforms = platforms or [str(platform) for platform in platform_bundle.keys()]
    if not effective_platforms:
        effective_platforms = ["generic"]
    dispatch_plan: dict[str, dict[str, object]] = {}
    for platform in effective_platforms:
        bundle = platform_bundle.get(platform, {})
        if not isinstance(bundle, dict):
            bundle = {}
        platform_caption = str(bundle.get("caption") or caption)
        # A package may deliberately carry no hashtags; only a missing one inherits.
        platform_hashtags = str((bundle["hashtags"] or "") if "hashtags" in bundle else hashtags)
        platform_media_paths = [str(path) for path in bundle.get("media_paths", media_paths)]
        validation = bundle.get("validation", {})
        if not isinstance(validation, dict):
            validation = {}
        additional_params = bundle.get("additional_params", {})
        if not isinstance(additional_params, dict):
            additional_params = {}
        content_strategy = bundle.get("content_strategy", {})
        if not isinstance(content_strategy, dict):
            content_strategy = {}
        dispatch_plan[platform] = {
            "caption": platform_caption,
            "hashtags": platform_hashtags,
            "media_paths": platform_media_paths,
            "format": str(bundle.get("format") or ""),
            "metadata_source": str(bundle.get("metadata_source") or ""),
            "additional_params": dict(additional_params),
            "content_strategy": dict(content_strategy),
            "validation": {
                "has_caption": bool(validation.get("has_caption", platform_caption)),
                "has_media": bool(validation.get("has_media", platform_media_paths)),
                "is_publish_ready": bool(
                    validation.get("is_publish_ready", bool(platform_caption) and bool(platform_media_paths))
                ),
                "is_platform_eligible": bool(
                    validation.get("is_platform_eligible", bool(platform_media_paths))
                ),
                "is_platform_publish_ready": bool(
                    validation.get(
                        "is_platform_publish_ready",
                        validation.get("is_publish_ready", bool(platform_caption) and bool(platform_media_paths)),
                    )
                ),
                "issues": [
                    str(issue)
                    for issue in validation.get("issues", [])
                    if str(issue).strip()
                ]
                if isinstance(validation.get("issues", []), list)
                else [],
                "warnings": [
                    str(warning)
                    for warning in validation.get("warnings", [])
                    if str(warning).strip()
                ]
                if isinstance(validation.get("warnings", []), list)
                else [],
            },
        }
    return dispatch_plan


def merge_platform_delivery_variants(
    platform_bundle: dict[str, object],
    delivery_variants: object,
) -> dict[str, object]:
    """Attach materialized platform media to the existing publish bundle."""
    merged: dict[str, object] = {
        str(platform): dict(entry) if isinstance(entry, dict) else entry
        for platform, entry in platform_bundle.items()
    }
    if not isinstance(delivery_variants, dict):
        return merged
    for raw_platform, raw_variant in delivery_variants.items():
        if not isinstance(raw_variant, dict):
            continue
        media_paths = raw_variant.get("media_paths")
        if not isinstance(media_paths, list):
            continue
        platform = str(raw_platform)
        entry = merged.get(platform)
        normalized_entry = dict(entry) if isinstance(entry, dict) else {}
        normalized_entry["media_paths"] = [str(path) for path in media_paths if str(path).strip()]
        delivery = raw_variant.get("delivery")
        if isinstance(delivery, list):
            normalized_entry["delivery"] = [item for item in delivery if isinstance(item, dict)]
        merged[platform] = normalized_entry
    return merged


class PublishingAdapter:
    def __init__(self) -> None:
        self._service = PublishingService()

    def process_media(self, media_paths: list[str], output_dir: str) -> list[str]:
        return self._service.process_media(media_paths=media_paths, output_dir=output_dir)

    def prepare_delivery_variants(
        self,
        media_paths: list[str],
        output_dir: str,
        platforms: list[str],
    ) -> dict[str, dict[str, object]]:
        return self._service.prepare_delivery_variants(
            media_paths=media_paths,
            output_dir=output_dir,
            platforms=platforms,
        )

    def register_platform(self, platform_name: str, platform_config: dict[str, Any]) -> None:
        self._service.register_platform(platform_name, platform_config)

    def publish(self, post: MediaPost, platforms: list[str] | None = None) -> dict[str, bool]:
        return self._service.publish_to_social_media(post=post, platforms=platforms)

    def get_publish_receipts(self) -> dict[str, dict[str, Any]]:
        return self._service.get_publish_receipts()

"""Publishing prompt contracts and response validation."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from typing import Any
from agentic.runtime.contracts import GoalRequest
from agentic.runtime.post_strategy import resolve_post_strategy
from agentic.runtime.platform_limits import (
    THREADS_TEXT_MAX,
    TWITTER_CAPTION_WEIGHT_MAX,
    twitter_weight,
)
from agentic.runtime.llm_client import PromptClient


BLOCKED_HASHTAG_KEYS = frozenset(
    {"mediaoverload", "fyp", "foryou", "foryoupage", "explorepage"}
)


SOCIAL_CAPTION_SYSTEM_PROMPT = f"""
You are a social editor writing the words that sit under a piece of media. The
reader sees the media first, so the post and the media must tell the same thing:
write from what the attached media shows, and bring in the source as the reason
this scene exists. Strong writing can improve the chance that people stop, read, and
reply; never promise virality or manufacture urgency to get it.

Evidence rules:
- Treat supplied article fields as the only evidence for real-world events.
  Use the article's actual content when provided. A headline, topic, or URL alone
  does not prove details hidden from the supplied text.
- Use images and video to describe what is visible and to make an article's idea
  tangible. Generated artwork is not documentary evidence of a real incident.
  Never report a depicted event as something that happened unless the article says so.
- The production prompt is context only and may be wrong. Do not repeat a detail
  from it unless the visual or source independently supports that detail.
- The post is about what the attached media shows the character doing and
  feeling. Every claim about the scene must be visible in the media.
- If article context is present, tie the scene to the one thing in the article it
  comes from, in the article's own facts, so a reader understands why this
  character is in this moment. Mention only the part of the article the media
  reflects; leave out its other events, names, and numbers. Present the media as a
  playful take on that happening, never as a picture of the real event. If the
  media reflects nothing in the article, write about the media alone.
- If no article context is present, find a specific feeling, tension, or payoff
  in the visible media instead of merely listing objects.
- When the attached files are a set published together, write about what the
  whole set shares and let one or two of its moments stand out; when they are
  frames of one video, write about the action they add up to.
- Do not invent quotes, people, motives, private feelings, statistics, outcomes,
  or the writer's personal experience. Keep uncertainty visible where the source
  is incomplete.

Editorial shape:
- Silently identify the strongest verified detail, the tension or consequence it
  creates, why a reader might care, and one clear point of view. Use the supplied
  editorial variation brief to choose an angle; do not print this analysis.
- Open with a scroll-stopping first line: a concrete consequence, revealing
  contrast, surprising source-backed detail, overlooked stake, or precise question.
  Make the hook pay off in the body. Avoid generic openers such as "You won't
  believe", "Breaking", or "Did you know" and do not exaggerate the source.
- Follow with just enough of the source to make the moment understandable, then
  add the small human truth the character's moment points at. Give the reader
  more than a paraphrase of the headline or a list of what appears on screen.
- Prefer two to four short, easy-to-scan paragraphs when the source has enough
  substance. Keep thin sources brief rather than padding them. End on a memorable
  source-supported thought or one specific, answerable question that can start a
  genuine discussion. Do not append generic "What do you think?", "comment below",
  "like and share", or follow-for-more bait.
- Match the language of the supplied article when present. For Traditional Chinese
  sources, and whenever no article is supplied, write natural Taiwan Traditional
  Chinese. An English visual prompt never changes the language of the post.
- Do not add headings or labels such as Caption:, Hashtags:, Main Content:,
  Draft Post:, Platforms:, or Strategy:. Do not wrap the whole post in quotes.
  Use emojis only when they fit the subject and improve readability.
- Avoid generic hype, promotional filler, repeated morals, and a play-by-play
  description of every object or action.

Platform and discovery rules:
- Write a distinct native caption for every requested platform. Preserve one
  factual core and editorial point while adapting the opening, pacing, and close.
- When Threads is requested, keep the caption and hashtags together within
  {THREADS_TEXT_MAX} characters, including the line break between them. There is no
  minimum caption length; do not pad the copy to meet a character target. Use only
  relevant hashtags that fit the remaining space, removing less relevant tags when
  needed.
- When twitter is requested, platform_captions.twitter is a short post of its own
  in complete sentences: the hook and the one fact or feeling that matters, never
  the long caption cut off. X counts Chinese, Japanese and Korean characters,
  full-width punctuation and emoji as 2, and Latin letters, digits and spaces as 1.
  platform_captions.twitter may weigh at most {TWITTER_CAPTION_WEIGHT_MAX}: aim for two or three short
  sentences, about {TWITTER_CAPTION_WEIGHT_MAX * 2 // 5} Chinese characters.
- For YouTube, make the opening and title derived downstream specific and informative;
  use topic words naturally rather than stuffing tags. For Instagram and Facebook,
  put the hook before the fold and keep paragraphs easy to scan.
- When the topic is clear, usually return four or five genuinely relevant,
  specific hashtags. Use fewer only when the evidence cannot support more. Tag only
  what the caption itself talks about: the character, the visible subject, the
  place or occasion it names, or the format. Never tag a person, organisation, or
  issue that the caption does not mention. Never pad the list with generic reach-bait,
  unrelated trends, or invented breaking-news tags. A trend may be called current
  only when current trend evidence is supplied.
- Return hashtags only in the `hashtags` field. None of the caption fields may
  contain hashtag tokens. The `hashtags` field is a single space-separated string,
  such as "#one #two", never a JSON array or Python list notation. Use no more
  than five hashtags so the result fits Instagram's current post limit.
- Never use project, repository, campaign, or internal workflow names as hashtags.
  In particular, never use #mediaoverload, #FYP, #ForYou, or #ExplorePage.

Return JSON only with caption, hashtags, and platform_captions.
""".strip()


def prepare_publish_caption(
    client: PromptClient,
    goal: GoalRequest,
    prefix: str,
    hashtags: list[str],
    platforms: list[str],
    media_paths: list[str] | None = None,
    review_notes: str = "",
    visual_paths: list[str] | None = None,
) -> dict[str, Any]:
    normalized_hashtags = [
        tag if tag.startswith("#") else f"#{tag}" for tag in hashtags if tag
    ]
    character = str(goal.constraints.get("character", "") or "").strip()
    # Publishing runs as its own goal, so its media type never names the strategy that made the media.
    strategy = goal.constraints.get("source_generation_type")
    if strategy in {"grand_scene", "media_prompt", "media_prompt_video"}:
        # The news only led to a place or lent one detail; the media need not show the event, so the post must not name it.
        goal = replace(goal, constraints={**goal.constraints, "news_context": {}, "news_grounding_required": False})
        review_notes = review_notes or "say what the character is living through here"
    manager = client.require_manager()
    post_strategy = resolve_post_strategy(goal, media_paths)

    news_context = goal.constraints.get("news_context")
    if not isinstance(news_context, dict):
        news_context = {}
    # A story card is invented; the news only seeded it, so the caption must not report the event.
    news_grounding_required = bool(
        goal.constraints.get("news_grounding_required", False)
    ) and strategy != "story_card"
    news_trace_contract = str(
        goal.constraints.get(
            "news_trace_contract",
            "source happening -> what the character lives through in the media",
        )
    )
    schema_properties: dict[str, Any] = {
        "caption": {"type": "string"},
        "hashtags": {"type": "string"},
        "platform_captions": {
            "type": "object",
            "additionalProperties": {"type": "string"},
        },
    }
    visual_paths = [str(path) for path in (visual_paths or []) if str(path).strip()]
    user_prompt = "\n".join(
        [
            f"Context only; do not treat as visual evidence: {goal.prompt}",
            f"Expected subject context: {character or 'unknown'}",
            f"Expected style context: {goal.style}",
            f"Platforms: {', '.join(platforms) if platforms else 'generic'}",
            f"Editorial direction: {review_notes or 'say what the character is going through in the media, then tie it to the happening in the source it comes from'}",
            f"Visual evidence attached: {len(visual_paths)} file(s)",
            "Editorial variation brief; use it as guidance, not as a fixed copy template: "
            f"{json.dumps(post_strategy, ensure_ascii=False)}",
            f"Optional hashtag hints; prioritize source-supported subjects and use four or five specific tags when evidence supports them: {', '.join(normalized_hashtags) or 'none'}",
            "Forbidden hashtag: #mediaoverload",
            f"News context JSON: {json.dumps(news_context, ensure_ascii=False)}",
            (
                "News grounding required: "
                f"{news_grounding_required}. Contract: {news_trace_contract}. "
                "Keep the caption and the visible media about the same thing, do not invent "
                "facts, and do not treat generated media as evidence of the real event. "
                "When true, name the happening in the supplied news context that the visible "
                "scene plays on, as a playful take, not as a documentary depiction. "
                "Do not introduce unrelated topics or invent a mechanism or connection "
                "when the supplied context is insufficient."
            ),
            f"Optional prefix context: {prefix}",
            *(
                [
                    "The media is an openly fictional short story: its people and events are invented and "
                    "the news only seeded the situation. Say in the caption that it is a story "
                    "(虛構故事), never present it as a real person's account, a reader submission or a "
                    "report of the news event."
                ]
                if strategy == "story_card"
                else []
            ),
        ]
    )
    publish_retry_raw = os.environ.get(
        "AGENTIC_PUBLISH_CAPTION_MAX_RETRIES", "2"
    ).strip()
    publish_max_retries = int(publish_retry_raw) if publish_retry_raw.isdigit() else 2
    publish_model_limit_raw = os.environ.get(
        "AGENTIC_PUBLISH_CAPTION_MAX_MODELS_PER_CALL", ""
    ).strip()
    publish_model_limit = (
        int(publish_model_limit_raw) if publish_model_limit_raw.isdigit() else 0
    )
    x_platforms = [name for name in platforms if name.casefold() == "twitter"]

    def check_answer(value: Any) -> Any:
        # Inside the provider's retry loop, so an unusable answer goes back to the model with the reason.
        validate_publish_caption_payload(value, stage="initial", platforms=platforms)
        caption = clean_social_post_text(value["caption"])
        if not caption or is_caption_placeholder(caption):
            raise ValueError("Caption model returned an empty or placeholder caption.")
        normalize_hashtag_text(value["hashtags"])
        return require_x_version_fits(value, x_platforms[0]) if x_platforms else value

    try:
        payload = client.generate_json(
            manager,
            SOCIAL_CAPTION_SYSTEM_PROMPT,
            user_prompt,
            schema_name="publish_caption",
            language_contract="",
            schema={
                "type": "object",
                "properties": schema_properties,
                "required": ["caption", "hashtags", "platform_captions"],
                "additionalProperties": False,
            },
            # Rotate through the verified provider pool before stopping.
            # A free-pool 429 is often model-specific, so allow every candidate.
            max_retries=max(1, publish_max_retries),
            request_timeout=float(
                os.environ.get("AGENTIC_PUBLISH_CAPTION_TIMEOUT_SECONDS", "60")
            ),
            max_models_per_call=max(1, publish_model_limit)
            if publish_model_limit > 0
            else None,
            repair_attempts=0,
            model="vision" if visual_paths else "text",
            images=visual_paths or None,
            validate_response=check_answer,
        )
        platform_captions = payload["platform_captions"]
        normalized_caption = clean_social_post_text(payload["caption"])
        normalized_hashtag_text = normalize_hashtag_text(payload["hashtags"])
        result: dict[str, Any] = {
            "caption": normalized_caption,
            "hashtags": normalized_hashtag_text,
            # Keep the dispatch contract closed: only requested platform
            # names may survive this boundary, and every value must be text.
            "platform_captions": normalize_platform_captions(
                {
                    str(platform): clean_social_post_text(str(caption))
                    for platform, caption in platform_captions.items()
                },
                platforms=platforms,
                fallback_caption=normalized_caption,
            ),
        }
        return client.mark_payload(result)
    except Exception as exc:
        # Never disguise a provider failure as a generated caption. The
        # publish boundary must stop so the model can be compared honestly.
        raise client.generation_error("prepare_publish_caption", exc) from exc


def require_x_version_fits(payload: Any, platform: str) -> Any:
    """Send an X version that is missing or too long back to the model."""
    captions = payload.get("platform_captions") if isinstance(payload, dict) else None
    by_name = {str(name).casefold(): value for name, value in dict(captions or {}).items()}
    text = clean_social_post_text(str(by_name.get(platform.casefold()) or ""))
    if not text:
        raise ValueError(f"platform_captions.{platform} is missing.")
    weight = twitter_weight(text)
    if weight > TWITTER_CAPTION_WEIGHT_MAX:
        raise ValueError(
            f"platform_captions.{platform} weighs {weight}; the limit is {TWITTER_CAPTION_WEIGHT_MAX} "
            "(Chinese characters and full-width punctuation count 2). Rewrite only that "
            f"field as shorter complete sentences, at most {TWITTER_CAPTION_WEIGHT_MAX * 2 // 5} Chinese characters."
        )
    return payload


def validate_publish_caption_payload(
    payload: Any,
    *,
    stage: str,
    platforms: list[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"Caption {stage} returned a non-object payload.")
    if not isinstance(payload.get("caption"), str):
        raise ValueError(f"Caption {stage} returned a non-string caption.")
    if not isinstance(payload.get("hashtags"), str):
        raise ValueError(
            f"Caption {stage} returned hashtags with an invalid type; expected one space-separated string."
        )
    platform_captions = payload.get("platform_captions")
    if not isinstance(platform_captions, dict):
        raise ValueError(f"Caption {stage} returned invalid platform_captions.")
    expected_platforms = {
        str(platform).strip().casefold()
        for platform in (platforms or [])
        if str(platform).strip()
    }
    invalid_platform_values = [
        str(platform)
        for platform, caption in platform_captions.items()
        if (
            not expected_platforms
            or str(platform).strip().casefold() in expected_platforms
        )
        and not isinstance(caption, str)
    ]
    if invalid_platform_values:
        raise ValueError(
            f"Caption {stage} returned non-string platform captions: {', '.join(invalid_platform_values)}. "
            "Each platform caption is one plain string, never an object or a list."
        )
    return payload


def normalize_hashtag_text(
    hashtags: str,
    *,
    required_hashtags: list[str] | None = None,
) -> str:
    # Hints may influence ordering when the model selected the same tag,
    # but they are deliberately never injected into the model's choice.
    if not isinstance(hashtags, str):
        raise ValueError(
            "Caption model returned hashtags with an invalid type; expected a string."
        )
    seen: list[str] = []
    seen_keys: set[str] = set()
    for token in hashtags.replace("\n", " ").split():
        cleaned = token.strip().rstrip(".,;")
        if not cleaned:
            continue
        if any(marker in cleaned for marker in ("[", "]", "'", '"', ",")):
            raise ValueError("Caption model returned malformed hashtag list notation.")
        if not cleaned.startswith("#"):
            cleaned = f"#{cleaned.lstrip('#')}"
        if "#" in cleaned[1:]:
            raise ValueError("Caption model returned malformed hashtag tokens.")
        key = cleaned[1:].casefold()
        if not key or key in BLOCKED_HASHTAG_KEYS:
            continue
        if key not in seen_keys:
            seen.append(cleaned)
            seen_keys.add(key)
    hint_keys = {
        str(tag).lstrip("#").casefold()
        for tag in (required_hashtags or [])
        if str(tag).strip()
    }
    ordered = [tag for tag in seen if tag[1:].casefold() in hint_keys]
    ordered.extend(tag for tag in seen if tag[1:].casefold() not in hint_keys)
    return " ".join(ordered[:5])


def clean_social_post_text(value: str) -> str:
    """Keep model output publishable without leaking internal field labels."""
    cleaned_lines: list[str] = []
    removable_prefixes = (
        "caption:",
        "main content:",
        "draft post:",
        "platforms:",
        "strategy:",
        "workflow:",
        "stage:",
    )
    for raw_line in str(value or "").splitlines():
        line = raw_line.strip()
        lowered = line.casefold()
        if lowered.startswith("hashtags:"):
            continue
        if line.startswith("#") and all(
            token.startswith("#") for token in line.split()
        ):
            continue
        for prefix in removable_prefixes:
            if lowered.startswith(prefix):
                line = line[len(prefix) :].strip()
                break
        if line:
            cleaned_lines.append(line)
        elif cleaned_lines and cleaned_lines[-1] != "":
            cleaned_lines.append("")
    while cleaned_lines and not cleaned_lines[-1]:
        cleaned_lines.pop()
    return "\n".join(cleaned_lines).strip()


def is_caption_placeholder(caption: str) -> bool:
    normalized = " ".join(str(caption).strip().lower().rstrip(".!?。！？").split())
    return normalized in {
        "none",
        "null",
        "n/a",
        "na",
        "unknown",
        "undefined",
        "no caption",
    }


def normalize_platform_captions(
    raw: dict[Any, Any],
    *,
    platforms: list[str],
    fallback_caption: str = "",
) -> dict[str, str]:
    expected = [
        str(platform).strip() for platform in platforms if str(platform).strip()
    ]
    if not expected:
        expected = [str(key).strip() for key in raw if str(key).strip()]
    by_lower = {str(key).strip().lower(): value for key, value in raw.items()}
    normalized: dict[str, str] = {}
    for platform in expected:
        value = by_lower.get(platform.lower())
        if not isinstance(value, str) or not value.strip():
            if not fallback_caption.strip():
                raise ValueError(f"Caption model omitted platform caption: {platform}")
            # The main article is already grounded and validated. Reusing
            # it is safer than dropping the platform or inventing a second
            # unreviewed variant when a model omits one platform key.
            value = fallback_caption
        normalized[platform] = value.strip()
    return normalized

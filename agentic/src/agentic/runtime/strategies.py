"""Product strategy contracts, independent of planners and model providers.

Routing YAML chooses available candidates and weights. This catalog defines
what each strategy means; it does not select workflows or execute anything.
"""

from dataclasses import dataclass
from typing import Any


WORKFLOW_STAGE_KEYS = (
    "image_workflow_name",
    "video_workflow_name",
    "refine_workflow_name",
)


@dataclass(frozen=True, slots=True)
class GenerationStrategy:
    media_type: str
    primary_workflow_keys: tuple[str, ...]
    image_only: bool = False
    news_grounded: bool = False
    native_story: bool = False
    # The clip ends where it began, so it replays without a seam.
    replayable_loop: bool = False
    # The clip is held to a keyframe that is drawn first; its prompt is finished by the story writer.
    story_keyframe: bool = False
    # Pick one random tone-fit item as inspiration instead of the hottest event.
    news_random_inspiration: bool = False
    # Only these news categories, when the strategy needs everyday material (a loop needs a drawable thing).
    news_categories: tuple[str, ...] = ()
    # Only items whose headline names people in a relationship: a story needs people who want something.
    news_human_situation: bool = False
    # Its writer invents the scene itself, so no scene prompt is written first and news is only a springboard.
    writes_own_scene: bool = False
    # Canvas and art style come from the strategy's own recipe instead of the run's video-sized draw.
    own_art_direction: bool = False
    # Tells one character's story: a drawn pair keeps only its primary subject (12-17: an intruder clip described
    # Tropius beside Waddle Dee though the story never used it).
    single_protagonist: bool = False
    # The news only led to a place or lent one detail, so the post must not name the event.
    caption_omits_news: bool = False
    # Platforms this strategy never posts to.
    skipped_platforms: tuple[str, ...] = ()


# Everyday news with drawable things in it; business, markets, politics and celebrity news gave loop props
# nobody could connect back to the article (12-16: a server-rack door from an acquisition, a council chair), and a
# game skill needs a physical thing to be made of and to hit (12-21: a supply-chain item gave an abstract "package").
LOOP_NEWS_CATEGORIES = (
    "生活", "life", "地方", "local", "寶島", "體育", "運動", "旅遊", "文教", "藝文", "時尚", "3C", "3C家電", "科技",
)
_IMAGE = ("image_workflow_name",)
_NATIVE = ("video_workflow_name", "image_workflow_name", "refine_workflow_name")
# The templates themselves are already posted to Facebook by the project they come from.
_TEMPLATE_HOME = ("facebook", "facebook_profile")
GENERATION_STRATEGIES = {
    "text2img": GenerationStrategy("image", _IMAGE, image_only=True),
    "text2video": GenerationStrategy(
        "text2video", ("video_workflow_name", "image_workflow_name")
    ),
    "text2image2video": GenerationStrategy(
        "text2img2video", (*_IMAGE, "video_workflow_name")
    ),
    "text2image2image": GenerationStrategy(
        "text2img2img", (*_IMAGE, "refine_workflow_name"), image_only=True
    ),
    # Strategy selection dispatches this route to the serial application flow.
    "serial_video": GenerationStrategy("long_video", ()),
    # The article is a springboard for one story the character causes with its own ability, so like the loop it
    # takes a light random pick of everyday news: a story needs a drawable thing to happen to.
    "native_h3_story": GenerationStrategy(
        "native_h3_story",
        ("video_workflow_name", "image_workflow_name"),
        news_grounded=True,
        native_story=True,
        story_keyframe=True,
        news_random_inspiration=True,
        news_categories=LOOP_NEWS_CATEGORIES,
    ),
    "native_h3_t2v_story": GenerationStrategy(
        "native_h3_t2v_story",
        ("video_workflow_name",),
        news_grounded=True,
        native_story=True,
    ),
    # The next three are held to other pictures than an opening frame, and each is its own play (native_h3_plays).
    # Before and after: one place, a long process pressed into seconds between the first and the last frame.
    "native_h3_fl2va_story": GenerationStrategy(
        "native_h3_fl2va_story",
        _NATIVE,
        news_grounded=True,
        native_story=True,
        story_keyframe=True,
        news_random_inspiration=True,
        news_categories=LOOP_NEWS_CATEGORIES,
        single_protagonist=True,
    ),
    # One approved keyframe is both the first and last frame, so the clip
    # replays seamlessly. News is only a springboard for the gag, not a fact
    # contract, so this is deliberately not news_grounded; a cute loop needs a
    # light article, so it takes the tone-fit random pick.
    "native_h3_loop_story": GenerationStrategy(
        "native_h3_loop_story",
        ("video_workflow_name", "image_workflow_name"),
        native_story=True,
        story_keyframe=True,
        replayable_loop=True,
        news_random_inspiration=True,
        news_categories=LOOP_NEWS_CATEGORIES,
        writes_own_scene=True,
    ),
    # A reveal: only the last picture is fixed, and until it opens up the viewer believes something else.
    "native_h3_l2va_story": GenerationStrategy(
        "native_h3_l2va_story",
        ("video_workflow_name", "image_workflow_name"),
        news_grounded=True,
        native_story=True,
        story_keyframe=True,
        news_random_inspiration=True,
        news_categories=LOOP_NEWS_CATEGORIES,
        single_protagonist=True,
    ),
    # A short edited film of one event: reference pictures hold every cast character and the news thing across cuts.
    "native_h3_ref2va": GenerationStrategy(
        "native_h3_ref2va",
        ("video_workflow_name", "image_workflow_name"),
        news_grounded=True,
        native_story=True,
        news_random_inspiration=True,
        news_categories=LOOP_NEWS_CATEGORIES,
    ),
    # One news item and one character become a fused story: N keyframe beats
    # joined by bridge clips so every seam lands on an exact picture.
    "news_fusion_story": GenerationStrategy(
        "news_fusion_story",
        ("video_workflow_name", "image_workflow_name", "refine_workflow_name"),
        news_grounded=True,
        news_random_inspiration=True,
    ),
    # A drawn character wanders into a real photograph: one news-derived real scene, one gag,
    # and a kid's taped sketch of the character fading out of the top-left corner.
    "real_world_intruder": GenerationStrategy(
        "real_world_intruder",
        ("video_workflow_name", "image_workflow_name"),
        news_grounded=True,
        news_random_inspiration=True,
        single_protagonist=True,
    ),
    "sticker_pack": GenerationStrategy(
        "sticker_pack", (*_IMAGE, "video_workflow_name"), image_only=True
    ),
    # A new skill made from one news item: the character uses it on a news-derived target in one locked clip.
    "game_sprite": GenerationStrategy(
        "game_sprite",
        ("video_workflow_name", "image_workflow_name"),
        news_grounded=True,
        news_random_inspiration=True,
        news_categories=LOOP_NEWS_CATEGORIES,
        single_protagonist=True,
    ),
    # A fiction card: the news is only the seed of a human situation, so it takes a light random pick about people.
    "story_card": GenerationStrategy(
        "story_card",
        _IMAGE,
        image_only=True,
        news_grounded=True,
        news_random_inspiration=True,
        news_human_situation=True,
        single_protagonist=True,
    ),
    # Very high quality phone-format stills: composed large, in its own art styles, never used for video.
    "masterwork": GenerationStrategy(
        "masterwork",
        _IMAGE,
        image_only=True,
        news_random_inspiration=True,
        writes_own_scene=True,
        own_art_direction=True,
        single_protagonist=True,
    ),
    # The characters of the run inside a large real place, at feed size.
    "grand_scene": GenerationStrategy(
        "grand_scene",
        _IMAGE,
        image_only=True,
        news_random_inspiration=True,
        writes_own_scene=True,
        own_art_direction=True,
        caption_omits_news=True,
    ),
    # A template from the growing AIMediaPrompt collection, played by the characters of the run. The news is a rolled
    # extra that lends one detail. Two types share one writer because stills and clips publish and count differently.
    "media_prompt": GenerationStrategy(
        "media_prompt",
        (*_IMAGE, "refine_workflow_name"),
        image_only=True,
        news_random_inspiration=True,
        news_categories=LOOP_NEWS_CATEGORIES,
        writes_own_scene=True,
        caption_omits_news=True,
        skipped_platforms=_TEMPLATE_HOME,
    ),
    "media_prompt_video": GenerationStrategy(
        "media_prompt_video",
        _NATIVE,
        news_random_inspiration=True,
        news_categories=LOOP_NEWS_CATEGORIES,
        writes_own_scene=True,
        caption_omits_news=True,
        skipped_platforms=_TEMPLATE_HOME,
    ),
    # One fixed scene, one page per group member; the pages publish as one set.
    "series_carousel": GenerationStrategy("carousel", _IMAGE, image_only=True, single_protagonist=True),
}
CONFIG_MEDIA_TYPE_MAP = {
    name: strategy.media_type for name, strategy in GENERATION_STRATEGIES.items()
}
NATIVE_STORY_GENERATION_TYPES = frozenset(
    name for name, strategy in GENERATION_STRATEGIES.items() if strategy.native_story
)
STORY_KEYFRAME_GENERATION_TYPES = frozenset(
    name for name, strategy in GENERATION_STRATEGIES.items() if strategy.story_keyframe
)
NEWS_GROUNDED_GENERATION_TYPES = frozenset(
    name for name, strategy in GENERATION_STRATEGIES.items() if strategy.news_grounded
)
REPLAYABLE_LOOP_GENERATION_TYPES = frozenset(
    name for name, strategy in GENERATION_STRATEGIES.items() if strategy.replayable_loop
)
OWN_SCENE_GENERATION_TYPES = frozenset(
    name for name, strategy in GENERATION_STRATEGIES.items() if strategy.writes_own_scene
)
SINGLE_PROTAGONIST_GENERATION_TYPES = frozenset(
    name for name, strategy in GENERATION_STRATEGIES.items() if strategy.single_protagonist
)
IMAGE_ONLY_GENERATION_TYPES = frozenset(
    name for name, strategy in GENERATION_STRATEGIES.items() if strategy.image_only
)
# Goal media types, not strategy names: series_carousel plans as "carousel". A goal can also be made without a
# strategy (editing, image-to-video), so the consumers add those types themselves.
STILL_MEDIA_TYPES = frozenset(
    strategy.media_type for strategy in GENERATION_STRATEGIES.values() if strategy.image_only
)
VIDEO_MEDIA_TYPES = frozenset(
    strategy.media_type for strategy in GENERATION_STRATEGIES.values() if not strategy.image_only
)


def media_type_for_generation(generation_type: str) -> str:
    """Resolve a configured generation strategy without guessing a fallback."""
    try:
        return GENERATION_STRATEGIES[generation_type].media_type
    except KeyError as exc:
        raise ValueError(
            f"Unsupported generation strategy: {generation_type}"
        ) from exc


def active_count_keys(
    generation_type: str, stage_candidates: dict[str, list[str]]
) -> set[str]:
    """Counts with an observable consumer in the selected strategy's graph."""
    if generation_type not in GENERATION_STRATEGIES:
        raise ValueError(f"Unsupported generation strategy: {generation_type}")
    active = {"review_selection_limit"}
    if stage_candidates.get("image_workflow_name"):
        active.add("image_count")
    if (
        stage_candidates.get("video_workflow_name")
        and generation_type != "sticker_pack"
    ):
        active.add("video_count")
    if generation_type == "sticker_pack":
        active.update({"sticker_expression_count", "images_per_prompt"})
    return active


def active_count_policy(
    generation_type: str, stage_candidates: dict[str, list[str]], policy: dict[str, Any]
) -> dict[str, Any]:
    active = active_count_keys(generation_type, stage_candidates)
    return {key: value for key, value in (policy or {}).items() if key in active}


def primary_workflow_name(generation_type: str, workflow_plan: dict[str, str]) -> str:
    for key in GENERATION_STRATEGIES[generation_type].primary_workflow_keys:
        value = str(workflow_plan.get(key) or "").strip()
        if value:
            return value
    return ""

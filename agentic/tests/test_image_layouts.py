from __future__ import annotations

from agentic.runtime.prompt_tasks import scenes
from agentic.runtime.prompting import IMAGE_PROMPT_CONTRACT, IMAGE_PROMPT_QUALITY_CLAUSE

CAMERA_SHOT_TERMS = ("low-angle", "over-the-shoulder", "eye-level", "bokeh", "close-up shot")


def test_user_given_an_illustration_set_when_variants_are_planned_then_each_has_its_own_layout_not_a_camera_shot():
    """User Given a text2img set in an illustrated style When the variants are planned Then every variant is offered a different layout idea and none is a photographic camera shot."""
    presentations = [presentation for _, presentation, _ in scenes.IMAGE_FALLBACK_PRESENTATIONS]
    assert len(set(presentations)) == len(presentations) >= 4
    for presentation in presentations:
        assert all(term not in presentation.casefold() for term in CAMERA_SHOT_TERMS)
    for presentation in presentations:
        assert presentation in scenes.IMAGE_VARIANT_RESPONSE_CONTRACT


def test_user_given_a_news_brief_when_the_scene_prompt_is_requested_then_the_writer_is_asked_for_the_key_fact_as_a_touchable_thing_and_no_framing():
    """User Given a news-grounded image request When the first scene prompt is written Then the writer is asked for the article's key fact turned into one touchable thing and is told to leave framing and scale to the picture writer."""
    sent = []

    class Manager:
        pass

    class Client:
        def require_manager(self):
            return Manager()

        def generate_json(self, manager, system, user_prompt, **kwargs):
            sent.append(user_prompt)
            return {"prompt": "Kirby sits inside a giant raincoat pocket.", "creative_seed": "1", "source": "n/a",
                    "source_anchors": [{"source_excerpt": "rain", "visual_mapping": "Kirby sits inside a giant raincoat pocket."}]}

        def mark_payload(self, payload):
            return payload

        def template_fallback(self, fallback, exc):
            raise exc

    scenes.generate_autonomous_scene_prompt(
        Client(), character="Kirby", style="storybook_watercolor", media_type="image",
        news_context={"title": "Heavy rain hits the north", "keyword": "rain", "content": "Rain all weekend."},
        news_grounding_required=True,
    )
    assert sent and scenes.NEWS_IMAGE_THING_CONTRACT in sent[0]
    assert IMAGE_PROMPT_CONTRACT not in sent[0]
    assert "Leave canvas, scale, and composition to the picture writer" in sent[0]


def test_user_given_a_news_driven_image_run_when_the_set_is_requested_then_each_picture_is_a_different_thing_with_close_and_wide_sizes_filling_the_canvas():
    """User Given a bare news-driven image run When the six candidates are requested Then the writer is told that each picture turns one key fact into a different touchable thing, that at least two are close and large and two wide, and that every picture fills the canvas shape it is given."""
    writer = _SetWriter(_six_moments())

    scenes.expand_goal(
        writer,
        _image_goal(
            news_grounding_required=True, news_context=NEWS,
            canvas_width=512, canvas_height=640, canvas_aspect_ratio="4:5",
        ),
        "pastel", [],
    )

    asked = writer.sent[0]
    assert "No two pictures share a thing or a relation" in asked
    assert "at least two pictures are close and large" in asked and "at least two are wide" in asked
    assert "Canvas: 512x640 (4:5); compose every picture to fill this shape." in asked
    assert "quarter" not in scenes.IMAGE_MOMENT_SET_CONTRACT
    assert "no smaller than one third of the frame height" in asked


def test_user_given_an_image_brief_when_the_writer_is_briefed_then_the_picture_is_built_on_one_mechanism_the_brief_offers():
    """User Given an image brief When the writer is briefed Then it must build the picture on one mechanism taken from the brief, show emotion through what light, body and objects physically do, and keep one plain moment when the brief offers no mechanism."""
    contract = IMAGE_PROMPT_CONTRACT.casefold()

    assert "one mechanism" in contract
    for mechanism in ("pocket of warm light", "unbothered", "changing into scenery of a different place", "named graphic medium"):
        assert mechanism in contract
    assert "never through adjectives" in contract
    assert "one plain moment" in contract


def test_user_given_a_contrast_joke_when_the_writer_is_briefed_then_only_that_character_may_be_large_and_the_others_are_named_cast():
    """User Given a brief whose joke is an earnest character among unbothered others When the writer is briefed Then the earnest character may fill up to half the frame, the others must be named cast members, and every other character stays small."""
    contract = IMAGE_PROMPT_CONTRACT.casefold()

    assert "one fifth to one third of the frame height" in contract
    assert "up to half the frame" in contract
    assert "named cast members" in contract
    assert "no writing" in contract


def test_user_given_an_image_prompt_at_any_scale_when_quality_clause_is_applied_then_character_stays_crisp_without_forced_shrinking():
    """User Given an image prompt at any scale When the quality clause is applied Then it preserves the requested framing and requires a crisp recognizable face and silhouette instead of forcing every character to be small and simple."""
    clause = IMAGE_PROMPT_QUALITY_CLAUSE.casefold()

    assert "small and simple" not in clause
    assert "preserve the requested cast, action, and framing" in clause
    assert "crisp" in clause and "recognizable face" in clause
    assert "no writing" in clause


def test_user_given_a_single_scene_image_brief_when_the_writer_is_briefed_then_the_contract_requires_layered_composition_light_and_brushwork():
    """User Given a single-scene image brief When the writer is briefed Then the contract requires viewpoint, focal placement, foreground/midground/background depth, light direction, medium brushwork, and a crisp character face even at small scale."""
    contract = IMAGE_PROMPT_CONTRACT.casefold()

    assert "one concise natural english scene prompt" not in contract
    for cue in ("viewpoint", "focal placement", "foreground", "midground", "background", "light direction", "brushwork"):
        assert cue in contract
    assert "crisp" in contract and "small scale" in contract


class _SetWriter:
    """Fake prompt client; its JSON contract is the one `LLMClient.generate_json` serves."""

    def __init__(self, payload=None, error=None):
        self.payload, self.error, self.sent = payload, error, []

    def require_manager(self):
        if self.error:
            raise self.error
        return object()

    def generate_json(self, manager, system, user_prompt, **kwargs):
        self.sent.append(user_prompt + "\n" + str(kwargs.get("output_contract") or ""))
        return kwargs["validate_response"](self.payload)

    def mark_payload(self, payload):
        return payload

    def template_fallback(self, fallback, exc):
        return fallback

    def generation_error(self, operation, exc=None):
        return RuntimeError(f"{operation}: {exc}")


MOMENT_ACTING = (
    ("hopeful", "Kirby stretches tall on tiptoe peering over the suitcase"),
    ("worried", "Kirby shrinks behind the suitcase with both arms hugging its handle"),
    ("determined", "Kirby leans forward dragging the heavy suitcase by one stubby arm"),
    ("tired", "Kirby flops face down across the top of the suitcase"),
    ("startled", "Kirby leaps backward with arms flung up as the suitcase tips over"),
    ("content", "Kirby sits cross-legged on the suitcase with eyes closed in a smile"),
)


def _six_moments(acting=MOMENT_ACTING):
    return {
        "creative_brief": "Kirby and a suitcase",
        "prompt_sets": [
            {
                "label": f"m{i}",
                "presentation": f"{feeling} beat {i}",
                "feeling": feeling,
                "pose": pose,
                "prompt": f"{pose}, soft pastel drawing of Kirby with a suitcase.",
            }
            for i, (feeling, pose) in enumerate(acting, start=1)
        ],
    }


def _image_goal(**constraints):
    from agentic.runtime.contracts import GoalRequest

    return GoalRequest(
        prompt="Kirby holds a ticket beside an airport sign",
        media_type="image",
        style="pastel",
        constraints={"character": "Kirby", **constraints},
    )


NEWS = {"title": "Airport reopens after typhoon", "keyword": "airport", "content": "Travellers queued with suitcases."}


def test_user_given_a_news_driven_image_run_when_candidates_are_planned_then_the_six_are_different_moments_around_one_source_object():
    """User Given a bare news-driven image run When the six candidates are planned Then the writer is asked for six different moments of the character with one object from the source, not six views of one scene, and all six reach review."""
    writer = _SetWriter(_six_moments())

    result = scenes.expand_goal(
        writer, _image_goal(news_grounding_required=True, news_context=NEWS), "pastel", []
    )

    asked = writer.sent[0]
    assert scenes.IMAGE_MOMENT_SET_CONTRACT in asked
    assert "Preserve the requested scene" not in asked
    assert "Do not create alternate stories" not in asked
    assert len({item["prompt"] for item in result["prompt_sets"]}) == 6
    assert all(item["self_contained"] for item in result["prompt_sets"])


def test_user_given_a_news_driven_image_run_when_the_writer_is_down_then_the_run_stops_instead_of_showing_one_scene_six_times():
    """User Given a bare news-driven image run When the prompt writer is unavailable Then the run fails loudly rather than sending six copies of one scene to review."""
    import pytest

    writer = _SetWriter(error=ValueError("no model"))

    with pytest.raises(RuntimeError):
        scenes.expand_goal(
            writer, _image_goal(news_grounding_required=True, news_context=NEWS), "pastel", []
        )


def _plan_moments(payload):
    return scenes.expand_goal(
        _SetWriter(payload), _image_goal(news_grounding_required=True, news_context=NEWS), "pastel", []
    )


def test_user_given_six_beats_that_repeat_a_feeling_when_candidates_are_planned_then_the_set_is_refused():
    """User Given a news-driven run whose writer gives two beats the same feeling When the six candidates are planned Then the set is refused instead of reaching review as six moods of one."""
    import pytest

    repeated = list(MOMENT_ACTING)
    repeated[3] = ("Hopeful", repeated[3][1])
    with pytest.raises(RuntimeError):
        _plan_moments(_six_moments(repeated))


def test_user_given_six_beats_that_stand_in_the_same_pose_when_candidates_are_planned_then_the_set_is_refused():
    """User Given a writer that describes two beats with almost the same body When the six candidates are planned Then the set is refused, because the characters would look identical in review."""
    import pytest

    same_pose = list(MOMENT_ACTING)
    same_pose[1] = ("worried", "Kirby stretches tall on tiptoe peering over the suitcase now")
    with pytest.raises(RuntimeError):
        _plan_moments(_six_moments(same_pose))


def test_user_given_a_prompt_that_draws_its_pose_with_different_punctuation_when_candidates_are_planned_then_the_set_is_accepted():
    """User Given a writer whose prompt carries each pose with only punctuation or quote differences When the six candidates are planned Then the set is accepted, because the acting is the same."""
    payload = _six_moments()
    payload["prompt_sets"][0]["pose"] += "."
    payload["prompt_sets"][1]["prompt"] = payload["prompt_sets"][1]["prompt"].replace(",", ";", 1)

    assert len(_plan_moments(payload)["prompt_sets"]) == 6


def test_user_given_a_beat_whose_prompt_leaves_out_its_own_pose_when_candidates_are_planned_then_the_set_is_refused():
    """User Given a writer whose prompt for a beat does not draw the pose it announced When the six candidates are planned Then the set is refused, so the picture cannot ignore the acting."""
    import pytest

    payload = _six_moments()
    payload["prompt_sets"][2]["prompt"] = "Kirby stands next to a suitcase, soft pastel drawing."
    with pytest.raises(RuntimeError):
        _plan_moments(payload)


def test_user_given_a_news_driven_image_run_when_the_writer_is_briefed_then_it_must_give_every_beat_its_own_feeling_and_pose_and_let_the_design_set_the_size():
    """User Given a news-driven image run When the writer is briefed Then each picture must carry its own feeling and pose, and the character is large in some pictures and small in a detailed world in others."""
    writer = _SetWriter(_six_moments())

    scenes.expand_goal(
        writer, _image_goal(news_grounding_required=True, news_context=NEWS), "pastel", []
    )

    asked = writer.sent[0]
    assert "feeling" in asked and "pose" in asked
    assert "close and large" in asked and "world rich in detail" in asked
    assert "quiet plain background" not in asked


def test_user_given_their_own_scene_when_candidates_are_planned_then_all_six_keep_that_scene():
    """User Given a scene they wrote themselves When the six candidates are planned Then the writer is told to keep that scene and vary only the layout."""
    writer = _SetWriter(_six_moments())

    scenes.expand_goal(writer, _image_goal(), "pastel", [])

    asked = writer.sent[0]
    assert "Preserve the requested scene" in asked
    assert scenes.IMAGE_MOMENT_SET_CONTRACT not in asked


def test_user_given_a_news_item_when_the_scene_is_written_then_the_character_lives_one_reported_happening_and_no_reported_person_is_drawn():
    """User Given a news-driven run When the scene is written from the article Then the writer is told to let the character live one everyday happening the article reports, keep it traceable to an excerpt, and leave reported people, flags, slogans and writing out of the picture."""
    sent = []

    class Client:
        def require_manager(self):
            return object()

        def generate_json(self, manager, system, user_prompt, **kwargs):
            sent.append(user_prompt)
            return {"prompt": "Kirby hugs an empty pot.", "creative_seed": "1", "source": "n/a",
                    "source_anchors": [{"source_excerpt": "湯圓", "visual_mapping": "Kirby hugs an empty pot."}]}

        def mark_payload(self, payload):
            return payload

    result = scenes.generate_autonomous_scene_prompt(
        Client(), character="Kirby", style="pastel", media_type="sticker_pack",
        news_context={"title": "夜市老攤重新開張 湯圓半小時賣完", "keyword": "湯圓", "content": "第一鍋湯圓半小時賣完。"},
        news_grounding_required=True,
    )

    assert scenes.NEWS_PREMISE_CONTRACT in sent[0]
    assert result["source_anchors"][0]["source_excerpt"] == "湯圓"


# Suitability gate disabled (UnsuitableNewsError / reselect); tests kept commented for re-enabling.
# def test_user_given_an_article_with_no_gentle_happening_when_the_scene_is_written_then_no_scene_is_made_from_it():
#     """User Given an article the writer judges to hold no gentle everyday happening When the scene is written Then no scene is produced from it and the run is told the article is unsuitable."""
#     import pytest
#     from agentic.runtime.news_grounding import UnsuitableNewsError

#     class Client:
#         def require_manager(self):
#             return object()

#         def generate_json(self, manager, system, user_prompt, **kwargs):
#             return kwargs["validate_response"](
#                 {"suitable": False, "prompt": "", "creative_seed": "", "source": "", "source_anchors": []}
#             )

#     with pytest.raises(UnsuitableNewsError):
#         scenes.generate_autonomous_scene_prompt(
#             Client(), character="Kirby", style="pastel", media_type="image",
#             news_context={"title": "工廠意外", "keyword": "意外", "content": "事故調查中。"},
#             news_grounding_required=True,
#         )


# def test_user_given_the_first_picked_article_is_unsuitable_when_a_bare_run_starts_then_another_article_is_picked():
#     """User Given a bare run whose first picked article is unsuitable When the run resolves its scene Then it picks another article and builds the scene from that one."""
#     from types import SimpleNamespace
#     from unittest.mock import patch

#     from agentic.app.generation_routing import _resolve_autonomous_prompt
#     from agentic.runtime.news_grounding import UnsuitableNewsError

#     articles = iter(
#         SimpleNamespace(to_dict=lambda title=title: {"title": title, "keyword": "k", "content": title})
#         for title in ("工廠停工調查", "夜市老攤重新開張 湯圓半小時賣完")
#     )

#     def write_scene(self, *, news_context, **kwargs):
#         if "湯圓" not in news_context["title"]:
#             raise UnsuitableNewsError(news_context["title"])
#         return {"prompt": "Kirby hugs an empty pot.", "source": "autonomous_llm", "source_anchors": []}

#     with patch(
#         "agentic.tools.context_services.NewsContextService.select_news",
#         side_effect=lambda: next(articles),
#     ), patch(
#         "agentic.runtime.llm_engine.LLMPromptEngine.generate_autonomous_scene_prompt", write_scene
#     ):
#         bundle = _resolve_autonomous_prompt(
#             prompt="", character_name="Kirby", style="pastel", media_type="image",
#             generation={}, generation_type="text2img",
#         )

#     assert "湯圓" in bundle["news_context"]["title"]
#     assert bundle["prompt"] == "Kirby hugs an empty pot."


def test_user_given_a_post_with_media_when_the_caption_is_written_then_the_words_follow_the_media_and_tie_back_to_the_source():
    """User Given a post whose media came from a news item When the caption is written Then the writer is told to write what the media shows, tie it to the one source happening it comes from, and tag only what the caption mentions."""
    from agentic.runtime.prompt_tasks.publishing import SOCIAL_CAPTION_SYSTEM_PROMPT as rules

    assert "the post and the media must tell the same thing" in rules
    assert "Every claim about the scene must be visible in the media" in rules
    assert "tie the scene to the one thing in the article it" in rules
    assert "make the post about the article's central event" not in rules
    assert "Tag only" in rules


MOMENT_PROFILE = {
    "role_description": "Kirby is a small pink spherical creature with no mouth.",
    "keywords": "Kirby, pink, spherical body, stubby arms, character",
}


def test_user_given_a_character_with_an_appearance_and_a_tag_list_when_the_moment_writer_is_briefed_then_it_gets_the_appearance_and_not_the_raw_tags():
    """User Given a character whose profile has a written appearance and a raw tag list When a news-driven set is briefed Then the writer reads the appearance and never sees the tag list it could paste into a prompt."""
    writer = _SetWriter(_six_moments())

    scenes.expand_goal(
        writer,
        _image_goal(news_grounding_required=True, news_context=NEWS, character_profile=MOMENT_PROFILE),
        "pastel",
        [],
    )

    asked = writer.sent[0]
    assert "no mouth" in asked
    assert "spherical body, stubby arms" not in asked
    assert "distinguishing traits" not in asked and "defining traits" not in asked


def test_user_given_beats_that_only_name_the_character_when_candidates_are_planned_then_each_beat_describes_the_appearance_once():
    """User Given a writer that names the character without restating its looks When the six candidates are planned Then every beat prompt carries the appearance exactly once."""
    result = scenes.expand_goal(
        _SetWriter(_six_moments()),
        _image_goal(news_grounding_required=True, news_context=NEWS, character_profile=MOMENT_PROFILE),
        "pastel",
        [],
    )

    for item in result["prompt_sets"]:
        assert item["prompt"].casefold().count("small pink spherical creature") == 1


def test_user_given_a_news_driven_image_run_when_the_writer_is_briefed_then_every_prompt_must_state_its_thing_relation_depth_and_light():
    """User Given a news-driven image run When the writer is briefed Then every prompt must name its thing, relation and size, give foreground, midground and background detail that belongs to the thing, and one light source with a visible effect."""
    writer = _SetWriter(_six_moments())

    scenes.expand_goal(
        writer, _image_goal(news_grounding_required=True, news_context=NEWS), "pastel", []
    )

    asked = writer.sent[0]
    assert "the thing, the relation, and how large" in asked
    assert "foreground, a midground, and a background" in asked
    assert "one light source and what it visibly does" in asked


PAIR_WITH_SPECIES_NOTE = {
    "interaction_contract": {"required": True},
    "subjects": [
        {"role": "primary", "name": "Kirby", "profile": MOMENT_PROFILE},
        {"role": "secondary", "name": "Aoudad", "profile": {"role_description": "Aoudad: The Barbary sheep is a species of caprine native to North Africa."}},
    ],
}


def test_user_given_a_second_character_described_only_by_a_species_note_when_the_set_is_briefed_then_the_writer_must_give_it_a_look_of_its_own():
    """User Given a pair whose second character's profile says nothing about its looks When the news set is briefed Then the writer is asked to share one thing in touching contact, to keep what makes each character itself, and to write the unseen character's shape, colours and defining feature into the picture."""
    payload = _six_moments()
    for item in payload["prompt_sets"]:
        item["prompt"] = item["prompt"].replace("drawing of Kirby", "drawing of Kirby and Aoudad")
    writer = _SetWriter(payload)

    scenes.expand_goal(
        writer,
        _image_goal(news_grounding_required=True, news_context=NEWS, subject_context=PAIR_WITH_SPECIES_NOTE),
        "pastel",
        [],
    )

    asked = writer.sent[0]
    assert "bodies touch or overlap" in asked
    assert "keeping what makes each one itself" in asked
    assert "says nothing about how it looks" in asked
    assert "shape, colours, and one unmistakable feature" in asked


def test_user_given_a_long_news_picture_when_candidates_are_planned_then_who_is_in_it_is_read_before_the_scene():
    """User Given a writer that spends many words on the shared thing and its world When the six candidates are planned Then every picture opens with who is in it and what they look like, so the characters are not lost at the end of a long description."""
    result = scenes.expand_goal(
        _SetWriter(_six_moments()),
        _image_goal(news_grounding_required=True, news_context=NEWS, character_profile=MOMENT_PROFILE),
        "pastel",
        [],
    )

    for item in result["prompt_sets"]:
        scene_starts = item["prompt"].index(item["pose"])
        assert item["prompt"].casefold().index("small pink spherical creature") < scene_starts


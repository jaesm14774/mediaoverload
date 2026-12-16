from __future__ import annotations

from agentic.runtime.prompt_tasks import scenes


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


MOMENT_PROFILE = {
    "role_description": "Kirby is a small pink spherical creature with no mouth.",
    "keywords": "Kirby, pink, spherical body, stubby arms, character",
}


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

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


MOMENT_PROFILE = {
    "role_description": "Kirby is a small pink spherical creature with no mouth.",
    "keywords": "Kirby, pink, spherical body, stubby arms, character",
}


def test_user_given_beats_that_only_name_the_character_when_candidates_are_planned_then_each_beat_opens_with_the_appearance_once():
    """User Given a writer that names the character without restating its looks When the six candidates are planned Then every beat prompt carries the appearance exactly once, before the scene, so the character is not lost at the end of a long description."""
    result = scenes.expand_goal(
        _SetWriter(_six_moments()),
        _image_goal(news_grounding_required=True, news_context=NEWS, character_profile=MOMENT_PROFILE),
        "pastel",
        [],
    )

    for item in result["prompt_sets"]:
        prompt = item["prompt"].casefold()
        assert prompt.count("small pink spherical creature") == 1
        assert prompt.index("small pink spherical creature") < item["prompt"].index(item["pose"])

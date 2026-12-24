import pytest

from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, GoalRequest, RunState, SkillContext
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.skills.agent_primitives import AgentPlanningSkills
from provider_fakes import ScriptedLLMManager


def _written_actions(first_action: str, second_action: str, *, serial: bool) -> list[str]:
    def reply(action: str) -> dict:
        return {
            "segments": [
                {
                    "segment_id": "s0",
                    "visual": "Kirby in the meadow",
                    "narration": "",
                    "action": action,
                    "cause": "wind",
                    "effect": "a leaf spins",
                    "camera": "locked",
                }
            ]
        }

    manager = ScriptedLLMManager([reply(first_action), reply(second_action)])
    goal = GoalRequest(
        prompt="One beat.",
        media_type="long_video",
        duration_seconds=10,
        style="watercolor",
        constraints={"character": "Kirby", **({"serial_mode": True} if serial else {})},
    )
    segments = LLMPromptEngine(mode="llm", manager=manager).segment_story(goal, "brief", 1, "playful")
    return [segment["action"] for segment in segments]


CALM = "Kirby presses against the glass, sways gently, and stands ready while the backpack dangles."
LIVELY = "Kirby sprints across the plaza, leaps the bench, and bounces off the lamp post toward the gate."
MOVE_THEN_HOLD = "Kirby leaps onto the crate, lands hard, then stops dead and stares as his mouth falls open."


def test_user_given_a_serial_clip_whose_planned_action_is_only_resting_when_clips_are_written_then_the_writer_is_made_to_write_a_moving_action():
    """User Given a serial beat the writer first plans as pressing, swaying and standing ready When clips are written Then that plan is refused and the moving action the writer gives next is the one used, so no clip is planned to stand still."""
    assert _written_actions(CALM, LIVELY, serial=True) == [LIVELY]


def test_user_given_a_serial_clip_that_moves_big_and_then_holds_on_its_reaction_when_clips_are_written_then_it_is_kept():
    """User Given a serial beat with a leap and landing followed by a held, acted reaction When clips are written Then it is kept as written, because stillness inside a clip is part of the story."""
    assert _written_actions(MOVE_THEN_HOLD, LIVELY, serial=True) == [MOVE_THEN_HOLD]
STILL_OPENING = (
    "0.00-5.00 s: Kirby stands quietly beside the table looking around. "
    "5.00-10.00 s: Kirby leaps at the star pad and lands hard on it. "
    "10.00-15.00 s: Kirby hauls the pad away from the cone across the grass."
)
MOVES_EVERY_BEAT = (
    "0.00-5.00 s: Kirby leaps at the star pad and lands hard on it. "
    "5.00-10.00 s: Kirby hauls the pad away from the cone, then stops dead and stares. "
    "10.00-15.00 s: Kirby dives under the drone and rolls back up with the pad, eyes wide."
)


def test_user_given_a_serial_clip_whose_first_timed_beat_stands_still_when_clips_are_written_then_it_is_refused():
    """User Given a serial plan that stands still in its opening timed beat even if later beats move When clips are written Then it is refused so the episode never opens static."""
    assert _written_actions(STILL_OPENING, MOVES_EVERY_BEAT, serial=True) == [MOVES_EVERY_BEAT]


def test_user_given_a_story_that_is_not_serial_when_clips_are_written_then_a_calm_action_is_not_refused():
    """User Given a non-serial story with a calm action When clips are written Then it is kept, because the moving-action rule belongs to the serial strategy only."""
    assert _written_actions(CALM, LIVELY, serial=False) == [CALM]


def test_user_given_a_serial_episode_when_the_writer_never_gives_a_moving_plan_then_the_episode_stops_instead_of_filming_a_clip_with_no_planned_action():
    """User Given a serial episode whose writer only ever plans resting actions When the clips are written Then writing the plan fails loudly, instead of silently falling back to a clip with no planned action, camera or ending."""
    calm_reply = {
        "segments": [
            {"segment_id": "s0", "visual": "v", "narration": "", "action": CALM, "cause": "c", "effect": "e", "camera": "locked"}
        ]
    }
    goal = GoalRequest(
        prompt="One beat.",
        media_type="long_video",
        duration_seconds=10,
        style="watercolor",
        constraints={"character": "Kirby", "serial_mode": True},
    )
    engine = LLMPromptEngine(mode="llm", manager=ScriptedLLMManager([calm_reply], repeat_last=True))

    with pytest.raises(ValueError, match="big movement"):
        engine.segment_story(goal, "brief", 1, "playful")


def _cast_goal() -> GoalRequest:
    return GoalRequest(
        prompt="四個節拍：開場、問題、升級、解決與鉤子。",
        media_type="long_video",
        duration_seconds=40,
        style="watercolor",
        constraints={
            "character": "Kirby",
            "serial_mode": True,
            "serial_cast": "- Momo：a yellow striped squirrel\n- 嘟嘟：a yellow duckling with a blue bow",
        },
    )


def _beat(action: str) -> dict:
    return {
        "segment_id": "s0", "visual": "Kirby runs", "narration": "", "action": action,
        "cause": "wind", "effect": "leaf spins", "camera": "tracking",
    }


def test_user_given_a_cast_when_a_planned_beat_leaves_a_recurring_character_out_then_the_beat_is_rewritten_until_the_whole_cast_is_in_it():
    """User Given a serial episode with Momo and 嘟嘟 in the cast, listed as the series ledger writes them (name, full-width colon, look) When the planner writes a beat that never names 嘟嘟 Then the plan is sent back for repair and the accepted beat names both, so the clip's last frame still holds the whole cast."""
    without_dede = _beat("Kirby sprints across the meadow past Momo and bounces off a stump")
    with_cast = _beat("Kirby sprints across the meadow past Momo and 嘟嘟 and bounces off a stump")
    manager = ScriptedLLMManager([{"segments": [without_dede]}, {"segments": [with_cast]}])

    segments = LLMPromptEngine(mode="llm", manager=manager).segment_story(_cast_goal(), "brief", 1, "playful")

    assert all(name in segments[0]["action"] for name in ("Momo", "嘟嘟"))


def test_user_given_no_language_model_when_a_serial_episode_is_planned_then_planning_stops_instead_of_filming_a_template_story():
    """User Given the language model is unavailable When a serial episode's clips are planned Then planning stops with an error and no template story is handed to the renderer."""
    with pytest.raises(Exception):
        LLMPromptEngine(mode="template").segment_story(_cast_goal(), "brief", 1, "playful")


def test_user_given_a_serial_plan_with_too_few_beats_when_it_is_written_then_it_is_sent_back_until_every_clip_has_its_own_beat():
    """User Given an episode of two clips When the planner first writes only one beat Then the plan is sent back and the accepted plan gives both clips an action, so no clip is rendered from just an opening look."""
    one = _beat("Kirby sprints across the meadow and bounces off a stump")
    two = _beat("Kirby leaps over a log and rolls into the pond")
    manager = ScriptedLLMManager([{"segments": [one]}, {"segments": [one, two]}])
    goal = GoalRequest(
        prompt="四個節拍：開場、問題、升級、解決與鉤子。", media_type="long_video", duration_seconds=20,
        style="watercolor", constraints={"character": "Kirby", "serial_mode": True},
    )

    segments = LLMPromptEngine(mode="llm", manager=manager).segment_story(goal, "brief", 2, "playful")

    assert len(segments) == 2 and all(segment["action"] for segment in segments)


SAME_HANDLING_THROUGHOUT = (
    "0.00-5.00 s: Nubb pulls the bell rope hard with both arms. "
    "5.00-10.00 s: Nubb pulls the rope again, leaning back. "
    "10.00-15.00 s: Nubb keeps pulling and the bell rings."
)
LOOKS_AROUND = (
    "0.00-5.00 s: Nubb leaps at the bell rope and swings over the crate. "
    "5.00-10.00 s: Nubb turns to the dial and opens the cover. "
    "10.00-15.00 s: Nubb turns the dial and grabs the handle."
)
DIFFERENT_MOVES = (
    "0.00-5.00 s: Nubb leaps at the bell rope and swings over the crate. "
    "5.00-10.00 s: Nubb puffs up like a balloon and lifts the whole bell off its hook. "
    "10.00-15.00 s: Nubb tumbles down with the bell over its head, eyes wide."
)


def _segment(action: str, segment_id: str = "s1") -> dict:
    return {**_beat(action), "segment_id": segment_id}


def _nubb_goal(**constraints) -> GoalRequest:
    return GoalRequest(
        prompt="兩個節拍。", media_type="long_video", duration_seconds=30, style="watercolor",
        constraints={"character": "Nubb", "serial_mode": True, **constraints},
    )


@pytest.mark.parametrize("dull", [SAME_HANDLING_THROUGHOUT, LOOKS_AROUND])
def test_user_given_a_plan_that_repeats_one_handling_or_only_works_a_device_when_clips_are_written_then_it_is_sent_back(dull):
    """User Given a plan that pulls the same rope in every beat, or stands turning a dial When clips are written Then it is sent back, because on screen the character never does anything new."""
    manager = ScriptedLLMManager([{"segments": [_segment(dull)]}, {"segments": [_segment(DIFFERENT_MOVES)]}])

    segments = LLMPromptEngine(mode="llm", manager=manager).segment_story(_nubb_goal(), "brief", 1, "playful")

    assert segments[0]["action"] == DIFFERENT_MOVES


def test_user_given_a_second_clip_the_creator_sent_back_when_it_is_written_again_then_the_accepted_clip_stays_and_the_refused_play_never_returns():
    """User Given an accepted first clip and a second clip sent back with a reason When the episode is written again Then the first beat is untouched, the writer reads the reason, and a second beat that plays the refused moves again is not accepted."""
    accepted = _segment("Nubb leaps onto the crate and lands hard.")
    refused = _segment("Nubb hauls the bell across the floor and shoves it into the wall.", "s2")
    same_moves = _segment("Hauling the heavy bell across the room, Nubb shoves it into the wall.", "s2")
    fresh = _segment(DIFFERENT_MOVES, "s2")
    rewritten_first = _segment("Nubb dives under the crate and rolls out.")
    manager = ScriptedLLMManager(
        [{"segments": [rewritten_first, same_moves]}, {"segments": [rewritten_first, fresh]}]
    )
    goal = _nubb_goal(
        serial_revision={"segment_number": 2, "notes": "鐘一直沒有變化", "story": [accepted, refused]}
    )

    segments = LLMPromptEngine(mode="llm", manager=manager).segment_story(goal, "brief", 2, "playful")

    assert segments[0] == accepted
    assert segments[1]["action"] == DIFFERENT_MOVES
    assert "鐘一直沒有變化" in str(manager.text_model.requests[0]["messages"])


def test_user_given_a_planned_first_clip_when_its_opening_picture_is_prepared_then_the_picture_shows_what_the_clip_starts_from_and_nothing_later():
    """User Given a first clip whose plan starts beside a bell rope and only later lifts the bell When its opening picture is prepared Then the picture is described from that plan's first instant, not from the general brief and not from the later beats."""
    planned = {**_segment(DIFFERENT_MOVES), "visual": "Nubb crouches beside a thick bell rope in a stone tower"}
    written = {
        "prompt": "Nubb leaps at the rope.", "narration": "",
        "overall_soundscape": "rope creaks", "non_diegetic_music": "light strings",
    }
    plan = ExecutionPlan(goal=_nubb_goal(), workflow_name="long_video", nodes=[])
    state = RunState(
        goal={}, metadata={},
        node_outputs={
            "idea-brief": {"opening_keyframe_prompt": "Nubb waves on a sunny hill"},
            "script-plan": {"segments": [planned]},
        },
    )
    node = ExecutionNode("segment-prompt-01", "agent.segment.prepare", inputs={"segment_index": 0})
    engine = LLMPromptEngine(mode="llm", manager=ScriptedLLMManager([written], repeat_last=True))

    picture = AgentPlanningSkills(prompt_engine=engine).prepare_segment(SkillContext(plan, node, state)).outputs[
        "opening_keyframe_prompt"
    ]

    assert "thick bell rope in a stone tower" in picture and "leaps at the bell rope" in picture
    assert "sunny hill" not in picture and "off its hook" not in picture


ABILITY_LIFTS_THE_WASHER = (
    "0.00-3.50 s: Nubb swells into a huge round balloon, still hugging the blanket. "
    "3.50-7.50 s: The blanket goes taut and the whole washer rocks, tips and rises into the air underneath Nubb. "
    "7.50-11.50 s: Nubb gasps, all its air bursts out, and they crash to the floor together. "
    "11.50-15.00 s: Nubb, small again, lies on top of the washer and stares at the door facing the ceiling."
)


def test_user_given_a_clip_whose_turn_lifts_something_off_the_ground_and_ends_on_a_reaction_when_clips_are_written_then_it_is_kept():
    """User Given a clip where the character's ability carries a heavy thing into the air and the last beat is the reaction When clips are written Then the plan is kept, because the turn itself is the big movement of its beat."""
    manager = ScriptedLLMManager(
        [{"segments": [_segment(ABILITY_LIFTS_THE_WASHER)]}, {"segments": [_segment(DIFFERENT_MOVES)]}]
    )

    segments = LLMPromptEngine(mode="llm", manager=manager).segment_story(_nubb_goal(), "brief", 1, "playful")

    assert segments[0]["action"] == ABILITY_LIFTS_THE_WASHER

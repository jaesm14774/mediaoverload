import pytest

from agentic.runtime.contracts import GoalRequest
from agentic.runtime.llm_engine import LLMPromptEngine
from provider_fakes import ScriptedLLMManager


def _segment_request(*, serial: bool, segment_count: int = 4) -> str:
    segments = [
        {
            "segment_id": f"s{index}",
            "visual": "Kirby hops in the meadow",
            "narration": "",
            "action": "Kirby sprints across the meadow toward the hill and bounces off a stump",
            "cause": "wind",
            "effect": "leaf spins",
            "camera": "locked",
        }
        for index in range(segment_count)
    ]
    manager = ScriptedLLMManager([{"segments": segments}])
    goal = GoalRequest(
        prompt="四個節拍：開場、問題、升級、解決與鉤子。",
        media_type="long_video",
        duration_seconds=60,
        style="watercolor",
        constraints={"character": "Kirby", **({"serial_mode": True} if serial else {})},
    )
    LLMPromptEngine(mode="llm", manager=manager).segment_story(
        goal, "brief", segment_count, "playful"
    )
    return "\n".join(
        str(message["content"]) for message in manager.text_model.requests[0]["messages"]
    )


def test_user_given_an_episode_outline_with_one_beat_per_clip_when_clips_are_written_then_each_clip_performs_exactly_its_own_beat():
    """User Given a serial episode outline with a beat for every clip When the clip writer runs Then it is told to give each clip exactly its own beat and invent nothing between them, so the outline is not re-imagined."""
    prompt = _segment_request(serial=True)

    assert "Segment i performs only beat i" in prompt
    assert "do not add a beat the outline does not contain" in prompt.casefold()


def test_user_given_a_serial_episode_when_the_last_clip_is_written_then_it_ends_on_the_open_hook_rather_than_resolving_the_series():
    """User Given a serial episode When the final clip is written Then it shows the small result and then the hook image, and never closes the series question."""
    prompt = _segment_request(serial=True)

    assert "final segment shows the episode's small result and then its hook" in prompt
    assert "ending resolves or reframes the opening" not in prompt


def test_user_given_a_serial_episode_when_clips_are_written_then_each_fifteen_second_clip_gets_four_balanced_narrative_beats_the_camera_can_see():
    """User Given a serial episode of fifteen-second clips When the clip writer runs Then each action is told to be four balanced narrative timed beats with natural rhythm (purposeful launch, logical escalation, clear consequence, and a living expressive breathing beat), with no readable text, notes or phone messages, while a non-serial story is not given that limit."""
    serial = _segment_request(serial=True)
    other = _segment_request(serial=False)

    assert "fifteen-second clip" in serial
    assert "four balanced timed beats" in serial
    assert "0.00-3.50 s" in serial and "11.50-15.00 s" in serial
    assert "in the first second" in serial
    assert "a basket plainly empty" in serial
    assert "no readable text, notes, posters, signs, phone or screen messages" in serial
    assert "fifteen-second clip" not in other
    assert "four balanced timed beats" not in other


def test_user_given_a_serial_episode_when_clips_are_written_then_the_camera_uses_a_full_bleed_expressive_medium_shot_for_all_screens():
    """User Given a serial episode When the clip writer runs Then the camera field plans a steady full-bleed medium shot with the protagonist prominent (~35-45% height) so expressions read vividly on desktop, tablet, and phone screens without push-ins, zooms, or pans, while a non-serial story still gets its locked-camera contract."""
    serial = _segment_request(serial=True).casefold()
    other = _segment_request(serial=False).casefold()

    assert "full-bleed medium shot" in serial
    assert "tracking sideways" not in serial
    assert "35-45% of the frame height" in serial
    assert "desktop, tablet, and phone" in serial
    assert "the camera field itself never contains a [shot] label" in serial
    assert "never a push-in, zoom, orbit or crane" in serial
    assert "a locked camera and what stays in frame" not in serial
    assert "a locked camera and what stays in frame" in other
    assert "the camera stays locked" in other


def test_user_given_a_serial_episode_when_clips_are_written_then_each_clip_has_a_weighted_big_move_and_may_hold_on_what_it_caused():
    """User Given a serial episode When the clip writer runs Then the first clip opens with the hero already going after the goal, the hero's own move touches the wanted thing and causes the trouble, the clip shows whether it worked, any held reaction is short and comes after the move, nothing glides, and sleeping, resting or posing is never the action."""
    prompt = _segment_request(serial=True).casefold()

    assert "at least one big physical move" in prompt
    assert "already going after that goal in the first second" in prompt
    assert "whatever goes wrong is what that attempt causes" in prompt
    assert "whether the attempt worked" in prompt
    assert "about two seconds" in prompt and "the first timed beat never holds" in prompt
    assert "held moment" in prompt
    assert "never glides" in prompt
    assert "sleeping, resting" in prompt
    assert "fast chain of two or three" not in prompt
    assert "still moving" not in prompt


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
GLIDING = "Kirby slides smoothly past the stalls and glides on along the plaza."
MOVE_THEN_HOLD = "Kirby leaps onto the crate, lands hard, then stops dead and stares as his mouth falls open."


def test_user_given_a_serial_clip_whose_planned_action_is_only_resting_when_clips_are_written_then_the_writer_is_made_to_write_a_moving_action():
    """User Given a serial beat the writer first plans as pressing, swaying and standing ready When clips are written Then that plan is refused and the moving action the writer gives next is the one used, so no clip is planned to stand still."""
    assert _written_actions(CALM, LIVELY, serial=True) == [LIVELY]


IN_PLACE = "Kirby bounces lightly on his heels, hops from side to side, and spins on the spot while blinking."
HOP_WITH_GOAL = "Kirby hops toward the gate, bounces off the lamp post, and spins up onto the bench."


def test_user_given_a_serial_clip_planned_as_hopping_on_the_spot_when_clips_are_written_then_it_is_refused_unless_the_hops_go_somewhere():
    """User Given a serial beat planned as bouncing, hopping and spinning in place When clips are written Then it is refused and the writer's next plan is used, while the same kind of hops given a destination are kept."""
    assert _written_actions(IN_PLACE, LIVELY, serial=True) == [LIVELY]
    assert _written_actions(HOP_WITH_GOAL, CALM, serial=True) == [HOP_WITH_GOAL]


def test_user_given_a_serial_clip_with_a_moving_action_when_clips_are_written_then_it_is_kept_as_written():
    """User Given a serial beat planned with running, leaping and bouncing When clips are written Then it is kept."""
    assert _written_actions(LIVELY, CALM, serial=True) == [LIVELY]


def test_user_given_a_serial_clip_planned_as_only_sliding_and_gliding_when_clips_are_written_then_it_is_refused():
    """User Given a serial beat whose only movement is a smooth slide and glide, which renders as drifting When clips are written Then it is refused and the writer's next plan is used."""
    assert _written_actions(GLIDING, LIVELY, serial=True) == [LIVELY]


def test_user_given_a_serial_clip_that_moves_big_and_then_holds_on_its_reaction_when_clips_are_written_then_it_is_kept():
    """User Given a serial beat with a leap and landing followed by a held, acted reaction When clips are written Then it is kept as written, because stillness inside a clip is part of the story."""
    assert _written_actions(MOVE_THEN_HOLD, LIVELY, serial=True) == [MOVE_THEN_HOLD]


STILL_AFTER_OPENING = (
    "0.00-5.00 s: Kirby kicks off the ground, lunges at the controller, lands beside it, and grips the stick. "
    "5.00-10.00 s: Kirby stays crouched beside the controls, blinking slowly while the drone hovers. "
    "10.00-15.00 s: Kirby stays centered at the controls, hand poised on the stick, as the tilted drone keeps hovering."
)
TWO_MOVES_AND_ONE_REACTION = (
    "0.00-5.00 s: Kirby leaps at the star pad and lands hard on it. "
    "5.00-10.00 s: Kirby hauls the pad away from the cone across the grass. "
    "10.00-15.00 s: Kirby pauses beside the pad, eyes wide and mouth open as the tilted drone keeps hovering."
)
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
NAMES_THAT_ONLY_LOOK_LIKE_MOVES = "Kirby admires the dragon charger and stands beside the runway."


def test_user_given_a_serial_clip_that_moves_only_in_its_first_timed_beat_when_clips_are_written_then_it_is_refused():
    """User Given a serial plan whose character leaps in the first seconds and then stays still for the rest of the clip When clips are written Then it is refused and the writer's next plan is used."""
    assert _written_actions(STILL_AFTER_OPENING, MOVES_EVERY_BEAT, serial=True) == [MOVES_EVERY_BEAT]


def test_user_given_a_serial_clip_with_two_moving_beats_and_one_calm_reaction_beat_when_clips_are_written_then_it_is_kept():
    """User Given a serial plan with big moves in the opening and middle beats and one acted reaction beat at the end When clips are written Then it is kept as written without forcing violent filler verbs into the reaction beat."""
    assert _written_actions(TWO_MOVES_AND_ONE_REACTION, MOVES_EVERY_BEAT, serial=True) == [TWO_MOVES_AND_ONE_REACTION]


def test_user_given_a_serial_clip_whose_first_timed_beat_stands_still_when_clips_are_written_then_it_is_refused():
    """User Given a serial plan that stands still in its opening timed beat even if later beats move When clips are written Then it is refused so the episode never opens static."""
    assert _written_actions(STILL_OPENING, MOVES_EVERY_BEAT, serial=True) == [MOVES_EVERY_BEAT]


def test_user_given_a_serial_clip_that_moves_in_every_timed_beat_and_holds_briefly_after_one_move_when_clips_are_written_then_it_is_kept():
    """User Given a serial plan with a big move in each timed beat and a short stare after one of them When clips are written Then it is kept as written."""
    assert _written_actions(MOVES_EVERY_BEAT, STILL_AFTER_OPENING, serial=True) == [MOVES_EVERY_BEAT]


def test_user_given_a_serial_clip_whose_words_only_resemble_moves_when_clips_are_written_then_it_is_refused():
    """User Given a serial plan that only mentions a dragon, a charger and a runway while the character stands When clips are written Then it is refused."""
    assert _written_actions(NAMES_THAT_ONLY_LOOK_LIKE_MOVES, LIVELY, serial=True) == [LIVELY]


@pytest.mark.parametrize(
    "spans",
    [("0.00—5.00 s:", "5.00—10.00 s:", "10.00—15.00 s:"), ("0 to 5 s:", "5 to 10 s:", "10 to 15 s:"), ("0:00-0:05:", "0:05-0:10:", "0:10-0:15:"),
     ("0-5 seconds:", "5-10 sec:", "10-15 sec:"), ("[0.00-5.00 s]:", "[5.00-10.00 s]:", "[10.00-15.00 s]:"), ("Beat 1 (0-5 s):", "Beat 2 (5-10 s):", "Beat 3 (10-15 s):")],
)
def test_user_given_time_spans_written_another_way_when_most_beats_only_stand_then_the_clip_is_still_refused(spans):
    """User Given a serial plan whose time spans are written in another common way and where two of three beats only stand When clips are written Then it is refused just the same."""
    still = f"{spans[0]} Kirby leaps onto the crate. {spans[1]} Kirby stands beside it. {spans[2]} Kirby stares quietly."

    assert _written_actions(still, MOVES_EVERY_BEAT, serial=True) == [MOVES_EVERY_BEAT]


@pytest.mark.parametrize(
    "action",
    ["Kirby ran across the lot.", "Kirby threw the bag into the bin.", "Kirby leapt over the crate.",
     "Kirby swung across the gap.", "Kirby jumps down the stairs.", "Kirby hops up the steps.",
     "Kirby carries the box across the hall.", "Kirby stumbled into the shelf."],
)
def test_user_given_an_ordinarily_worded_big_move_when_clips_are_written_then_it_is_kept(action):
    """User Given a serial beat that describes a big move in past tense or with an everyday verb When clips are written Then it is kept as written."""
    assert _written_actions(action, CALM, serial=True) == [action]


def test_user_given_a_clip_planned_as_hopping_up_and_down_when_clips_are_written_then_it_is_refused():
    """User Given a serial beat that only hops up and down When clips are written Then it is refused, because the hops go nowhere."""
    assert _written_actions("Kirby hops up and down beside the crate.", LIVELY, serial=True) == [LIVELY]


def test_user_given_a_clip_planned_as_falling_asleep_when_clips_are_written_then_it_is_refused_while_a_fall_off_something_is_kept():
    """User Given a serial beat in which the character only falls asleep When clips are written Then it is refused, while falling off a crate is kept."""
    assert _written_actions('Kirby falls asleep on the bench.', LIVELY, serial=True) == [LIVELY]
    assert _written_actions('Kirby falls off the crate.', CALM, serial=True) == ['Kirby falls off the crate.']


def test_user_given_a_story_that_is_not_serial_when_clips_are_written_then_a_calm_action_is_not_refused():
    """User Given a non-serial story with a calm action When clips are written Then it is kept, because the moving-action rule belongs to the serial strategy only."""
    assert _written_actions(CALM, LIVELY, serial=False) == [CALM]


def test_user_given_a_non_serial_story_when_clips_are_written_then_the_existing_resolve_rule_is_unchanged():
    """User Given a story that is not a serial episode When clips are written Then the original one-goal-one-obstacle-one-turn rule still applies."""
    prompt = _segment_request(serial=False)

    assert "ending resolves or reframes the opening" in prompt
    assert "Segment i performs only beat i" not in prompt


def test_user_given_a_serial_episode_when_clips_are_written_then_the_writer_is_not_also_told_the_camera_must_stay_locked_and_never_cut():
    """User Given a serial episode whose camera plan may track or cut When the clip writer runs Then its system message no longer says locked camera, no push-in, pan, orbit or cut, while other stories keep that default."""
    def system_message(serial: bool) -> str:
        goal = GoalRequest(
            prompt="One beat.",
            media_type="long_video",
            duration_seconds=10,
            style="watercolor",
            constraints={"character": "Kirby", **({"serial_mode": True} if serial else {})},
        )
        manager = ScriptedLLMManager([{"segments": [{"segment_id": "s0", "visual": "v", "narration": "", "action": LIVELY, "cause": "c", "effect": "e", "camera": "tracking"}]}])
        LLMPromptEngine(mode="llm", manager=manager).segment_story(goal, "brief", 1, "playful")
        return str(manager.text_model.requests[0]["messages"][0]["content"]).casefold()

    assert "no push-in, pan, orbit, or cut" not in system_message(serial=True)
    assert "no push-in, pan, orbit, or cut" in system_message(serial=False)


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


def test_user_given_a_serial_episode_with_a_recurring_cast_when_clips_are_written_then_every_beat_must_keep_the_whole_cast_in_the_action():
    """User Given a serial episode whose cast is listed When the clip writer runs Then each beat's action must name every recurring character and the whole cast must stay inside the framed area, so the last frame that the next clip continues from still holds them, while other stories are not given that rule."""
    serial = _segment_request(serial=True).casefold()
    other = _segment_request(serial=False).casefold()

    assert "name every recurring character listed above in every beat" in serial
    assert "stays inside the framed area" in serial
    assert "name every recurring character listed above" not in other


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

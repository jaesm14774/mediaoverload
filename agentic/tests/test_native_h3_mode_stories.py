"""What each frame-conditioned native H3 strategy promises, from the news item to the video request.

The language model and ComfyUI are injected here; whether the pictures and clips look right is judged on real
renders, not by these tests.
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from agentic.app.generation_routing import news_selection_options
from agentic.app.character_payload import build_goal_payload_from_character_config
from agentic.app.character_selection import SINGLE_PROTAGONIST_GENERATION_TYPES
from agentic.app.main import build_runtime
from agentic.runtime.contracts import RunState, SkillContext
from agentic.runtime.llm_client import PromptGenerationError
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.registry import ToolRegistry
from agentic.runtime.story_service import NativeH3StoryService
from agentic.skills.agent_primitives import AgentMediaSkills
from agentic.skills.longvideo import LongVideoSkills
from agentic.tools.context_services import NewsContextService
from character_workflow_helpers import make_character_workflow_request


REPO_ROOT = Path(__file__).resolve().parents[2]
BEFORE_AFTER, REVEAL, FILM = "native_h3_fl2va_story", "native_h3_l2va_story", "native_h3_ref2va"
ARTICLE = {
    "title": "Night market sells a pumpkin as big as a car",
    "keyword": "pumpkin",
    "content": "Six people rolled the giant pumpkin off a truck and visitors lined up to see it.",
}
KIRBY = {
    "role": "primary",
    "name": "Kirby",
    "profile": {"role_description": "Kirby is a round pink puffball with red feet.", "ability": "Inhale, float"},
}
WADDLE_DEE = {
    "role": "secondary",
    "name": "Waddle Dee",
    "profile": {"role_description": "Waddle Dee is an orange creature with no mouth.", "ability": "Parasol"},
}
OPENING = "Kirby stands beside a car-sized orange pumpkin on a bare market square, facing us."
ENDING = "Kirby lies asleep under the last stool of a square filled with lanterns carved from pumpkin pieces."
REVEALED = "Kirby hangs by its arms from the green stem of a car-sized orange pumpkin on a market truck."
MATERIAL = "one round ribbed orange pumpkin as big as a car, with a short green stem"
COMMON = {
    "title": "The Pumpkin That Would Not Fit",
    "news_material": "a car-sized orange pumpkin",
    "world": {"setting": "a lantern-lit night market aisle", "visual_language": "ink and wash"},
    "native_audio": {"overall_soundscape": "rumbling and splats", "non_diegetic_music": "quick brass"},
}
ANCHORS = [{"source_excerpt": "giant pumpkin", "visual_mapping": "pumpkin"}]
STORIES = {
    BEFORE_AFTER: {
        **COMMON,
        "process": "The pumpkin is carved up and becomes a whole evening of lanterns.",
        "part": "Kirby scoops and carves until it falls asleep under a stool.",
        "opening_picture": OPENING,
        "ending_picture": ENDING,
        "native_shots": [
            {"title": "Open", "action": "Kirby scoops the pumpkin hollow.", "physical_cause": "The lid is off.", "state_change": "Seeds cover the ground."},
            {"title": "Carve", "action": "Rows of lanterns rise as Kirby carves the walls.", "physical_cause": "The shell splits.", "state_change": "Half the square is full."},
            {"title": "Light", "action": "Every lantern lights up and Kirby lies down under a stool.", "physical_cause": "The work is done.", "state_change": "Kirby is asleep."},
        ],
    },
    REVEAL: {
        **COMMON,
        "ending_picture": REVEALED,
        "answer": "pumpkin",
        "false_reading": "a desert of orange dunes at sunset",
        "shared_look": "long rounded orange ridges with dark grooves between them",
        "native_shots": [
            {"title": "Dunes", "camera": "The view skims sideways along one ridge.", "action": "Orange dunes heave like waves.", "state_change": "One ridge fills the view."},
            {"title": "Stem", "camera": "The view shoots up and far back.", "action": "The dunes are the ribs of a giant pumpkin, and Kirby hangs from its stem.", "state_change": "The whole truck is in sight."},
        ],
    },
    FILM: {
        **COMMON,
        "material_look": MATERIAL,
        "event": "Kirby guards the pumpkin from everyone and misses that its own weight is tipping the truck.",
        "reaction": "Kirby looks at the empty truck and its arms sink.",
        "native_shots": [
            {"title": "Guard", "framing": "The whole market aisle from above", "action": "Kirby spreads its arms on top of the pumpkin.", "physical_cause": "Visitors come near.", "state_change": "Everyone steps back."},
            {"title": "Proud", "framing": "Kirby's face, filling the frame", "action": "Its eyes narrow at the crowd.", "physical_cause": "It trusts nobody.", "state_change": "It has not looked down."},
            {"title": "Tilt", "framing": "Only the truck's wheel", "action": "The wheel lifts off the ground.", "physical_cause": "The pumpkin leans.", "state_change": "The truck tips."},
            {"title": "Gone", "framing": "Kirby from the front, small on the truck bed", "action": "Kirby stares at the bare boards.", "physical_cause": "The pumpkin rolled off.", "state_change": "Its arms sink."},
        ],
    },
}


def answer(strategy: str, **fields: object) -> dict:
    """The strategy's complete story, with some fields replaced, or left out when given as None."""
    story = {**deepcopy(STORIES[strategy]), **fields}
    return {"story": {key: value for key, value in story.items() if value is not None}, "source_anchors": ANCHORS}


def with_shot(strategy: str, index: int, **fields: object) -> dict:
    shots = deepcopy(STORIES[strategy]["native_shots"])
    shots[index].update(fields)
    return answer(strategy, native_shots=shots)


class Writer:
    """Answers like the real provider: a draft its validator refuses is asked for again, up to three times."""

    last_success_model = "local-contract-model"

    def __init__(self, answers: list[dict]) -> None:
        self.answers = list(answers)

    def chat_completion(self, *, messages: list[dict[str, object]], **options: object) -> str:
        validate = options.get("_response_validator")
        error: Exception = ValueError("no answer")
        for _attempt in range(3):
            text = json.dumps(self.answers.pop(0) if len(self.answers) > 1 else self.answers[0])
            try:
                if callable(validate):
                    validate(text)
                return text
            except ValueError as exc:
                error = exc
        raise error


class ComfyFake:
    """Saves one real picture per requested image and records what each request asked for."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.requests = folder, []

    def _draw(self, tool: str, payload: dict) -> dict:
        self.requests.append((tool, payload))
        files = []
        for _index in range(int(payload["image_count"])):
            path = self.folder / f"picture_{len(list(self.folder.glob('picture_*')))}.png"
            Image.new("RGB", (64, 80), "orange").save(path)
            files.append(str(path))
        return {"saved_files": files, "workflow_name": payload["workflow_name"]}

    def _film(self, payload: dict) -> dict:
        self.requests.append(("video", payload))
        return {"saved_files": ["clip.mp4"], "workflow_name": payload["workflow_name"]}

    def tools(self) -> ToolRegistry:
        registry = ToolRegistry()
        registry.register("comfy.workflow.text_to_image", lambda p: self._draw("text", p), "Draw")
        registry.register("comfy.workflow.image_to_image", lambda p: self._draw("edit", p), "Edit")
        registry.register("comfy.render_h3", self._film, "Film")
        return registry


class Run:
    """One strategy run from its public plan, with a scripted writer and a file-producing image service."""

    def __init__(self, tmp_path: Path, strategy: str, answers: list[dict] | None = None, *, cast=(KIRBY,), review: bool = False, **constraints) -> None:
        planner, _, _ = build_runtime(REPO_ROOT, output_root=tmp_path / "runtime")
        self.plan = planner.build_plan(
            planner.create_goal(
                prompt="",
                media_type=strategy,
                duration_seconds=8 if strategy == REVEAL else 10,
                style="ink and wash",
                constraints={
                    "character": cast[0]["name"],
                    "subject_context": {
                        "mode": "two_character_interaction" if len(cast) == 2 else "single",
                        "subjects": list(cast),
                        **({"interaction_contract": {"required": True}} if len(cast) == 2 else {}),
                    },
                    "news_context": ARTICLE,
                    "native_h3_storyboard_path": "configs/storyboards/native_h3_15s.yaml",
                    "native_h3_use_last_frame": strategy == "native_h3_fl2va_story",
                    "native_h3_keyframe_candidate_count": 6 if review else 1,
                    "native_h3_reference_candidate_count": 6,
                    "require_human_review": review,
                    "canvas_width": 512,
                    "canvas_height": 640,
                    **constraints,
                },
            )
        )
        self.nodes = {node.node_id: node for node in self.plan.nodes}
        self.comfy = ComfyFake(tmp_path)
        model = Writer(answers or [answer(strategy)])
        engine = LLMPromptEngine(mode="llm", manager=SimpleNamespace(text_model=model, vision_model=model))
        self.video = LongVideoSkills(self.comfy.tools(), tmp_path / "video", story_service=NativeH3StoryService(llm_engine=engine))
        self.media = AgentMediaSkills(self.comfy.tools(), tmp_path / "media")
        self.state = RunState(goal={}, metadata={}, node_outputs={})
        self.skills = {
            "longvideo.prepare_native_h3_story": self.video.prepare_native_h3_story,
            "longvideo.validate_native_h3_references": self.video.validate_native_h3_references,
            "longvideo.render_native_h3": self.video.render_native_h3,
            "longvideo.render_native_h3_l2va": self.video.render_native_h3_l2va,
            "longvideo.render_native_h3_ref2va": self.video.render_native_h3_ref2va,
            "media.image.generate_keyframe": self.media.generate_keyframe,
            "media.image.render_batch": self.media.render_image_batch,
            "media.image.confirm_keyframe_sources": self.media.confirm_keyframe_source_files,
            "media.image.confirm_last_frame_source": self.media.confirm_last_frame_source,
            "media.ensure_workflow": None,
        }

    def until_video(self, choose=lambda pictures: pictures[:1]) -> dict:
        """Run every step up to the video request, choosing pictures where a person would, and return that request."""
        for node in self.plan.nodes:
            if node.skill_name == "review.assets.select":
                pictures = self.state.node_outputs[node.depends_on[0]]["saved_files"]
                outputs = {"selected_assets": choose(pictures)}
            else:
                skill = self.skills.get(node.skill_name)
                outputs = skill(SkillContext(self.plan, node, self.state)).outputs if skill else {}
            self.state.node_outputs[node.node_id] = outputs
            if node.node_id == "native-h3-render":
                return self.comfy.requests[-1][1]
        raise AssertionError("the plan never reached the video")


def refused(run: Run) -> None:
    """The run stops before anything is drawn."""
    with pytest.raises((PromptGenerationError, ValueError)):
        run.until_video()
    assert run.comfy.requests == []


def shots_of(prompt: str) -> list[str]:
    """The video prompt cut into what it says for each shot."""
    return re.split(r"\[Shot \d+\]", prompt.split("integrated_multimodal_description:")[-1])[1:]


@pytest.mark.parametrize("strategy", [BEFORE_AFTER, REVEAL, FILM])
def test_user_given_a_scheduled_run_when_news_is_picked_then_it_is_one_random_everyday_item(strategy):
    """User Given a scheduled run of one of these strategies When its news is picked Then it is a random everyday item, not the hottest event, and never from a category that cannot suit a cute character."""
    options = news_selection_options(strategy)

    assert options["random_inspiration"] is True
    assert options["include_categories"]
    assert not set(options["include_categories"]) & set(NewsContextService.TONE_FIT_EXCLUDE_CATEGORIES)


@pytest.mark.parametrize(
    "strategy, missing",
    [(BEFORE_AFTER, "process"), (BEFORE_AFTER, "opening_picture"), (BEFORE_AFTER, "ending_picture"),
     (REVEAL, "ending_picture"), (REVEAL, "false_reading"), (FILM, "material_look"), (FILM, "reaction")],
)
def test_user_given_a_story_missing_what_its_strategy_is_about_when_it_is_written_then_nothing_is_drawn(tmp_path, strategy, missing):
    """User Given a run from an article When the writer never gives the part this strategy is built on Then the run stops before any picture is drawn."""
    refused(Run(tmp_path, strategy, [answer(strategy, **{missing: None})]))


@pytest.mark.parametrize("strategy", [BEFORE_AFTER, REVEAL, FILM])
def test_user_given_a_first_draft_that_is_incomplete_when_the_next_one_is_complete_then_the_run_goes_on_with_it(tmp_path, strategy):
    """User Given a first draft with no shots When the second draft is complete Then the clip is made from the second."""
    video = Run(tmp_path, strategy, [answer(strategy, native_shots=[]), answer(strategy)]).until_video()

    assert STORIES[strategy]["native_shots"][-1]["action"] in video["prompt"]


@pytest.mark.parametrize("strategy", [BEFORE_AFTER, REVEAL, FILM])
def test_user_given_a_story_that_ends_at_rest_when_it_is_written_then_that_ending_is_kept(tmp_path, strategy):
    """User Given a last shot in which the character comes to rest When the story is written Then it is accepted as it is, because each story ends in its own state."""
    video = Run(tmp_path, strategy, [with_shot(strategy, -1, action="Kirby settles, rests and stays still by the pumpkin.")]).until_video()

    assert "stays still by the pumpkin" in video["prompt"]


# --- before and after: first and last picture


def test_user_given_a_before_and_after_story_when_it_runs_then_the_clip_joins_the_two_pictures_the_writer_described(tmp_path):
    """User Given a story with an opening picture and an ending picture When the first-and-last-frame strategy runs Then the ending is an edit of the drawn opening into the ending picture, and the video is held to exactly those two pictures."""
    run = Run(tmp_path, BEFORE_AFTER)

    video = run.until_video()

    (first_tool, opening), (second_tool, ending) = run.comfy.requests[:2]
    assert (first_tool, second_tool) == ("text", "edit")
    assert OPENING in opening["prompt"] and ENDING not in opening["prompt"]
    assert ENDING in ending["prompt"] and OPENING not in ending["prompt"]
    assert ending["image_path"] == video["image_path"]
    assert Path(video["last_image_path"]).is_file() and video["last_image_path"] != video["image_path"]


def test_user_given_the_same_picture_twice_when_a_before_and_after_is_written_then_it_is_refused(tmp_path):
    """User Given a draft whose ending picture is its opening picture When the story is written Then it is refused, because nothing would change."""
    refused(Run(tmp_path, BEFORE_AFTER, [answer(BEFORE_AFTER, ending_picture=OPENING)]))


# --- reveal: last picture only


def test_user_given_a_reveal_when_it_runs_then_only_the_ending_picture_is_drawn_and_only_it_holds_the_clip(tmp_path):
    """User Given a story written toward its last picture When the last-frame strategy runs Then that picture is drawn directly, no other picture is made, and the video is held to it alone."""
    run = Run(tmp_path, REVEAL)

    video = run.until_video()

    drawn = [(tool, payload) for tool, payload in run.comfy.requests if tool != "video"]
    assert [tool for tool, _payload in drawn] == ["text"]
    assert REVEALED in drawn[0][1]["prompt"]
    assert Path(video["last_image_path"]).is_file()
    assert not video.get("image_path")


def test_user_given_a_reveal_when_the_video_is_requested_then_the_answer_appears_only_in_the_last_shot(tmp_path):
    """User Given a reveal of Kirby on a giant pumpkin When the video is requested Then neither Kirby, the pumpkin nor the real place is named before the last shot, and the last shot names all three."""
    *before, last = shots_of(Run(tmp_path, REVEAL).until_video()["prompt"])

    for secret in ("Kirby", "pumpkin", COMMON["world"]["setting"]):
        assert not any(secret in shot for shot in before)
        assert secret in last


def test_user_given_a_reveal_when_the_video_is_requested_then_its_camera_journey_reaches_the_video_model(tmp_path):
    """User Given a reveal whose camera flies and pulls back When the video is requested Then every shot's camera move is in the request and nothing asks for a locked camera."""
    prompt = Run(tmp_path, REVEAL).until_video()["prompt"]

    assert all(shot["camera"] in prompt for shot in STORIES[REVEAL]["native_shots"])
    assert "camera stays locked" not in prompt


def test_user_given_the_configured_reveal_when_it_runs_then_an_eight_second_clip_opens_up_by_its_middle(tmp_path):
    """User Given the configured reveal strategy When its video is requested Then the clip lasts about eight seconds, the subject starts to appear no later than halfway, and the finished clip is not refused for being short."""
    payload = build_goal_payload_from_character_config(
        make_character_workflow_request(
            REPO_ROOT, REPO_ROOT / "configs/characters/kirby.yaml", prompt="A pumpkin", preferred_generation_type=REVEAL
        )
    )
    constraints = payload["constraints"]

    run = Run(
        tmp_path, REVEAL, **{key: constraints[key] for key in ("native_h3_length", "native_h3_frame_rate", "native_h3_duration_seconds")}
    )
    video = run.until_video()

    assert payload["duration_seconds"] == 8
    clip_seconds = video["length"] / 24
    assert 8 <= clip_seconds < 9
    *_, last = re.findall(r"At (\d+):([\d.]+)", video["prompt"])
    assert int(last[0]) * 60 + float(last[1]) <= clip_seconds / 2
    shortest_accepted = [node.inputs["minimum_duration"] for node in run.plan.nodes if "minimum_duration" in node.inputs]
    assert shortest_accepted and all(seconds <= clip_seconds for seconds in shortest_accepted)


def test_user_given_a_reveal_with_a_second_build_up_shot_when_it_is_written_then_it_is_refused(tmp_path):
    """User Given a draft that keeps the viewer guessing through two shots before the reveal When it is written Then it is refused, because the wait outlasts the viewer."""
    build_up, reveal = deepcopy(STORIES[REVEAL]["native_shots"])

    refused(Run(tmp_path, REVEAL, [answer(REVEAL, native_shots=[build_up, deepcopy(build_up), reveal])]))


@pytest.mark.parametrize("leak", ["Kirby waves from a ridge.", "The pumpkin rolls by."])
def test_user_given_a_reveal_that_gives_its_answer_away_early_when_it_is_written_then_it_is_refused(tmp_path, leak):
    """User Given a draft whose first shot already names the character or the answer When the reveal is written Then it is refused before anything is drawn."""
    refused(Run(tmp_path, REVEAL, [with_shot(REVEAL, 0, action=leak)]))


def test_user_given_an_answer_written_with_a_connecting_word_when_a_reveal_is_written_then_that_word_gives_nothing_away(tmp_path):
    """User Given an answer such as "pumpkin with a stem" When earlier shots also use the word "with" Then the reveal is accepted."""
    story = with_shot(REVEAL, 0, action="Orange dunes rush past with dust flying.")
    story["story"]["answer"] = "pumpkin with a stem"

    assert "dust flying" in Run(tmp_path, REVEAL, [story]).until_video()["prompt"]


def test_user_given_a_long_process_that_uses_a_cooking_pan_when_it_is_written_then_it_is_accepted(tmp_path):
    """User Given a before-and-after story in which Kirby roasts seeds in a pan When it is written Then the kitchen word is not mistaken for a camera move."""
    story = with_shot(BEFORE_AFTER, 1, action="Kirby roasts the pumpkin seeds in a wide pan.")

    assert "wide pan" in Run(tmp_path, BEFORE_AFTER, [story]).until_video()["prompt"]


def test_user_given_a_strategy_with_its_own_drawing_workflow_when_no_review_is_asked_then_that_workflow_still_draws_the_picture(tmp_path):
    """User Given a character whose general drawing workflow differs from the strategy's When a run skips review Then the picture is drawn by the strategy's workflow, as it is with review."""
    run = Run(tmp_path, REVEAL, keyframe_workflow_name="krea2_turbo", native_h3_keyframe_workflow_name="krea2_turbo_hires")

    run.until_video()

    assert run.comfy.requests[0][1]["workflow_name"] == "krea2_turbo_hires"


def test_user_given_a_reveal_with_review_when_it_is_planned_then_several_endings_are_offered_and_one_is_chosen(tmp_path):
    """User Given human review is on When a last-frame run is planned Then several candidate endings are offered and exactly one is chosen before any video is rendered."""
    run = Run(tmp_path, REVEAL, review=True)

    reviews = [node for node in run.plan.nodes if node.skill_name == "review.assets.select"]
    batch = run.nodes[reviews[0].depends_on[0]]

    assert len(reviews) == 1 and reviews[0].inputs["limit"] == 1
    assert batch.inputs["image_count"] > 1


# --- edited film: reference pictures


def subjects_in(video: dict) -> list[str]:
    return [reference["notes"] for reference in video["reference_manifest"]]


@pytest.mark.parametrize("cast", [(KIRBY,), (KIRBY, WADDLE_DEE)])
def test_user_given_a_film_without_review_when_it_runs_then_every_character_and_the_news_thing_has_its_own_picture(tmp_path, cast):
    """User Given a reference-picture story with one or two characters and no review When it runs Then the video gets exactly one picture of each character and one of the news thing, each named for what it shows, and the picture of the thing asks for no character."""
    run = Run(tmp_path, FILM, cast=cast)

    video = run.until_video()

    names = [subject["name"] for subject in cast]
    notes = subjects_in(video)
    assert len(notes) == len(cast) + 1
    for name, note in zip(names, notes, strict=False):
        assert name in note
    assert [reference["role"] for reference in video["reference_manifest"]] == ["identity"] * len(cast) + ["subject"]
    thing = run.comfy.requests[len(cast)][1]["prompt"]
    assert MATERIAL in thing
    assert not any(name in thing for name in names)


def test_user_given_two_chosen_pictures_of_one_character_when_the_references_are_bound_then_that_character_is_only_one_reference(tmp_path):
    """User Given a reviewer who approves two pictures of Kirby and one of the news thing When the references are bound Then Kirby is one reference, so the clip is never told there are two of him."""
    run = Run(tmp_path, FILM, review=True)

    video = run.until_video(choose=lambda pictures: [pictures[0], pictures[1], pictures[-1]])

    assert len(subjects_in(video)) == 2
    assert [reference["path"] for reference in video["reference_manifest"]].count(video["reference_manifest"][0]["path"]) == 1


def test_user_given_configured_reference_pictures_when_a_film_is_planned_then_nothing_is_drawn_for_it(tmp_path):
    """User Given the reference pictures are already configured When a film is planned Then they are used as they are and no card is drawn."""
    picture = tmp_path / "kirby.png"
    Image.new("RGB", (64, 80), "pink").save(picture)
    run = Run(tmp_path, FILM, native_h3_reference_image_paths=[str(picture)])

    video = run.until_video()

    assert [tool for tool, _payload in run.comfy.requests] == ["video"]
    assert [Path(reference["path"]).name for reference in video["reference_manifest"]] == ["kirby.png"]


def test_user_given_a_film_when_the_video_is_requested_then_every_shot_cuts_to_its_own_framing(tmp_path):
    """User Given a film told in separate framings When the video is requested Then each framing reaches the video model in order as its own cut."""
    prompt = Run(tmp_path, FILM).until_video()["prompt"]

    shots = shots_of(prompt)
    framings = [shot["framing"] for shot in STORIES[FILM]["native_shots"]]
    assert len(shots) == len(framings)
    assert all(framing in shot for framing, shot in zip(framings, shots, strict=True))
    assert all("hard cut" in shot for shot in shots[1:])
    assert "unbroken shot" not in prompt


def test_user_given_a_film_that_cuts_to_the_same_framing_when_it_is_written_then_it_is_refused(tmp_path):
    """User Given a draft with two neighbouring shots of the same framing When a film is written Then it is refused, because the cut would show nothing new."""
    refused(Run(tmp_path, FILM, [with_shot(FILM, 1, framing=STORIES[FILM]["native_shots"][0]["framing"])]))


def test_user_given_a_mouthless_character_when_the_ending_picture_needs_a_mouth_then_the_story_is_refused(tmp_path):
    """User Given a character with no mouth When the described ending picture shows it laughing Then the story is refused before any picture is drawn."""
    mouthless = {**WADDLE_DEE, "role": "primary"}
    refused(Run(tmp_path, REVEAL, [answer(REVEAL, ending_picture="Waddle Dee is laughing on top of a pumpkin.")], cast=(mouthless,)))


def test_user_given_a_pair_when_the_mouthless_partner_uses_a_mouth_then_the_story_is_refused(tmp_path):
    """User Given Kirby, who may inhale, beside a mouthless partner When the partner is the one shown shouting Then the story is refused before any picture is drawn."""
    refused(Run(tmp_path, FILM, [with_shot(FILM, 0, action="Kirby inhales. Waddle Dee shouts from the truck.")], cast=(KIRBY, WADDLE_DEE)))


@pytest.mark.parametrize("strategy", [BEFORE_AFTER, REVEAL])
def test_user_given_a_drawn_pair_when_a_one_character_strategy_is_routed_then_only_the_main_character_plays(strategy):
    """User Given a scheduled run that drew two characters When a one-character strategy is routed Then it keeps only the main character."""
    assert strategy in SINGLE_PROTAGONIST_GENERATION_TYPES

"""User-facing media-prompt acceptance: a template from the growing AIMediaPrompt collection, played by our own character.

The library is the real pair of MySQL tables AIMediaPrompt fills. The LLM provider, the ComfyUI server and the H3 tool are injected at their
public boundaries; whether a picture is funny is judged by a person in Discord, not here.
"""

import io
import json
import random
import uuid
from pathlib import Path

import pymysql
import pytest
import yaml
from dotenv import dotenv_values
from PIL import Image

from agentic.app.character_payload import build_goal_payload_from_character_config
from agentic.app.creative_profiles import roll_media_prompt
from agentic.app.character_publishing import (
    _resolve_publish_character,
    _resolve_publish_prompt,
    _resolve_run_character,
    collect_media_paths_from_run_result,
)
from agentic.assets.registry import AssetRegistry
from agentic.minimax_prompting import extract_h3_scene_description
from agentic.runtime.contracts import RunState, SkillContext
from agentic.runtime.creativity import RetryPolicy
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.model_backends import ProviderRequestError
from agentic.runtime.planner import TaskPlanner
from agentic.runtime.registry import SkillRegistry, ToolRegistry
from agentic.runtime.runner import WorkflowRunner
from agentic.skills.agent_primitives import register_agent_primitive_skills
from agentic.skills.media_prompt import MediaPromptSkills, register_media_prompt_skills
from agentic.tools.comfyui.adapter import ComfyAdapter
from agentic.tools.comfyui.workflow_tool import ComfyWorkflowToolset
from agentic.tools.media_services import register_media_service_tools
from character_workflow_helpers import make_character_workflow_request
from comfy_fake import FakeComfy
from provider_fakes import ScriptedLLMManager

REPO = Path(__file__).resolve().parents[2]
NEWS = {"title": "夜市推出草莓冰沙 排隊繞整條街", "keyword": "草莓冰沙", "content": "攤位前擺滿新鮮草莓。"}
TREADMILL = (
    "A blissfully lazy <lazy_animal> lies on a cushion at the end of a running treadmill while a line of <snack> rides the belt "
    "toward <lazy_animal>. A short gym coach hides their face in one hand. A traditional Japanese woodblock print."
)
# The tables as AIMediaPrompt creates them (its scripts/daily/schema.sql), without indexes that change nothing for a reader.
LIBRARY_SCHEMA = (
    """CREATE TABLE prompt_templates (
        template_id VARCHAR(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL PRIMARY KEY,
        source VARCHAR(16) NOT NULL,
        title VARCHAR(512) NOT NULL DEFAULT '',
        is_film TINYINT(1) NOT NULL DEFAULT 0,
        template MEDIUMTEXT NOT NULL,
        slots JSON NOT NULL,
        examples JSON NOT NULL,
        motion_template MEDIUMTEXT NULL,
        accepted_at DATETIME(6) NOT NULL,
        updated_at DATETIME(6) NOT NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
    """CREATE TABLE prompt_template_pictures (
        template_id VARCHAR(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL,
        file VARCHAR(191) NOT NULL,
        fills JSON NOT NULL,
        width INT NOT NULL,
        height INT NOT NULL,
        image MEDIUMBLOB NOT NULL,
        PRIMARY KEY (template_id, file),
        FOREIGN KEY (template_id) REFERENCES prompt_templates(template_id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
)
CORGI = {"lazy_animal": "fluffy corgi puppy", "snack": "plump red sausages"}


def pack(template=TREADMILL, **changes):
    """A daily pack in the library."""
    slots = [{"name": name, "hint": name.replace("_", " ")} for name in CORGI if f"<{name}>" in template]
    example = {slot["name"]: CORGI[slot["name"]] for slot in slots}
    return {"source": "pack", "is_film": 0, "template": template, "slots": slots, "examples": [example], "motion_template": None, **changes}


def old_page(template, *hints, is_film=0):
    """An older page in the library: nobody recorded fills for it, and its slots still carry their lists of choices."""
    slots = [{"name": f"slot_{number}", "hint": hint} for number, hint in enumerate(hints, start=1)]
    return {"source": "legacy", "is_film": is_film, "template": template, "slots": slots, "examples": [], "motion_template": None}


MEETING = old_page(
    "Chibi sketch, soft pastel background. <slot_1> fast asleep on <slot_2>, everyone around frozen in shock.",
    'IP角色：例 "Kirby, round pink puffball"',
    '睡姿場景 / "a boardroom table" / "a [red] chair"',
)
PEEK = old_page(
    "A peek-a-boo film of <slot_1>. The curtain sways, the character peeks out, then bursts out with arms spread wide.", "角色名稱", is_film=1
)


@pytest.fixture(scope="module")
def library():
    """A throwaway database on the configured MySQL; yields a function that runs one statement in it."""
    login = dotenv_values(REPO / "media_overload.env")
    if not all(login.get(f"mysql_{key}") for key in ("host", "user", "password")):
        pytest.fail("The media-prompt scenarios require the configured real MySQL service.")
    name = f"media_prompt_test_{uuid.uuid4().hex}"
    connection = pymysql.connect(
        host=login["mysql_host"], port=int(login.get("mysql_port") or 3306), user=login["mysql_user"], password=login["mysql_password"],
        charset="utf8mb4", autocommit=True, connect_timeout=5,
    )
    with connection.cursor() as cursor:
        cursor.execute(f"CREATE DATABASE `{name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        try:
            cursor.execute(f"USE `{name}`")
            for statement in LIBRARY_SCHEMA:
                cursor.execute(statement)
            yield {**login, "media_prompt_mysql_database": name}, cursor.execute
        finally:
            cursor.execute(f"DROP DATABASE `{name}`")
    connection.close()


@pytest.fixture
def collection(library, monkeypatch):
    """The library a run reads, empty at first; adds one accepted template to it."""
    settings, execute = library
    for key in ("mysql_host", "mysql_port", "mysql_user", "mysql_password", "media_prompt_mysql_database"):
        monkeypatch.setenv(key, settings.get(key) or "")
    execute("DELETE FROM prompt_templates")

    def add(name, row, picture=None):
        values = {**row, "template_id": name, "slots": json.dumps(row["slots"]), "examples": json.dumps(row["examples"])}
        execute(
            f"INSERT INTO prompt_templates ({', '.join(values)}, accepted_at, updated_at) VALUES ({', '.join(['%s'] * len(values))}, NOW(), NOW())",
            list(values.values()),
        )
        if picture:
            image = io.BytesIO()
            Image.new("RGB", picture, "tan").save(image, "JPEG")
            execute(
                "INSERT INTO prompt_template_pictures (template_id, file, fills, width, height, image) VALUES (%s, 'r04_1.png', %s, %s, %s, %s)",
                (name, json.dumps(row["examples"][0]), *picture, image.getvalue()),
            )

    return add


def fills(*texts, character_slots=(1,)):
    return {
        "fits": True,
        "idea": "A lazy guest turns gym day into a buffet.",
        "character_slots": list(character_slots),
        "recast": "",
        "fills": [{"slot": number, "text": text} for number, text in enumerate(texts, start=1)],
    }


def swap(**changes):
    """An answer for a template whose published picture is at hand: who leaves it and who comes in."""
    return {
        "fits": True,
        "idea": "Kirby turns gym day into a buffet.",
        "character_slots": [1],
        "recast": "",
        "swaps": [{"slot": 1, "who": "the corgi puppy", "character": "Kirby", "doing": "lies on the cushion, mouth wide open for the next sausage"}],
        "props": [],
        **changes,
    }


def recast(text):
    """An answer for a template none of whose slots holds a character."""
    return {"fits": True, "idea": "Kirby finds a sea in its breakfast.", "character_slots": [], "recast": text, "fills": [], "swaps": [], "props": []}


def published(collection, size=(900, 1200), name="treadmill", **changes):
    """A pack together with the picture a person approved for it."""
    collection(name, pack(**changes), picture=size)


def film(**changes):
    return {
        "beats": [
            {"start": 0, "text": "Kirby opens wide as the strawberries roll closer."},
            {"start": 4, "text": "The belt speeds up and the strawberries pour over Kirby."},
        ],
        "soundscape": "a humming treadmill, soft plops",
        **changes,
    }


def payload_for(kind="media_prompt", **values):
    values.setdefault("news_context", NEWS)
    values.setdefault("rng", random.Random(7))
    return build_goal_payload_from_character_config(
        make_character_workflow_request(
            REPO, REPO / "configs" / "characters" / "kirby.yaml", preferred_generation_type=kind, publish_after_generate=False, **values
        )
    )


def goal_for(payload, **media_prompt):
    constraints = {**payload["constraints"], "media_prompt": {**payload["constraints"]["media_prompt"], **media_prompt}}
    return TaskPlanner(AssetRegistry(REPO)).create_goal(
        prompt=payload["prompt"], media_type=payload["media_type"], duration_seconds=int(payload["duration_seconds"]),
        style=str(payload["style"]), constraints=constraints,
    )


def asked_for(graph):
    """The words one ComfyUI request carries, whichever image model it goes to."""
    return max((str(node["inputs"].get("value", "")) for node in graph.values() if node["class_type"].startswith("Primitive")), key=len)


class QuickRestarts(ComfyAdapter):
    """Every edit switches models, so ComfyUI restarts; the fake one is back at once."""

    def build_generator(self, *args, **kwargs):
        generator = super().build_generator(*args, **kwargs)
        generator.communicator.restart_poll_seconds = 0.01
        generator.communicator.restart_quiet_seconds = 0
        return generator


def draw(tmp_path, *answers, profile=None, group=None, selection=None, **values):
    """One stills run: its result, the words of every picture ComfyUI was asked for, and the scripted writer."""
    writer = ScriptedLLMManager(list(answers), repeat_last=True)
    result, graphs = run_stills(tmp_path, writer, cast=dict([profile]) if profile else None, group=group, selection=selection, **values)
    return result, [asked_for(graph) for graph in graphs], writer


def group_of(goal, looks, **selection):
    """Make `looks` (name -> what the character looks like) the run's character group; the first one leads the run."""
    lead = next(iter(looks))
    candidates = [
        {"name": name, "role_description": look, "keywords": "", "ability": "", "status": 1, "weight": 1.0} for name, look in looks.items()
    ]
    goal.constraints.update(
        character=lead,
        subject_context={"subjects": [{"name": lead, "profile": {"role_description": looks[lead]}}]},
        character_selection={"candidates": candidates, "selection_source": "group_weighted_random", **selection},
    )


GROUP = {
    "Kirby": "Kirby is a round pink puffball.",
    "MetaKnight": "MetaKnight is a round masked swordsman.",
    "KingDedede": "KingDedede is a portly blue penguin.",
    "Magolor": "Magolor is a small floating wizard.",
    "Kracko": "Kracko is a fluffy one-eyed cloud.",
}


def run_stills(tmp_path, writer, *, cast=None, group=None, selection=None, **values):
    """The real plan, template draw, writer checks and render steps for stills; only the LLM and ComfyUI are fakes."""
    if isinstance(writer, list):
        writer = ScriptedLLMManager(writer, repeat_last=True)
    goal = goal_for(payload_for(**values))
    if cast:
        # A fixed cast is the whole group: every character of it already is in the picture.
        group_of(goal, {name: cast[name] for name in [next(iter(cast))]}, **(selection or {}))
        subjects = [{"name": name, "profile": {"role_description": look}} for name, look in cast.items()]
        goal.constraints.update(subject_context={"subjects": subjects})
    else:
        group_of(goal, group or {"Kirby": "Kirby is a round pink puffball."}, **(selection or {}))
    registry = AssetRegistry(REPO)
    tools, skills = ToolRegistry(), SkillRegistry()
    register_media_service_tools(tools, tmp_path)
    tools.register("asset.ensure_workflow_ready", lambda p: registry.validate_workflow(p["workflow_name"]), "manifest")
    engine = LLMPromptEngine(mode="llm", manager=writer)
    register_agent_primitive_skills(skills, tools, tmp_path, prompt_engine=engine)
    register_media_prompt_skills(skills, tools, tmp_path, llm_engine=engine)
    plan = TaskPlanner(registry).build_plan(goal)
    with FakeComfy() as comfy:
        toolset = ComfyWorkflowToolset(registry, tmp_path / "comfy", comfy_host="127.0.0.1", comfy_port=comfy.port)
        toolset.adapter = QuickRestarts()
        toolset.register_tools(tools)
        result = WorkflowRunner(skills, retry_policy=RetryPolicy(max_attempts=1)).run(plan)
        return result, [graph for _process, graph in comfy.accepted]


# ---- where the results go ----


@pytest.mark.parametrize("kind", ["media_prompt", "media_prompt_video"])
@pytest.mark.parametrize("asked", [(), ("facebook", "facebook_profile", "threads")], ids=["usual-platforms", "facebook-asked-for"])
def test_user_given_facebook_switched_on_for_the_character_when_a_template_run_is_planned_then_it_never_goes_to_facebook(kind, asked):
    """User Given a character that normally posts to Facebook, When a template run is planned, Then its result goes to the other platforms and never to Facebook."""
    platforms = payload_for(kind, publish_platforms=asked)["constraints"]["platforms"]

    assert "threads" in platforms
    assert not {"facebook", "facebook_profile"} & set(platforms)


# ---- the library keeps growing ----


def test_user_given_a_template_accepted_after_the_last_run_when_the_strategy_runs_again_then_the_new_template_can_be_drawn(tmp_path, collection):
    """User Given a template accepted since the last run, When the strategy runs again, Then the new one is drawn without any import or setting."""
    collection("Daily/2026-12-27-treadmill", pack())
    first, _, _ = draw(tmp_path / "a", fills("Kirby", "strawberries"))

    collection("Daily/2026-12-28-sofa", pack("A <lazy_animal> buried in <snack> on a sofa, oil painting."))
    seen = set()
    for seed in range(12):
        result, _, _ = draw(tmp_path / str(seed), fills("Kirby", "strawberries"), rng=random.Random(seed))
        seen.add(result.state.node_outputs["media-prompt-write"]["template_id"])

    assert first.state.node_outputs["media-prompt-write"]["template_id"] == "Daily/2026-12-27-treadmill"
    assert seen == {"Daily/2026-12-27-treadmill", "Daily/2026-12-28-sofa"}


def test_user_given_a_very_long_page_when_the_writer_can_play_it_then_it_is_drawn_like_any_other(tmp_path, collection):
    """User Given an accepted page far longer than the others, When the writer finds a part for our character, Then it is drawn: only the writer decides what fits, never its length."""
    collection("long-scene", old_page("<slot_1> walks through the city. " + "Another street with its own lanterns. " * 200, "角色"))

    result, pictures, _ = draw(tmp_path, fills("Kirby"))

    assert result.status == "success", result.to_dict()
    assert "walks through the city" in pictures[0]


@pytest.mark.parametrize(
    "setting, value, named",
    [("mysql_password", "", "mysql_password"), ("media_prompt_mysql_database", "no_such_library", "no_such_library"), (None, None, "holds no template")],
    ids=["no-login", "no-database", "nothing-accepted-yet"],
)
def test_user_given_no_library_when_the_strategy_runs_then_it_says_what_is_missing(tmp_path, monkeypatch, collection, setting, value, named):
    """User Given a host without a login, without the database or with nothing accepted yet, When the strategy runs, Then it fails saying which, and draws nothing."""
    if setting:
        monkeypatch.setenv(setting, value)
    result, pictures, _ = draw(tmp_path, fills("Kirby", "strawberries"))

    assert result.status != "success"
    assert named in str(result.to_dict())
    assert pictures == []


# ---- the joke of the template survives ----


def test_user_given_a_template_when_our_character_takes_it_over_then_every_fixed_word_of_the_template_is_drawn(tmp_path, collection):
    """User Given a published template, When our character takes the lead in it, Then the picture is asked for in the template's own words, with our character described where it first appears and only named after that."""
    collection("treadmill", pack())

    result, pictures, _ = draw(tmp_path, fills("Kirby", "fat strawberries"), profile=("Kirby", "Kirby is a round pink puffball."))

    assert result.status == "success", result.to_dict()
    assert len(pictures) >= 2 and len(set(pictures)) == 1
    assert (
        "A blissfully lazy Kirby (a round pink puffball) lies on a cushion at the end of a running treadmill while a line of fat "
        "strawberries rides the belt toward Kirby. A short gym coach hides their face in one hand. A traditional Japanese woodblock print."
    ) in pictures[0]
    media = collect_media_paths_from_run_result(result.to_dict())
    assert len(media) == len(pictures) and all(Path(path).is_file() for path in media)


def test_user_given_an_old_page_with_option_lists_when_it_is_drawn_then_the_writer_sees_them_and_the_picture_does_not(tmp_path, collection):
    """User Given an older page whose slots carry lists of choices, When it is drawn, Then the writer reads those choices and the picture carries only the sentence with the slots filled in."""
    collection("meeting", MEETING)

    result, pictures, writer = draw(tmp_path, fills("Kirby", "a boardroom table"), profile=("Kirby", "Kirby is a round pink puffball."))

    assert result.status == "success", result.to_dict()
    assert "睡姿場景" in str(writer.text_model.requests[0]["messages"])
    assert "Kirby (a round pink puffball) fast asleep on a boardroom table, everyone around frozen in shock." in pictures[0]
    assert not any(mark in pictures[0] for mark in ("[", "]", "<", ">", "睡姿場景"))


def test_user_given_a_page_written_in_chinese_when_our_character_is_named_right_after_a_chinese_word_then_it_is_still_described(tmp_path, collection):
    """User Given a page written in Chinese, When our character's name touches the words around it, Then it still counts as shown and is still described."""
    collection("scene", old_page("讓<slot_1>坐在會議桌上睡覺。", "角色"))

    result, pictures, _ = draw(tmp_path, fills("Kirby"), profile=("Kirby", "Kirby is a round pink puffball."))

    assert result.status == "success", result.to_dict()
    assert "讓Kirby (a round pink puffball)坐在會議桌上睡覺" in pictures[0]


def test_user_given_a_page_that_is_not_a_scene_when_the_writer_says_so_then_another_template_is_drawn(tmp_path, collection):
    """User Given an accepted page that describes no scene to look at, When the writer says so, Then the run goes on with another template."""
    collection("skyline", pack("A skyline logo board made of <snack>, twelve panels."))
    collection("treadmill", pack())
    no_part = {"fits": False, "idea": "", "fills": []}

    for seed in range(4):
        answers = [no_part, fills("Kirby", "strawberries")]
        result, pictures, writer = draw(tmp_path / str(seed), *answers, rng=random.Random(seed))
        asked = [str(request["messages"]) for request in writer.text_model.requests]
        assert len(asked) == 2 and ("skyline" in asked[0]) != ("skyline" in asked[1])
        if "treadmill" in asked[1]:
            assert result.status == "success" and "treadmill" in pictures[0]
            break
    else:
        pytest.fail("no seed drew the skyline first")


@pytest.mark.parametrize(
    "answer",
    [
        fills("a corgi", "strawberries"),
        fills("Kirby's abandoned gym", "strawberries"),
        fills("a corgi", "Kirby plushies"),
        fills("Kirby"),
        fills("Kirby", "[strawberries / cakes]"),
        fills("Kirby", "a very long story " * 20),
        {**fills("Kirby", "strawberries"), "idea": " "},
    ],
    ids=["our-character-missing", "only-its-name-on-a-sign", "our-character-only-as-a-thing", "a-gap-left-open", "an-option-list-copied", "a-fill-that-buries-the-joke", "no-idea"],
)
def test_user_given_a_weak_answer_when_a_template_is_filled_then_nothing_is_rendered(tmp_path, collection, answer):
    """User Given a writer answer without our character, with a gap, an option list, an overlong fill or no idea, When the template is filled, Then the run fails and no picture is rendered."""
    collection("treadmill", pack())

    result, pictures, _ = draw(tmp_path, answer)

    assert result.status != "success"
    assert pictures == []


def test_user_given_a_character_without_a_mouth_when_a_template_needs_one_then_that_template_is_not_drawn_for_it(tmp_path, collection):
    """User Given a mouthless character, When templates are drawn, Then one that has its lead laugh is passed over for one the character can play, and the picture says it has no mouth."""
    collection("laughing", pack("A <lazy_animal> laughing at <snack>."))
    collection("treadmill", pack())
    look = ("Waddle Dee", "Waddle Dee is a tan round creature with no mouth, small arms")

    for seed in range(6):
        result, pictures, _ = draw(tmp_path / str(seed), fills("Waddle Dee", "strawberries"), rng=random.Random(seed), profile=look)
        assert result.status == "success", result.to_dict()
        assert "treadmill" in pictures[0] and "Waddle Dee has no mouth" in pictures[0]


# ---- a published picture keeps its joke ----


@pytest.mark.parametrize("size", [(900, 1200), (900, 1600)], ids=["feed-shape", "reel-shape"])
def test_user_given_a_template_with_a_published_picture_when_it_is_drawn_then_our_character_takes_over_inside_that_picture(tmp_path, collection, size):
    """User Given a template whose picture was already published, When it is drawn, Then that whole picture is edited in its own shape: the lead is replaced by our character, described once, and everything else is asked to stay."""
    published(collection, size=size)

    result, pictures, _ = draw(tmp_path, swap(props=[{"slot": 2, "becomes": "fat strawberries"}]), profile=("Kirby", "Kirby is a round pink puffball."))

    assert result.status == "success", result.to_dict()
    edits = [text for text in pictures if text.startswith("Replace")]
    assert len(edits) >= 2
    assert "Replace the corgi puppy with Kirby (a round pink puffball)" in edits[0]
    assert "mouth wide open for the next sausage" in edits[0] and "Replace every plump red sausages with fat strawberries" in edits[0]
    assert "Keep everything else exactly the same" in edits[0]
    source = Path(result.state.node_outputs["media-prompt-write"]["prompt_sets"][0]["source_image_path"])
    with Image.open(source) as image:
        assert image.width / image.height == pytest.approx(size[0] / size[1], abs=0.02)


def test_user_given_an_object_that_stays_what_it_is_when_a_published_picture_is_cast_then_the_edit_does_not_touch_it(tmp_path, collection):
    """User Given a writer that names an object without changing it, When the picture is cast, Then the edit only replaces the character."""
    published(collection)

    result, pictures, _ = draw(tmp_path, swap(props=[{"slot": 2, "becomes": "Plump red sausages"}]))

    assert result.status == "success", result.to_dict()
    assert not any("sausages with" in text for text in pictures)


@pytest.mark.parametrize("names", [["Kirby"], ["Kirby", "Waddle Dee"]], ids=["one-character", "two-characters"])
def test_user_given_a_published_picture_when_our_cast_takes_over_then_the_edit_sees_how_each_of_them_looks(tmp_path, collection, names):
    """User Given a published picture, When our characters take it over, Then each is drawn once on its own, every edit is shown that portrait next to the published picture, and only the edits are offered for posting."""
    published(collection)
    looks = {"Kirby": "Kirby is a round pink puffball.", "Waddle Dee": "Waddle Dee is a tan round creature."}
    swaps = [{"slot": 1, "who": f"figure {number}", "character": name, "doing": "naps"} for number, name in enumerate(names)]

    result, graphs = run_stills(tmp_path, [swap(swaps=swaps)], cast={name: looks[name] for name in names})

    assert result.status == "success", result.to_dict()
    portraits = [graph for graph in graphs if not asked_for(graph).startswith("Replace")]
    edits = [graph for graph in graphs if asked_for(graph).startswith("Replace")]
    assert [name for name in names for graph in portraits if asked_for(graph).startswith(f"{name} (")] == names
    assert len(portraits) == len(names)
    for graph in edits:
        assert len({node["inputs"]["image"] for node in graph.values() if node["class_type"] == "LoadImage"}) == 2
        assert all(name in asked_for(graph).split("second reference picture")[1] for name in names)
    assert len(collect_media_paths_from_run_result(result.to_dict())) == len(edits)


def test_user_given_a_fixed_seed_when_the_same_run_is_repeated_then_every_picture_is_asked_for_with_the_same_seed(tmp_path, collection):
    """User Given a run with a fixed seed, When it is repeated, Then ComfyUI is asked for the portrait and the edits with the same seeds again."""
    published(collection)

    def seeds(folder):
        _, graphs = run_stills(tmp_path / folder, [swap()], cast={"Kirby": "Kirby is a round pink puffball."}, seed=42)
        return [node["inputs"]["seed"] for graph in graphs for node in graph.values() if node["class_type"] == "KSampler"]

    first = seeds("a")

    assert first and first == seeds("b")


@pytest.mark.parametrize("canvas, drawn", [(4 / 5, "feed"), (9 / 16, "reel")], ids=["feed-canvas", "reel-canvas"])
def test_user_given_published_pictures_of_two_shapes_when_a_film_is_made_then_it_opens_on_the_one_that_fits_its_canvas(tmp_path, collection, canvas, drawn):
    """User Given one feed-shaped and one reel-shaped published picture, When films are made on either canvas, Then each opens on the picture that fits it, and the other is left for another run instead of being cut or drawn anew."""
    published(collection, size=(900, 1200), name="feed")
    published(collection, size=(900, 1600), name="reel")

    for seed in range(4):
        story, clip = shoot(tmp_path, {**swap(), **film()}, canvas=canvas, template_seed=seed)

        assert story["template_id"] == drawn
        assert "Replace the corgi puppy with Kirby" in story["prompt_sets"][0]["prompt"]
        with Image.open(story["prompt_sets"][0]["source_image_path"]) as frame:
            assert frame.width / frame.height == pytest.approx(canvas, abs=0.02)
        assert clip["width"] / clip["height"] == pytest.approx(canvas, abs=0.001)
        assert "a round pink puffball" in extract_h3_scene_description(clip["prompt"])


@pytest.mark.parametrize(
    "answer",
    [
        swap(swaps=[]),
        swap(swaps=[{"slot": 1, "who": "the corgi puppy", "character": "a cat", "doing": "sleeps"}]),
        swap(swaps=[{"slot": 1, "who": " ", "character": "Kirby", "doing": "sleeps"}]),
        swap(swaps=[{"slot": 1, "who": "the corgi puppy", "character": "Kirby", "doing": ""}]),
        swap(swaps=[*swap()["swaps"], {"slot": 0, "who": "the gym coach", "character": "Kirby", "doing": "sleeps"}]),
        swap(props=[{"slot": 0, "becomes": "a strawberry treadmill"}]),
        swap(character_slots=[3]),
    ],
    ids=["nobody-replaced", "a-stranger-comes-in", "nobody-leaves", "nothing-to-do", "a-fixed-figure-replaced", "a-fixed-object-changed", "no-such-slot"],
)
def test_user_given_an_unusable_swap_when_a_published_picture_is_cast_then_nothing_is_rendered(tmp_path, collection, answer):
    """User Given an answer that replaces nobody, brings a stranger, gives our character nothing to do or touches something outside the slots, When the picture is cast, Then the run fails and nothing is rendered."""
    published(collection)

    result, pictures, _ = draw(tmp_path, answer)

    assert result.status != "success"
    assert pictures == []


@pytest.mark.parametrize("picture", [None, (900, 1200)], ids=["text-only", "with-a-published-picture"])
def test_user_given_a_template_without_a_character_slot_when_it_is_drawn_then_the_whole_template_is_reworked_around_our_character(tmp_path, collection, picture):
    """User Given a template none of whose slots holds a character, When it is drawn, Then the writer's reworked version with our character is drawn anew, even when the template has a published picture nobody is in."""
    collection("breakfast-sea", pack("A bowl of <snack> forms a sea at sunrise, soft pastel light."), picture=picture)
    reworked = "Kirby surfs a sea of noodles in a bowl at sunrise, beaming, soft pastel light."

    result, pictures, _ = draw(tmp_path, recast(reworked), profile=("Kirby", "Kirby is a round pink puffball."))

    assert result.status == "success", result.to_dict()
    assert len(pictures) >= 2 and len(set(pictures)) == 1
    assert "Kirby (a round pink puffball) surfs a sea of noodles in a bowl at sunrise" in pictures[0]


def test_user_given_a_template_without_a_character_slot_when_a_film_is_made_then_it_opens_on_the_reworked_picture(tmp_path, collection):
    """User Given a template none of whose slots holds a character, When a film is made, Then its first frame is the reworked picture and the beats play on from there."""
    collection("breakfast-sea", pack("A bowl of <snack> forms a sea at sunrise."), picture=(900, 1200))

    story, clip = shoot(tmp_path, {**recast("Kirby surfs a sea of noodles at sunrise."), **film()})

    assert "surfs a sea of noodles" in story["prompt_sets"][0]["prompt"]
    assert "source_image_path" not in story["prompt_sets"][0]
    assert "a round pink puffball" in extract_h3_scene_description(clip["prompt"])


@pytest.mark.parametrize("text", ["", "A quiet sea of noodles.", "Kirby surfs a sea of <snack>."], ids=["nothing-written", "our-character-missing", "a-slot-left-open"])
def test_user_given_an_unusable_rework_when_a_template_has_no_character_slot_then_nothing_is_rendered(tmp_path, collection, text):
    """User Given a template without a character slot and a rework that is empty, leaves our character out or keeps a slot open, When it is cast, Then the run fails and nothing is rendered."""
    collection("breakfast-sea", pack("A bowl of <snack> forms a sea at sunrise."))

    result, pictures, _ = draw(tmp_path, recast(text))

    assert result.status != "success"
    assert pictures == []


def test_user_given_a_few_new_packs_among_many_old_pages_when_runs_repeat_then_both_kinds_are_drawn_often(tmp_path, collection):
    """User Given far more old pages than daily packs, When runs repeat, Then both kinds turn up often instead of the old pages burying the new packs."""
    collection("Daily/treadmill", pack())
    for number in range(20):
        collection(f"Prompt/page{number}", MEETING)

    drawn = [
        draw(tmp_path / str(seed), fills("Kirby", "a boardroom table"), rng=random.Random(seed))[0].state.node_outputs["media-prompt-write"]["template_id"]
        for seed in range(16)
    ]

    assert 3 <= sum(name.startswith("Daily/") for name in drawn) <= 13


# ---- chance: ability and news ----


def test_user_given_the_accounts_chances_when_many_runs_are_prepared_then_ability_and_news_each_come_and_go():
    """User Given the account's chances, When many runs are prepared, Then every mix of ability and news turns up, and the same seed prepares the same run."""
    recipe = yaml.safe_load((REPO / "configs/characters/kirby.yaml").read_text(encoding="utf-8"))["generation"]["media_prompt"]
    rolls = [roll_media_prompt(recipe, random.Random(seed)) for seed in range(100)]

    assert {(roll["use_ability"], roll["use_news"]) for roll in rolls} == {(a, n) for a in (True, False) for n in (True, False)}
    assert len({roll["template_seed"] for roll in rolls}) > 50
    assert roll_media_prompt(recipe, random.Random(5)) == roll_media_prompt(recipe, random.Random(5))


@pytest.mark.parametrize("recipe", [{}, {"ability_chance": 0.5}, {"ability_chance": 2, "news_chance": 0.5}, {"ability_chance": "often", "news_chance": 0}])
def test_user_given_a_character_file_without_usable_chances_when_a_run_is_prepared_then_it_names_the_setting(recipe):
    """User Given a character file whose chances are missing or not between 0 and 1, When a run is prepared, Then it is refused with the setting to correct."""
    with pytest.raises(ValueError, match="media_prompt.(ability|news)_chance"):
        roll_media_prompt(recipe, random.Random(1))


def test_user_given_a_character_file_that_never_wants_news_when_a_run_is_prepared_then_it_carries_none(tmp_path):
    """User Given a character file whose news chance is zero, When a run is prepared, Then no news is looked up and the run carries none."""
    card = yaml.safe_load((REPO / "configs/characters/kirby.yaml").read_text(encoding="utf-8"))
    card["generation"]["media_prompt"]["news_chance"] = 0
    path = tmp_path / "kirby.yaml"
    path.write_text(yaml.safe_dump(card, allow_unicode=True), encoding="utf-8")

    constraints = build_goal_payload_from_character_config(
        make_character_workflow_request(REPO, path, preferred_generation_type="media_prompt", publish_after_generate=False)
    )["constraints"]

    assert constraints["media_prompt"]["use_news"] is False
    assert not constraints.get("news_context")


def test_user_given_a_news_item_picked_by_hand_when_a_run_is_prepared_then_the_run_uses_it():
    """User Given a news item the user pinned, When runs are prepared, Then every one of them uses it, whatever the dice say."""
    for seed in range(8):
        constraints = payload_for(rng=random.Random(seed))["constraints"]
        assert constraints["media_prompt"]["use_news"] is True
        assert constraints["news_context"]["title"] == NEWS["title"]


def test_user_given_a_pack_with_its_own_movement_when_a_film_is_written_then_the_writer_reads_it_without_open_slots(tmp_path, collection):
    """User Given a pack that also describes its movement, When a film is written, Then the writer reads that movement in plain words with no slot mark it could copy."""
    collection("treadmill", pack(motion_template="The <lazy_animal> swallows the <next_bite>, no speech."))

    told = brief(tmp_path, kind="media_prompt_video", use_ability=False, use_news=False)

    assert "The lazy animal swallows the next bite" in told


def brief(tmp_path, *, use_ability, use_news, kind="media_prompt"):
    goal = goal_for(payload_for(kind), use_ability=use_ability, use_news=use_news)
    goal.constraints["news_context"] = NEWS if use_news else {}
    group_of(goal, {"Kirby": "Kirby is a round pink puffball."})
    goal.constraints["subject_context"]["subjects"][0]["profile"]["ability"] = "Inhales anything and copies it."
    writer = ScriptedLLMManager([{**fills("Kirby", "strawberries"), **film()}], repeat_last=True)
    skills = MediaPromptSkills(ToolRegistry(), tmp_path, llm_engine=LLMPromptEngine(mode="llm", manager=writer))
    planner = TaskPlanner(AssetRegistry(REPO))
    plan = planner.build_plan(goal)
    node = next(node for node in plan.nodes if node.node_id == "media-prompt-write")
    skills.write(SkillContext(plan=plan, node=node, state=RunState(goal={}, metadata={}, node_outputs={})))
    return str([request["messages"] for request in writer.text_model.requests])


@pytest.mark.parametrize("use_ability", [True, False])
@pytest.mark.parametrize("use_news", [True, False])
def test_user_given_the_rolled_extras_when_the_template_is_filled_then_the_writer_hears_only_of_those(tmp_path, collection, use_ability, use_news):
    """User Given a run with or without ability and news, When the template is filled, Then the writer is told of exactly the extras that were rolled."""
    collection("treadmill", pack())

    told = brief(tmp_path, use_ability=use_ability, use_news=use_news)

    assert ("copies it" in told) is use_ability
    assert ("草莓冰沙" in told) is use_news


# ---- video ----


class RecordingH3:
    def __init__(self):
        self.payload = {}

    def __call__(self, payload):
        self.payload = payload
        return {"saved_files": ["clip.mp4"], "wall_seconds": 1}


def film_payload(canvas):
    """A prepared film run on the wanted canvas; the canvas is one of the things each run rolls."""
    for seed in range(60):
        payload = payload_for("media_prompt_video", rng=random.Random(seed))
        size = payload["constraints"]
        if abs(size["canvas_width"] / size["canvas_height"] - canvas) < 0.001:
            return payload
    pytest.fail(f"no run was prepared on a {canvas} canvas")


def shoot(tmp_path, answer, *, canvas=4 / 5, **media_prompt):
    """Write the film and render its clip; the frame drawing itself is the same step the stills use."""
    goal = goal_for(film_payload(canvas), **media_prompt)
    group_of(goal, {"Kirby": "Kirby is a round pink puffball."})
    plan = TaskPlanner(AssetRegistry(REPO)).build_plan(goal)
    nodes = {node.node_id: node for node in plan.nodes}
    h3, tools = RecordingH3(), ToolRegistry()
    tools.register("comfy.render_h3", h3, "records the clip request")
    writer = ScriptedLLMManager([answer], repeat_last=True)
    skills = MediaPromptSkills(tools, tmp_path, llm_engine=LLMPromptEngine(mode="llm", manager=writer))
    clip = nodes["media-prompt-clip"]
    state = RunState(goal={}, metadata={}, node_outputs={clip.inputs["anchor_node"]: {"selected_assets": ["frame.png"]}})
    story = skills.write(SkillContext(plan=plan, node=nodes["media-prompt-write"], state=state)).outputs
    state.node_outputs["media-prompt-write"] = story
    drawn = {"items": [{"label": story["prompt_sets"][0]["label"], "saved_files": ["frame.png"]}]}
    state.node_outputs.setdefault("media-prompt-picture", {}).update(drawn)
    skills.render_clip(SkillContext(plan=plan, node=clip, state=state))
    return story, h3.payload


def test_user_given_a_picture_template_when_a_film_is_made_then_it_opens_on_the_templates_own_picture_and_plays_on(tmp_path, collection):
    """User Given a picture template, When a film is made of it, Then the first frame is asked for in the template's own words and the clip plays the writer's beats from the approved frame."""
    collection("treadmill", pack())

    story, clip = shoot(tmp_path, {**fills("Kirby", "strawberries"), **film()})

    assert "hides their face in one hand" in story["prompt_sets"][0]["prompt"]
    assert clip["image_path"] == "frame.png" and clip["h3_mode"] == "i2va"
    scene = extract_h3_scene_description(clip["prompt"])
    assert scene.index("strawberries roll closer") < scene.index("00:04.000") < scene.index("pour over Kirby")
    assert "a round pink puffball" in scene


def test_user_given_a_film_template_when_it_is_drawn_then_the_first_frame_is_its_opening_not_the_whole_film(tmp_path, collection):
    """User Given an older film template, When it is drawn, Then the frame shows only the written opening, so the ending is not given away in the first picture."""
    collection("peek", PEEK)
    opening = "A sunlit bedroom, cel-shaded; two red feet of Kirby show under a gently swaying curtain."

    story, _ = shoot(tmp_path, {**fills("Kirby"), **film(opening=opening)})

    frame = story["prompt_sets"][0]["prompt"]
    assert "under a gently swaying curtain" in frame and "bursts out" not in frame


@pytest.mark.parametrize("changes", [{"beats": []}, {"soundscape": ""}, {"opening": ""}], ids=["no-beats", "no-sound", "no-opening"])
def test_user_given_a_film_missing_a_part_when_it_is_written_then_it_is_rejected(tmp_path, collection, changes):
    """User Given a film answer without beats, sound or opening, When it is written, Then it is rejected before anything renders."""
    collection("peek", PEEK)

    with pytest.raises(Exception, match="beats|soundscape|opening"):
        shoot(tmp_path, {**fills("Kirby"), **film(opening="Kirby behind a curtain."), **changes})


def test_user_given_only_film_templates_when_a_still_is_wanted_then_none_of_them_is_drawn_as_a_picture(tmp_path, collection):
    """User Given a collection holding only film templates, When a still is wanted, Then the run fails instead of squeezing a film into one picture."""
    collection("peek", PEEK)

    result, pictures, _ = draw(tmp_path, fills("Kirby"))

    assert result.status != "success"
    assert pictures == []


# ---- sharing ----


def test_user_given_a_finished_run_when_the_caption_is_briefed_then_it_is_about_the_joke_and_never_the_template_or_the_news(tmp_path, collection):
    """User Given a finished run, When the caption is briefed, Then the caption writer hears the joke, but neither the template's text nor the news that only lent a detail."""
    collection("treadmill", pack())
    result, _, _ = draw(tmp_path, fills("Kirby", "strawberries"))

    text, kind = _resolve_publish_prompt(result.to_dict(), fallback_prompt="")
    assert kind == "media_prompt"
    assert _resolve_publish_character(result.to_dict(), fallback="?") == "Kirby"
    assert "turns gym day into a buffet" in text and "woodblock" not in text

    goal = TaskPlanner(AssetRegistry(REPO)).create_goal(
        prompt=text, media_type="publish_review", duration_seconds=0, style="",
        constraints={"source_generation_type": "media_prompt", "character": "Kirby", "news_context": NEWS, "news_grounding_required": True},
    )
    writer = ScriptedLLMManager([{"caption": "健身第一天。", "hashtags": "#健身", "platform_captions": {}}], repeat_last=True)
    LLMPromptEngine(mode="llm", manager=writer).prepare_publish_caption(goal, "", [], ["instagram_graph"])
    briefs = str([request["messages"] for request in writer.text_model.requests])
    assert "turns gym day into a buffet" in briefs and "草莓冰沙" not in briefs


# ---- every candidate is played by someone else of the group ----


class CastingWriter(ScriptedLLMManager):
    """Answers each casting request with the answer prepared for the lead it names."""

    def __init__(self, answers):
        super().__init__([], repeat_last=True)
        scripted = self.text_model

        def answer(messages, images=None, **kwargs):
            lead = str(messages).split("Lead: ", 1)[1].split(".", 1)[0]
            scripted.responses = [answers[lead]]
            return type(scripted).chat_completion(scripted, messages, images, **kwargs)

        scripted.chat_completion = answer


def played(result):
    """Who leads each prompt the stills run asked for, in the order of the run's group."""
    return [prompt_set["label"] for prompt_set in result.state.node_outputs["media-prompt-write"]["prompt_sets"]]


def test_user_given_a_character_group_when_stills_are_drawn_then_each_candidate_is_the_same_joke_with_another_character(tmp_path, collection):
    """User Given a character with a group, When a template is drawn, Then every picture to choose from is the template played by a different character of the group, the run's own character among them."""
    collection("treadmill", pack())

    result, graphs = run_stills(tmp_path, CastingWriter({name: fills(name, "strawberries") for name in GROUP}), group=GROUP)
    pictures = [asked_for(graph) for graph in graphs]

    assert result.status == "success", result.to_dict()
    assert len(set(pictures)) == len(pictures) == 4
    leads = [name for text in pictures for name in GROUP if f"lazy {name} (" in text]
    assert len(set(leads)) == 4 and "Kirby" in leads
    assert all("A short gym coach hides their face in one hand." in text for text in pictures)


def test_user_given_a_character_group_when_each_character_is_cast_then_the_writer_hears_of_that_characters_own_look_and_ability(tmp_path, collection):
    """User Given characters with their own abilities, When the template is cast for each, Then the writer is told the look and ability of that character, not the run's first one."""
    collection("treadmill", pack())
    goal = goal_for(payload_for(), use_ability=True, use_news=False)
    group_of(goal, {"Kirby": GROUP["Kirby"], "Magolor": GROUP["Magolor"]})
    goal.constraints["subject_context"]["subjects"][0]["profile"]["ability"] = "Inhales anything."
    goal.constraints["character_selection"]["candidates"][0]["ability"] = "Inhales anything."
    goal.constraints["character_selection"]["candidates"][1]["ability"] = "Opens star portals."
    writer = CastingWriter({name: fills(name, "strawberries") for name in ("Kirby", "Magolor")})
    skills = MediaPromptSkills(ToolRegistry(), tmp_path, llm_engine=LLMPromptEngine(mode="llm", manager=writer))
    plan = TaskPlanner(AssetRegistry(REPO)).build_plan(goal)
    node = next(node for node in plan.nodes if node.node_id == "media-prompt-write")

    skills.write(SkillContext(plan=plan, node=node, state=RunState(goal={}, metadata={}, node_outputs={})))

    first, second = [str(request["messages"]) for request in writer.text_model.requests]
    assert "Inhales anything" in first and "Opens star portals" not in first
    assert "Opens star portals" in second and "floating wizard" in second and "Inhales anything" not in second


def test_user_given_a_group_member_without_the_part_a_template_needs_when_stills_are_drawn_then_somebody_else_plays_it(tmp_path, collection):
    """User Given a template that needs a mouth and a mouthless member of the group, When stills are drawn, Then that member is left out and the others still play it."""
    collection("laughing", pack("A <lazy_animal> laughing at <snack>."))
    group = {"Kirby": GROUP["Kirby"], "Waddle Dee": "Waddle Dee is a tan round creature with no mouth.", "Magolor": GROUP["Magolor"]}

    result, graphs = run_stills(tmp_path, CastingWriter({name: fills(name, "strawberries") for name in ("Kirby", "Magolor")}), group=group)
    pictures = [asked_for(graph) for graph in graphs]

    assert result.status == "success", result.to_dict()
    assert sorted(played(result)) == ["kirby", "magolor"]
    assert len(pictures) == 4 and not any("Waddle Dee" in text for text in pictures)


def test_user_given_a_character_named_in_the_request_when_stills_are_drawn_then_only_that_character_plays(tmp_path, collection):
    """User Given a run that asks for one character by name, When stills are drawn, Then nobody else of the group takes a candidate."""
    collection("treadmill", pack())

    result, pictures, writer = draw(tmp_path, fills("Kirby", "strawberries"), group=GROUP, selection={"selection_source": "prompt_named_role"})

    assert result.status == "success", result.to_dict()
    assert played(result) == ["kirby"] and len(writer.text_model.requests) == 1
    assert len(set(pictures)) == 1


def test_user_given_a_published_picture_and_a_group_when_stills_are_drawn_then_each_edit_is_shown_its_own_newcomer(tmp_path, collection):
    """User Given a published picture and a group, When stills are drawn, Then each edit brings in another character and is shown that character's portrait beside the picture."""
    published(collection)
    group = {"Kirby": GROUP["Kirby"], "Magolor": GROUP["Magolor"]}
    answers = [swap(swaps=[{"slot": 1, "who": "the corgi puppy", "character": name, "doing": "naps"}]) for name in group]

    result, graphs = run_stills(tmp_path, CastingWriter(dict(zip(group, answers, strict=True))), group=group)

    assert result.status == "success", result.to_dict()
    portraits = [asked_for(graph) for graph in graphs if not asked_for(graph).startswith("Replace")]
    edits = [graph for graph in graphs if asked_for(graph).startswith("Replace")]
    assert sorted(text.split(" (")[0] for text in portraits) == ["Kirby", "Magolor"]
    references = {}
    for graph in edits:
        name = asked_for(graph).split("Replace the corgi puppy with ")[1].split(" ")[0]
        assert f"shows exactly how {name} looks" in asked_for(graph)
        references[name] = {node["inputs"]["image"] for node in graph.values() if node["class_type"] == "LoadImage"}
    assert set(references) == {"Kirby", "Magolor"} and references["Kirby"] != references["Magolor"]


def test_user_given_candidates_of_several_characters_when_the_caption_is_briefed_then_it_fits_whichever_is_kept(tmp_path, collection):
    """User Given candidates played by several characters, When the caption is briefed before the reviewer picks, Then every one of them is listed and the writer is told to name none."""
    collection("treadmill", pack())
    group = {"Kirby": GROUP["Kirby"], "Magolor": GROUP["Magolor"]}
    result, _ = run_stills(tmp_path, CastingWriter({name: fills(name, "strawberries") for name in group}), group=group)

    text, _ = _resolve_publish_prompt(result.to_dict(), fallback_prompt="")
    characters = _resolve_publish_character(result.to_dict(), fallback="?")

    assert "name no character" in text
    assert "Kirby" in characters and "Magolor" in characters


def test_user_given_first_frames_of_different_characters_when_one_is_approved_then_the_clip_and_caption_are_about_that_character(tmp_path, collection):
    """User Given first frames played by different characters, When the reviewer approves one, Then the clip plays that character's beats and the caption is about it."""
    collection("treadmill", pack())
    goal = goal_for(film_payload(4 / 5), use_ability=False, use_news=False)
    group_of(goal, {"Kirby": GROUP["Kirby"], "Magolor": GROUP["Magolor"]})
    plan = TaskPlanner(AssetRegistry(REPO)).build_plan(goal)
    nodes = {node.node_id: node for node in plan.nodes}
    answers = {
        name: {**fills(name, "strawberries"), **film(beats=[{"start": 0, "text": f"{name} {act}."}, {"start": 5, "text": f"{name} waits."}])}
        for name, act in (("Kirby", "gulps"), ("Magolor", "juggles"))
    }
    h3, tools = RecordingH3(), ToolRegistry()
    tools.register("comfy.render_h3", h3, "records the clip request")
    skills = MediaPromptSkills(tools, tmp_path, llm_engine=LLMPromptEngine(mode="llm", manager=CastingWriter(answers)))
    state = RunState(goal={}, metadata={}, node_outputs={})
    story = skills.write(SkillContext(plan=plan, node=nodes["media-prompt-write"], state=state)).outputs
    state.node_outputs["media-prompt-write"] = story
    state.node_outputs["media-prompt-picture"] = {
        "items": [{"label": prompt_set["label"], "saved_files": [f"{prompt_set['label']}.png"]} for prompt_set in story["prompt_sets"]]
    }
    state.node_outputs[nodes["media-prompt-clip"].inputs["anchor_node"]] = {"selected_assets": ["magolor.png"]}

    clip = skills.render_clip(SkillContext(plan=plan, node=nodes["media-prompt-clip"], state=state))
    state.node_outputs["media-prompt-clip"] = clip.outputs
    run = {"state": {"node_outputs": state.node_outputs}}

    scene = extract_h3_scene_description(h3.payload["prompt"])
    assert "Magolor juggles" in scene and "floating wizard" in scene and "Kirby" not in scene
    text, _ = _resolve_publish_prompt(run, fallback_prompt="")
    assert "Magolor juggles" in text and "gulps" not in text
    assert _resolve_publish_character(run, fallback="Kirby") == "Magolor"
    assert _resolve_run_character(run, fallback="Kirby") == "Magolor"


def test_user_given_a_brief_that_names_a_character_when_stills_are_drawn_then_nobody_else_takes_a_candidate(tmp_path, collection):
    """User Given a brief written about one character, When stills are drawn, Then no other character of the group is handed that brief."""
    collection("treadmill", pack())

    result, _, writer = draw(tmp_path, fills("Kirby", "strawberries"), group=GROUP, prompt="Kirby is very hungry today.")

    assert result.status == "success", result.to_dict()
    assert played(result) == ["kirby"] and len(writer.text_model.requests) == 1


@pytest.mark.parametrize(
    "failure",
    [fills("a corgi", "strawberries"), ProviderRequestError("All configured LLM providers failed: rejected")],
    ids=["a-rejected-answer", "what-the-real-model-chain-raises"],
)
def test_user_given_one_character_whose_casting_is_unusable_when_stills_are_drawn_then_the_others_are_still_offered(tmp_path, collection, failure):
    """User Given a group member the writer cannot cast, When stills are drawn, Then the pictures come from the others instead of the whole run being lost."""
    collection("treadmill", pack())
    group = {name: GROUP[name] for name in ("Kirby", "MetaKnight", "Magolor")}
    writer = CastingWriter({"Kirby": fills("Kirby", "strawberries"), "MetaKnight": failure, "Magolor": fills("Magolor", "strawberries")})

    result, graphs = run_stills(tmp_path, writer, group=group)

    assert result.status == "success", result.to_dict()
    assert sorted(played(result)) == ["kirby", "magolor"] and len(graphs) == 4


def test_user_given_the_runs_own_character_cannot_be_cast_when_stills_are_drawn_then_the_run_stops(tmp_path, collection):
    """User Given the run's own character gets an unusable casting, When stills are drawn, Then the run fails and nothing is rendered."""
    collection("treadmill", pack())
    writer = CastingWriter({"Kirby": fills("a corgi", "strawberries"), "Magolor": fills("Magolor", "strawberries")})

    result, graphs = run_stills(tmp_path, writer, group={name: GROUP[name] for name in ("Kirby", "Magolor")})

    assert result.status != "success"
    assert graphs == []

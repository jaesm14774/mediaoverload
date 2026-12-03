from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.serial_ledger import SERIES_MAX_EPISODES
from provider_fakes import ScriptedLLMManager


def _idea_request(**overrides) -> str:
    """Run the public idea generator against a scripted provider and return the prompt it sent."""
    manager = ScriptedLLMManager(
        [{"topic": "會唱歌的洞穴", "premise": "Kirby follows a hum into a cave and finds a glowing shell."}]
    )
    arguments = dict(
        character="Kirby",
        automation_mode="continue",
        story_context="Kirby wonders where the star candy comes from.",
        episode_number=2,
    )
    arguments.update(overrides)
    idea = LLMPromptEngine(mode="llm", manager=manager).generate_serial_episode_idea(**arguments)
    assert idea["topic"]
    return "\n".join(
        str(message["content"])
        for message in manager.text_model.requests[0]["messages"]
    )


def test_user_given_a_new_series_when_its_first_episode_is_ideated_then_it_is_only_the_opening_and_leaves_the_series_question_open():
    """User Given an approved series story When episode 1 is ideated Then the writer is asked for an opening beat that never finishes the series goal, so episode 2 still has something to pursue."""
    prompt = _idea_request(automation_mode="new")

    assert "開場" in prompt or "opening" in prompt.casefold()
    assert "do not complete" in prompt.casefold()
    assert "hook" in prompt.casefold()


def test_user_given_a_ledger_and_recap_when_the_next_idea_is_requested_then_it_must_grow_from_the_last_hook_and_advance_an_open_thread():
    """User Given the recap of aired episodes and the open threads When the next episode is ideated Then the prompt shows both and asks the writer to start from the goal the last episode handed on, advance an open thread and change one visible state, instead of inventing an unrelated errand."""
    prompt = _idea_request(
        recap_text="第 1 集《信》：Kirby 撿到一封沒有地址的信｜交給下一集：追著星形印記去郵局",
        ledger_text="目前開放中的線索：\n- T1 主線｜這封信到底是寫給誰的（第 1 集埋下，第 1 集最後被碰到）",
        roster_text="- 小明：戴草帽的青年",
    )

    assert "追著星形印記去郵局" in prompt
    assert "這封信到底是寫給誰的" in prompt
    assert "小明" in prompt
    assert "goal the last episode handed on" in prompt.casefold()
    assert "open thread" in prompt.casefold()
    assert "visible state" in prompt.casefold()
    assert "different place" not in prompt.casefold()


def test_user_given_a_continuing_series_when_an_idea_is_requested_then_the_episode_ends_on_a_hook_and_never_wraps_up_the_series():
    """User Given a continuing series When the next idea is requested Then the writer must end on an unanswered hook and must not conclude the series."""
    prompt = _idea_request()

    assert "hook" in prompt.casefold()
    assert "not conclude" in prompt.casefold() or "do not finish" in prompt.casefold()


def test_user_given_the_final_episode_of_a_series_when_an_idea_is_requested_then_it_closes_the_story_instead_of_hooking_another_episode():
    """User Given a series that has reached its last allowed episode When the idea is requested Then the writer is asked to close the story and the prompt no longer asks for a hook toward a next episode."""
    final_prompt = _idea_request(episode_number=SERIES_MAX_EPISODES).casefold()
    middle_prompt = _idea_request(episode_number=2).casefold()

    assert "closing hook" in middle_prompt
    assert "closing hook" not in final_prompt


def test_user_given_a_writer_that_numbers_its_own_episode_when_the_idea_is_validated_then_the_topic_is_refused_because_the_program_owns_the_numbering():
    """User Given an episode idea whose topic carries an episode number When it is validated Then it is refused, since a wrong number (episode 7 written at episode 2) misleads every later writer who reads the recap; a topic without a number passes."""
    import pytest

    from agentic.runtime.prompt_tasks.serial_episodes import validate_serial_episode_idea

    premise = "Kirby chases a lantern across the square."
    assert validate_serial_episode_idea({"topic": "找回那盞燈", "premise": premise})["topic"] == "找回那盞燈"
    for numbered in ("第 7 集：找回那盞燈", "找回那盞燈｜《燈》第7集", "找回那盞燈 第三集"):
        with pytest.raises(ValueError):
            validate_serial_episode_idea({"topic": numbered, "premise": premise})


def test_user_given_a_protagonist_and_story_when_recurring_characters_are_proposed_then_the_validated_list_comes_back():
    """User Given an approved story and protagonist card When the writer proposes recurring characters Then the public engine returns the validated characters, at most two."""
    manager = ScriptedLLMManager(
        [{"companions": [{"name": "小明", "appearance": "戴草帽的青年"}]}]
    )

    companions = LLMPromptEngine(mode="llm", manager=manager).propose_serial_companions(
        story="常駐角色：小明。\n第 1 集：Kirby 跟著小明找星星糖",
        character_card="Kirby is a round pink creature.",
        protagonist_name="Kirby",
    )

    assert companions == [{"name": "小明", "appearance": "戴草帽的青年"}]


def test_user_given_any_protagonist_when_an_episode_is_ideated_then_the_writer_is_not_told_the_story_is_an_animation():
    """User Given a protagonist who may be a person, an object or a creature When an episode is ideated Then the prompt asks for a short visual story without naming a drawn-animation medium."""
    prompt = _idea_request(character="一位年邁的茶館老闆")

    assert "一位年邁的茶館老闆" in prompt
    assert "animated" not in prompt.casefold()

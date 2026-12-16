

def test_user_given_a_writer_that_numbers_its_own_episode_when_the_idea_is_validated_then_the_topic_is_refused_because_the_program_owns_the_numbering():
    """User Given an episode idea whose topic carries an episode number When it is validated Then it is refused, since a wrong number (episode 7 written at episode 2) misleads every later writer who reads the recap; a topic without a number passes."""
    import pytest

    from agentic.runtime.prompt_tasks.serial_episodes import validate_serial_episode_idea

    premise = "Kirby chases a lantern across the square."
    assert validate_serial_episode_idea({"topic": "找回那盞燈", "premise": premise})["topic"] == "找回那盞燈"
    for numbered in ("第 7 集：找回那盞燈", "找回那盞燈｜《燈》第7集", "找回那盞燈 第三集"):
        with pytest.raises(ValueError):
            validate_serial_episode_idea({"topic": numbered, "premise": premise})

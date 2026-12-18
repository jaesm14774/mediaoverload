"""Keyframe prompt formatting keeps the story writer's long notes whole."""
from agentic.storyboard import format_native_h3_keyframe_prompt


def test_user_given_a_long_news_trace_when_the_opening_keyframe_is_formatted_then_the_image_prompt_keeps_every_word():
    """User Given a story writer whose visual thesis, integration and fictional boundary each run past a few hundred characters, When the opening keyframe prompt is built, Then the image model receives each of them whole instead of a sentence cut off mid-word."""
    thesis = (
        "The station's two merged timetables become one long paper ribbon that unrolls across the platform, "
        "its printed departure columns sliding into a single shared list while the waiting train's headlamp "
        "brightens in step with each newly aligned row, so the merge reads as one continuous physical motion "
        "that ends with the combined list pinned beside the open carriage door and Magolor's mittens steadying it"
    )
    integration = (
        "Magolor floats beside the unrolling ribbon and smooths each fold flat with both cream mittens, so the "
        "character is the hands that help the merged list lie straight while the train keeps its own schedule, "
        "never pressing a control or deciding the departure time that the station itself has already set"
    )
    boundary = (
        "The ribbon is a fictional picture of the merged timetable; the station staff, the passengers, the exact "
        "times and the train operator named in the article stay out of the picture, and nothing suggests Magolor "
        "caused the merge or changed any departure that the source reports as already decided by the station"
    )
    assert all(len(text) > 280 for text in (integration, boundary)) and len(thesis) > 360
    action = "Magolor smooths the unrolling paper ribbon beside the waiting train"
    story = {
        "character": "Magolor",
        "world": {"setting": "the train station platform", "visual_language": "hand-painted illustration"},
        "news_trace": {"visual_translation": thesis, "integration": integration, "source_limit": boundary},
        "native_shots": [{"action": action, "state_change": action, "camera": "a wide locked view"}],
    }

    prompt = format_native_h3_keyframe_prompt(story, style="hand-painted illustration", frame="opening")

    for text in (thesis, integration, boundary):
        assert text in prompt



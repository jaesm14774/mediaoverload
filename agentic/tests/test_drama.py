from __future__ import annotations

import unittest
from dataclasses import replace

from agentic.runtime.drama import (
    ContinuityContract,
    DialogueCue,
    DramaPlan,
    DramaPlanError,
    DramaScene,
    SfxCue,
    compile_drama_plan,
)


def build_scene(
    scene_id: str,
    *,
    source: str | None = "/tmp/scene.mp4",
    transition: str = "cut",
    duration: float = 2.0,
) -> DramaScene:
    return DramaScene(
        scene_id=scene_id,
        beat="HOOK" if scene_id == "S01" else "PAYOFF",
        duration_seconds=duration,
        objective="protect the prop",
        start_state="the hero is reaching for the prop",
        action_beats=("the prop moves", "the hero reacts"),
        end_state="the hero holds the prop safely",
        next_hook="the next beat raises the consequence",
        cause="the prop slips",
        effect="the hero changes position",
        character_ids=("hero",),
        prop_ids=("prop",),
        location="kitchen",
        selected_source_path=source,
        motion="none",
        transition_to_next=transition,
        transition_duration_seconds=0.2,
        dialogue=(DialogueCue("hero", "I have it", start_seconds=0.3, duration_seconds=0.6),),
        sfx=(SfxCue("impact", start_seconds=1.1, duration_seconds=0.25),),
        continuity=ContinuityContract(
            character_ids=("hero",),
            prop_ids=("prop",),
            location="kitchen",
            style_anchor="warm pastel 2D",
        ),
    )


def build_plan(*scenes: DramaScene) -> DramaPlan:
    return DramaPlan(
        plan_id="episode-001",
        title="The runaway prop",
        premise="A small mistake creates a physical comedy payoff.",
        objective="recover the prop and end in a readable loop",
        scenes=tuple(scenes),
        character_ids=("hero",),
        prop_ids=("prop",),
        style="warm pastel 2D",
        output_width=576,
        output_height=1024,
        fps=24,
        target_duration_seconds=4.0,
        variant_seed=7,
    )


class DramaPlanTests(unittest.TestCase):
    def test_round_trip_preserves_story_contract_and_cues(self) -> None:
        plan = build_plan(build_scene("S01"), build_scene("S02"))
        restored = DramaPlan.from_dict(plan.to_dict())

        self.assertEqual(restored, plan)
        self.assertEqual(restored.scenes[0].dialogue[0].text, "I have it")
        self.assertEqual(restored.scenes[0].sfx[0].name, "impact")

    def test_user_given_a_valid_hard_cut_plan_when_compiled_then_every_scene_becomes_a_clip(self) -> None:
        """User Given a valid two-scene hard-cut plan whose first cut has zero transition time When it is compiled Then each scene becomes one clip with no transitions."""
        first = replace(build_scene("S01"), transition_duration_seconds=0.0)
        compiled = compile_drama_plan(build_plan(first, build_scene("S02")))

        self.assertEqual(len(compiled.clips), 2)
        self.assertEqual(compiled.transitions, ())

    def test_requires_selected_asset_only_for_compilation(self) -> None:
        plan = build_plan(build_scene("S01", source=None))

        plan.validate()
        with self.assertRaisesRegex(DramaPlanError, "selected_source_path"):
            compile_drama_plan(plan)

    def test_rejects_mixed_transition_families(self) -> None:
        plan = build_plan(
            build_scene("S01", transition="cut"),
            build_scene("S02", transition="fadeblack"),
            build_scene("S03"),
        )

        with self.assertRaisesRegex(DramaPlanError, "mixed hard cuts"):
            plan.validate()

    def test_rejects_unknown_character_and_missing_story_state(self) -> None:
        unknown_character = build_scene("S01")
        unknown_character = replace(unknown_character, character_ids=("villain",))
        with self.assertRaisesRegex(DramaPlanError, "unknown character"):
            build_plan(unknown_character).validate()

        incomplete = build_scene("S01")
        incomplete = DramaScene(
            scene_id=incomplete.scene_id,
            beat=incomplete.beat,
            duration_seconds=incomplete.duration_seconds,
            objective=incomplete.objective,
            start_state="",
            action_beats=incomplete.action_beats,
            end_state=incomplete.end_state,
            next_hook=incomplete.next_hook,
            cause=incomplete.cause,
            effect=incomplete.effect,
            character_ids=incomplete.character_ids,
            prop_ids=incomplete.prop_ids,
        )
        with self.assertRaisesRegex(DramaPlanError, "scene.start_state"):
            build_plan(incomplete).validate()

    def test_user_given_drama_metadata_cannot_be_encoded_as_json_when_validating_then_a_contract_error_is_returned(self) -> None:
        """User Given plan metadata contains a runtime-only object When validating the plan Then validation reports that metadata must be JSON serializable."""
        plan = replace(build_plan(build_scene("S01")), metadata={"unsupported": object()})

        with self.assertRaisesRegex(DramaPlanError, "metadata must be JSON serializable"):
            plan.validate()

    def test_audio_cues_accept_audio_files_and_reject_media_files(self) -> None:
        scene = build_scene("S01")
        scene = replace(
            scene,
            dialogue=(replace(scene.dialogue[0], audio_path="/tmp/dialogue.mp3"),),
            sfx=(replace(scene.sfx[0], audio_path="/tmp/impact.wav"),),
        )
        build_plan(scene).validate()

        invalid = replace(scene.dialogue[0], audio_path="/tmp/dialogue.png")
        with self.assertRaisesRegex(DramaPlanError, "dialogue.audio_path"):
            build_plan(replace(scene, dialogue=(invalid,))).validate()


if __name__ == "__main__":
    unittest.main()

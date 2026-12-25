from __future__ import annotations

from datetime import date
from typing import Any, Callable
from agentic.runtime.contracts import GoalRequest
from agentic.runtime.prompt_requests import GenerationRoutingRequest
from agentic.runtime.observability import RunRecorder
from agentic.runtime.llm_client import PromptClient
from agentic.runtime.prompt_tasks import (
    routing,
    native_h3,
    scenes,
    graphics,
    grand_scene,
    masterwork,
    story_cards,
    publishing,
    serial_episodes,
)


class LLMPromptEngine:
    """The application task API; writers share one client and own their contracts."""

    def __init__(
        self,
        mode: str = "auto",
        manager: Any | None = None,
        recorder: RunRecorder | None = None,
        *,
        manager_factory: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.client = PromptClient(
            mode=mode,
            manager=manager,
            recorder=recorder,
            manager_factory=manager_factory,
        )
        self.recorder = recorder

    def backend_info(self) -> dict[str, Any]:
        return self.client.backend_info()

    def route_generation_strategy(
        self,
        request: GenerationRoutingRequest,
    ) -> dict[str, Any]:
        return routing.route_generation_strategy(self.client, request)

    def generate_native_h3_storyboard(
        self,
        *,
        character: str,
        subject_context: dict[str, Any] | None = None,
        style: str,
        duration_seconds: int,
        base_storyboard: dict[str, Any],
        news_context: dict[str, Any],
        creative_brief: str = "",
        arc_guidance: str = "",
        reference_analysis: dict[str, Any] | None = None,
        replayable_loop: bool = False,
    ) -> dict[str, Any]:
        return native_h3.generate_native_h3_storyboard(
            self.client,
            character=character,
            subject_context=subject_context,
            style=style,
            duration_seconds=duration_seconds,
            base_storyboard=base_storyboard,
            news_context=news_context,
            creative_brief=creative_brief,
            arc_guidance=arc_guidance,
            reference_analysis=reference_analysis,
            replayable_loop=replayable_loop,
        )

    def generate_autonomous_scene_prompt(
        self,
        *,
        character: str,
        style: str,
        media_type: str,
        subject_context: dict[str, Any] | None = None,
        news_context: dict[str, Any] | None = None,
        news_grounding_required: bool = False,
    ) -> dict[str, Any]:
        return scenes.generate_autonomous_scene_prompt(
            self.client,
            character=character,
            style=style,
            media_type=media_type,
            subject_context=subject_context,
            news_context=news_context,
            news_grounding_required=news_grounding_required,
        )

    def expand_goal(
        self,
        goal: GoalRequest,
        selected_style: str,
        idea_variants: list[dict[str, Any]],
        reference_analysis: dict[str, Any] | None = None,
        prompt_variant_count: int = 6,
    ) -> dict[str, Any]:
        return scenes.expand_goal(
            self.client,
            goal,
            selected_style,
            idea_variants,
            reference_analysis,
            prompt_variant_count,
        )

    def expand_image_prompt_variants(
        self,
        goal: GoalRequest,
        base_prompt: str,
        variant_count: int,
        *,
        prompt_role: str = "opening frame",
        related_motion_prompt: str = "",
        review_guidance: str = "",
    ) -> dict[str, Any]:
        return scenes.expand_image_prompt_variants(
            self.client,
            goal,
            base_prompt,
            variant_count,
            prompt_role=prompt_role,
            related_motion_prompt=related_motion_prompt,
            review_guidance=review_guidance,
        )

    def compose_prompt(
        self,
        goal: GoalRequest,
        prompt: str,
        style: str,
        prefix: str = "",
        suffix: str = "",
        negative_prompt: str = "",
    ) -> dict[str, Any]:
        return scenes.compose_prompt(
            self.client, goal, prompt, style, prefix, suffix, negative_prompt
        )

    def segment_story(
        self,
        goal: GoalRequest,
        creative_brief: str,
        segment_count: int,
        tone: str,
        reference_analysis: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return scenes.segment_story(
            self.client,
            goal,
            creative_brief,
            segment_count,
            tone,
            reference_analysis,
        )

    def prepare_segment(
        self,
        goal: GoalRequest,
        segment: dict[str, Any],
        negative_prompt: str,
        previous_segment: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return scenes.prepare_segment(
            self.client, goal, segment, negative_prompt, previous_segment
        )

    def prepare_h3_segment(
        self,
        goal: GoalRequest,
        segment: dict[str, Any],
        *,
        draft_prompt: str,
        overall_soundscape: str,
        non_diegetic_music: str,
        duration_seconds: float,
        image_references: list[dict[str, str]],
    ) -> dict[str, Any]:
        return scenes.prepare_h3_segment(
            self.client,
            goal,
            segment,
            draft_prompt=draft_prompt,
            overall_soundscape=overall_soundscape,
            non_diegetic_music=non_diegetic_music,
            duration_seconds=duration_seconds,
            image_references=image_references,
        )

    def refine_prompt_from_review(
        self,
        goal: GoalRequest,
        original_prompt: str,
        review_notes: str,
        media_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        return scenes.refine_prompt_from_review(
            self.client, goal, original_prompt, review_notes, media_paths
        )

    def sticker_expressions(
        self, goal: GoalRequest, prompt: str, character: str, expression_count: int
    ) -> dict[str, Any]:
        return graphics.sticker_expressions(
            self.client, goal, prompt, character, expression_count
        )

    def build_sticker_prompt_set(
        self, goal: GoalRequest, expressions: list[str], subject: str
    ) -> dict[str, Any]:
        return graphics.build_sticker_prompt_set(goal, expressions, subject)

    def build_sticker_motion_prompt(
        self,
        goal: GoalRequest,
        base_prompt: str,
        character: str,
        selected_expression: str = "",
    ) -> dict[str, Any]:
        return graphics.build_sticker_motion_prompt(
            self.client, goal, base_prompt, character, selected_expression
        )

    def build_motion_graphics_plan(
        self,
        goal: GoalRequest,
        *,
        duration_seconds: float,
        fps: float,
    ) -> dict[str, Any]:
        return graphics.build_motion_graphics_plan(
            self.client, goal, duration_seconds=duration_seconds, fps=fps
        )

    def review_motion_graphics_plan(
        self,
        goal: GoalRequest,
        *,
        plan: dict[str, Any],
        contact_sheet_path: str,
        round_number: int,
    ) -> dict[str, Any]:
        return graphics.review_motion_graphics_plan(
            self.client,
            goal,
            plan=plan,
            contact_sheet_path=contact_sheet_path,
            round_number=round_number,
        )

    def build_series_template(
        self, goal: GoalRequest, members: list[dict[str, Any]]
    ) -> dict[str, Any]:
        return graphics.build_series_template(self.client, goal, members)

    def build_grand_scene(self, goal: GoalRequest, take_count: int, *, today: date) -> dict[str, Any]:
        return grand_scene.build_grand_scene(self.client, goal, take_count, today)

    def build_masterwork(self, goal: GoalRequest, take_count: int) -> dict[str, Any]:
        return masterwork.build_masterwork(self.client, goal, take_count)

    def build_story_card(self, goal: GoalRequest) -> dict[str, Any]:
        return story_cards.build_story_card(self.client, goal)

    def prepare_publish_caption(
        self,
        goal: GoalRequest,
        prefix: str,
        hashtags: list[str],
        platforms: list[str],
        media_paths: list[str] | None = None,
        review_notes: str = "",
        visual_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        return publishing.prepare_publish_caption(
            self.client,
            goal,
            prefix,
            hashtags,
            platforms,
            media_paths,
            review_notes,
            visual_paths,
        )

    def generate_serial_episode_idea(
        self,
        *,
        character: str,
        automation_mode: str,
        story_context: str = "",
        recap_text: str = "",
        ledger_text: str = "",
        roster_text: str = "",
        episode_number: int,
    ) -> dict[str, Any]:
        return serial_episodes.generate_serial_episode_idea(
            self.client,
            character=character,
            automation_mode=automation_mode,
            story_context=story_context,
            recap_text=recap_text,
            ledger_text=ledger_text,
            roster_text=roster_text,
            episode_number=episode_number,
        )

    def propose_serial_companions(
        self,
        *,
        story: str,
        character_card: str,
        protagonist_name: str,
    ) -> list[dict[str, str]]:
        return serial_episodes.propose_serial_companions(
            self.client,
            story=story,
            character_card=character_card,
            protagonist_name=protagonist_name,
        )

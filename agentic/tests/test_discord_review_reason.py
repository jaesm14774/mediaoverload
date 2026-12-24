"""The reviewer can say why a serial draft or clip is refused, in the same step as refusing it."""

import asyncio
from types import SimpleNamespace

import pytest

from agentic.tools.discord_review_view import create_discord_review_view


class DiscordInteraction:
    """Discord's side of a button press: it opens the form it is sent and the reviewer submits it or closes it."""

    def __init__(self, typed: str | None) -> None:
        self.user = SimpleNamespace(id=7)
        self.typed = typed
        self.response = self

    async def defer(self) -> None:
        return None

    async def send_modal(self, modal) -> None:
        if self.typed is None:
            return
        for item in modal.children:
            item._value = self.typed
        await modal.on_submit(DiscordInteraction(None))
        modal.stop()


def _press(label: str, typed: str | None, monkeypatch) -> object:
    monkeypatch.setenv("discord_review_allowed_user_ids", "7")

    async def press():
        view = create_discord_review_view(
            [], "clip", 60, allow_asset_selection=False, allow_regenerate=True, allow_series_discard=True, ask_reason=True
        )
        button = next(item for item in view.children if getattr(item, "label", "") == label)
        await button.callback(DiscordInteraction(typed))
        return view

    return asyncio.run(press())


@pytest.mark.parametrize(
    ("label", "decision"), [("Reject", "reject"), ("重新生成", "regenerate"), ("廢棄系列", "reject")]
)
def test_user_given_a_serial_review_when_the_reviewer_refuses_it_and_types_a_reason_then_the_decision_carries_the_reason(
    label, decision, monkeypatch
):
    """User Given a serial review When the reviewer refuses it, asks for it again or discards the series and types why Then the decision comes back with that reason."""
    view = _press(label, "動作太小", monkeypatch)

    assert (view.result, view.review_notes) == (decision, "動作太小")


def test_user_given_the_reason_form_when_the_reviewer_leaves_it_empty_then_the_decision_still_counts(monkeypatch):
    """User Given the reason form When the reviewer submits it empty Then the clip is still rejected, because a reason is optional."""
    view = _press("Reject", "", monkeypatch)

    assert (view.result, view.review_notes) == ("reject", "")


def test_user_given_the_reason_form_when_the_reviewer_closes_it_then_nothing_is_decided(monkeypatch):
    """User Given the reason form opened by mistake When the reviewer closes it Then the review is still open."""
    view = _press("Reject", None, monkeypatch)

    assert view.result is None

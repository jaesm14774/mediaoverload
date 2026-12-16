"""User scenarios for running two arms (free models vs Claude) on the same article and picks."""
from __future__ import annotations


import pytest

import run_media_interface
from agentic.tools.context_services import NewsContextService


class Boundary:
    def __init__(self):
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        return {"status": "success", "run_id": f"run-{len(self.requests)}"}


def test_user_given_a_routing_seed_when_run_twice_then_both_runs_make_the_same_random_picks(capsys):
    """User Given the same --routing-seed When two runs start Then their routing randomness is identical."""
    first, second = Boundary(), Boundary()
    argv = ["--character", "kirby", "--routing-seed", "7"]
    run_media_interface.main(argv, workflow_runner=first)
    run_media_interface.main(argv, workflow_runner=second)
    picks = [[request.generation.rng.random() for _ in range(5)] for request in (first.requests[0], second.requests[0])]
    assert picks[0] == picks[1]


@pytest.mark.integration
def test_user_given_a_news_url_when_run_then_that_exact_article_drives_the_run(capsys):
    """User Given an article stored in the news database When --news-url names it Then the run is news-driven with that article's full text."""
    service = NewsContextService()
    if not service.is_configured():
        pytest.skip("news database is not configured")
    picked = service.select_news()
    assert picked is not None
    workflow = Boundary()
    run_media_interface.main(
        ["--character", "kirby", "--generation-type", "story_card", "--news-url", picked.url],
        workflow_runner=workflow,
    )
    generation = workflow.requests[0].generation
    assert generation.news_driven
    assert generation.news_context["url"] == picked.url
    assert generation.news_context["content"]

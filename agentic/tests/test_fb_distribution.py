"""Facebook distribution, voice check, deal gates and the daily Reel rule.

Links are opened against a real local HTTP server; publishing to Facebook itself is an
external boundary that these tests do not reach (the CLI is exercised through `plan`).
"""

import subprocess
import sys
import threading
from datetime import date, datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image

from agentic.runtime.daily_reel import ReelSegment, check_reel, reel_due
from agentic.runtime.deal_gates import Deal, LinkCheck, check_deal, mark_expired, open_links, stamp_verified
from agentic.runtime.group_distribution import (
    PROFILE,
    DistributionError,
    GroupPost,
    GroupTarget,
    compose_caption,
    load_group_targets,
    plan_distribution,
)
from agentic.runtime.voice_refine import (
    CRITIQUE_CHECKLIST,
    VoiceStyle,
    critique_messages,
    draft_messages,
    final_check,
    load_voice_style,
)
from agentic.tools.prompt_card import render_prompt_card

REPO = Path(__file__).resolve().parents[2]
TAIPEI = timezone(timedelta(hours=8))
START = datetime(2026, 12, 13, 9, 0, tzinfo=TAIPEI)

GROUPS = [
    GroupTarget("111111111", "提示詞社團", frozenset({"prompt"})),
    GroupTarget("222222222", "生圖社團", frozenset({"prompt", "news"})),
    GroupTarget("333333333", "思辨社團", frozenset({"counterintuitive"}), enabled=False, disabled_reason="30 天 0 互動"),
]
POST = GroupPost(
    line="prompt",
    hook="被抓包的不是爸爸，是他藏了三年的小鴨",
    body="換兩個詞就能做出人贓俱獲的記者會。",
    hashtags="#AI繪圖",
    openings={"111111111": "家裡誰最會囤東西？讓他上記者會", "222222222": "四組範例都附上的搞笑記者會模板"},
)


def test_user_posts_to_profile_first_then_groups_hours_apart_with_their_own_openings():
    # Given a prompt post with an opening per group
    # When it is planned
    plan = plan_distribution(POST, GROUPS, start=START, spacing=timedelta(hours=3))
    # Then the profile goes first and each group later, with distinct words
    assert plan.posts[0].target == PROFILE
    assert plan.posts[0].publish_at == START
    times = [item.publish_at for item in plan.posts]
    assert all(later - earlier >= timedelta(hours=3) for earlier, later in zip(times, times[1:]))
    captions = [item.caption.split("\n", 1)[0] for item in plan.posts]
    assert len(set(captions)) == len(captions)


def test_user_never_posts_to_a_disabled_group_and_sees_why():
    # Given a group switched off for bringing no traffic
    plan = plan_distribution(POST, GROUPS, start=START)
    # Then it gets nothing and the reason is reported
    assert "333333333" not in {item.target for item in plan.posts}
    assert ("思辨社團", "30 天 0 互動") in plan.skipped


def test_user_cannot_post_the_same_words_to_a_group_without_a_new_opening():
    # Given a group with no opening of its own, or one that copies the hook
    missing = GroupPost(POST.line, POST.hook, POST.body, openings={"111111111": "另一個開頭"})
    copied = GroupPost(POST.line, POST.hook, POST.body, openings={"111111111": POST.hook, "222222222": "新的開頭"})
    # When planned, Then the plan is refused
    for post in (missing, copied):
        with pytest.raises(DistributionError):
            plan_distribution(post, GROUPS, start=START)


def test_user_posts_to_each_group_at_most_once_a_day():
    # Given a group posted to two hours before the planned start
    last = {"111111111": START - timedelta(hours=2)}
    # When planned
    plan = plan_distribution(POST, GROUPS, start=START, last_posted=last)
    slot = next(item for item in plan.posts if item.target == "111111111")
    # Then its next post waits a full day from the last one
    assert slot.publish_at >= last["111111111"] + timedelta(days=1)


def test_user_caption_opens_in_chinese_and_keeps_the_english_prompt_out():
    # Given an English opening, or a caption that is mostly an English prompt
    # Then the caption is refused
    with pytest.raises(DistributionError):
        compose_caption("Caught. Zero regrets.", "中文說明")
    with pytest.raises(DistributionError):
        compose_caption("被抓包了", "Funny bright photo of a home-made police evidence press conference " * 3)


def test_user_finds_the_english_prompt_on_the_last_image(tmp_path):
    # When the prompt card is rendered
    card = render_prompt_card("Funny bright photo of a home-made press conference, no text.", tmp_path / "card.png")
    # Then it is a portrait image ready to append to the carousel
    with Image.open(card) as image:
        assert image.width < image.height


def test_user_group_file_needs_a_reason_to_switch_a_group_off(tmp_path):
    good = tmp_path / "groups.yaml"
    good.write_text(
        'facebook_groups:\n  - id: "123456789"\n    name: A\n    lines: [prompt]\n'
        '  - id: "987654321"\n    name: B\n    lines: [news]\n    enabled: false\n    disabled_reason: 沒流量\n',
        encoding="utf-8",
    )
    assert [target.enabled for target in load_group_targets(good)] == [True, False]
    bad = tmp_path / "bad.yaml"
    bad.write_text('facebook_groups:\n  - id: "123456789"\n    name: A\n    lines: [prompt]\n    enabled: false\n', encoding="utf-8")
    with pytest.raises(DistributionError):
        load_group_targets(bad)
    # The committed example loads as written
    assert load_group_targets(REPO / "configs/social_media/facebook_groups.yaml.example")


STYLE = VoiceStyle(voice="工程師朋友的口吻", banned_phrases=("震驚",), hook_max_chars=40, min_note_chars=8)


def test_user_post_needs_his_own_view_before_it_can_go_out():
    # Given an AI draft with no personal note
    draft = "被抓包的不是爸爸\n換兩個詞就能做出記者會。"
    # Then the final check stops it
    assert final_check(draft, "", STYLE)
    # And with his note in the post it passes
    note = "我覺得最適合拿來做生日卡"
    assert final_check(f"{draft}\n{note}", note, STYLE) == []


def test_user_post_is_stopped_for_clichés_and_long_hooks():
    note = "我覺得最適合拿來做生日卡"
    problems = final_check("震驚！" + "很長的開頭" * 10 + f"\n{note}", note, STYLE)
    assert any("震驚" in problem for problem in problems)
    assert any("第一行" in problem for problem in problems)


def test_user_refining_asks_for_several_drafts_and_a_checklist_critique():
    drafts = draft_messages("免費試用", "48% 的人忘記取消", STYLE, drafts=3)
    assert "3 個" in drafts[-1]["content"]
    critique = critique_messages(["版本甲", "版本乙"], STYLE)[-1]["content"]
    assert all(item in critique for item in CRITIQUE_CHECKLIST)
    assert "【我的看法】" in critique
    assert load_voice_style(REPO / "configs/voice/style.yaml").banned_phrases


class _Site(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path == "/gone":
            self.send_response(404)
            self.end_headers()
            return
        if self.path == "/away":
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.2:1/elsewhere")
            self.end_headers()
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args):
        pass


@pytest.fixture()
def site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def _deal(**changes):
    values = dict(
        name="影片 API 五折",
        official_domains=("vendor.example",),
        source_url="https://vendor.example/pricing",
        links=("https://vendor.example/claim",),
        list_price=100.0,
        deal_price=50.0,
        expires_at=START + timedelta(days=3),
    )
    values.update(changes)
    return Deal(**values)


def _alive(deal):
    return {url: LinkCheck(url, 200, url) for url in (deal.source_url, *deal.links)}


def test_user_only_posts_a_deal_that_passes_every_gate():
    deal = _deal()
    result = check_deal(deal, _alive(deal), now=START)
    assert result.passed
    assert "已逐一打開連結驗證" in stamp_verified("影片 API 五折", result)


@pytest.mark.parametrize(
    "deal",
    [
        _deal(source_url="https://reposter.example/deal"),  # not the official page
        _deal(deal_price=80.0),  # only 20% off
        _deal(expires_at=START - timedelta(hours=1)),  # already over
    ],
)
def test_user_never_posts_a_deal_that_fails_a_gate(deal):
    result = check_deal(deal, _alive(deal), now=START)
    assert not result.passed
    with pytest.raises(ValueError):
        stamp_verified("x", result)


def test_user_never_posts_a_deal_with_a_link_nobody_opened():
    deal = _deal()
    checks = _alive(deal)
    checks.pop(deal.links[0])
    assert not check_deal(deal, checks, now=START).passed


def test_user_links_are_opened_for_real(site):
    checks = open_links([f"{site}/ok", f"{site}/gone", f"{site}/away"], timeout=3)
    assert checks[f"{site}/ok"].status == 200
    assert checks[f"{site}/gone"].status == 404
    deal = _deal(
        official_domains=("127.0.0.1",),
        source_url=f"{site}/ok",
        links=(f"{site}/gone",),
    )
    # The source must also be https, so a local http page never passes as official
    assert not check_deal(deal, checks, now=START).passed


def test_user_sees_an_expired_deal_marked_once():
    assert mark_expired(mark_expired("五折")) == "【已過期】五折"


def test_user_reel_opens_on_its_conclusion_and_runs_15_to_30_seconds():
    good = [ReelSegment(0.0, 1.2, "conclusion", "免費試用賭的是你忘記"), ReelSegment(1.2, 20.0, "evidence")]
    assert check_reel(20.0, good) == []
    assert check_reel(9.0, good)  # too short to earn
    assert check_reel(20.0, [ReelSegment(0.0, 3.0, "intro", "大家好")])  # no conclusion up front
    assert reel_due([date(2026, 12, 12)], date(2026, 12, 13))
    assert not reel_due([date(2026, 12, 13)], date(2026, 12, 13))


def test_user_previews_the_schedule_from_the_command_line(tmp_path):
    groups = tmp_path / "groups.yaml"
    groups.write_text((REPO / "configs/social_media/facebook_groups.yaml.example").read_text(encoding="utf-8"), encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/fb_distribute.py"),
            "plan",
            "--post",
            str(REPO / "configs/social_media/posts/example_prompt_post.yaml"),
            "--groups",
            str(groups),
            "--state-dir",
            str(tmp_path / "state"),
            "--now",
            "2026-12-13T09:00",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0].endswith(PROFILE)
    assert any(line.startswith("skip  範例社團 C") for line in lines)
    assert "prompt card" in result.stdout

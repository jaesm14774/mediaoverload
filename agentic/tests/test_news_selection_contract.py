"""Public behavior for evidence-backed news event selection."""

import os
import random
from datetime import datetime, timedelta

import pytest

from agentic.app.generation_routing import news_selection_options
from agentic.runtime.news_grounding import is_light_news, names_human_situation, shows_human_interaction
from agentic.runtime.news_selection import (
    select_news_candidate,
    select_random_news_inspiration,
)
from agentic.tools.context_services import NewsContextService


def _news(title, source, created_at, slug, keyword="薔琵颱風"):
    return {
        "title": title,
        "keyword": keyword,
        "source": source,
        "url": f"https://news.example.test/{slug}",
        "created_at": created_at,
    }


def test_user_given_a_rising_taiwan_event_with_distinct_action_angles_when_selecting_then_it_returns_a_traceable_hot_story():
    """User Given recent coverage from multiple publishers describes a Taiwan event and concrete actions When selecting news Then an eligible specific angle is returned with its momentum evidence."""
    now = datetime(2026, 10, 22, 18)
    event_rows = [
        _news(
            "薔琵颱風影響台北交通管制，公路局公布道路措施",
            "Outlet A",
            now,
            "storm-road-controls",
            "薔琵颱風;台北交通",
        ),
        _news(
            "天母萬聖節活動因薔琵颱風延期，主辦單位公告新日期",
            "Outlet B",
            now - timedelta(hours=2),
            "halloween-postponed",
            "薔琵颱風;天母萬聖節",
        ),
        _news(
            "薔琵颱風來襲，台北市公布交通與活動異動",
            "Outlet A",
            now - timedelta(hours=4),
            "taipei-event-changes",
            "薔琵颱風;台北交通",
        ),
    ]
    rows = [
        *event_rows,
        _news(
            "週末電影票價優惠活動開跑",
            "Outlet C",
            now - timedelta(hours=1),
            "movie-discount",
            "週末電影",
        ),
    ]

    decision = select_news_candidate(
        rows, rng=random.Random(0), reference_time=now
    )

    assert decision.reason == "hot_event"
    assert decision.selected in event_rows
    assert decision.selected["url"].startswith("https://")
    assert decision.evidence["news_6h"] >= 2
    assert decision.evidence["publishers_6h"] >= 2
    assert decision.evidence["news_supported"] is True
    assert decision.evidence["rising"] is True


def test_user_given_case_and_punctuation_variants_of_one_taiwan_event_when_selecting_then_they_share_hot_evidence():
    """User Given traceable Taiwanese coverage varies Latin casing and punctuation When selecting news Then the related reports still form one independently supported hot event."""
    now = datetime(2026, 10, 22, 18)
    rows = [
        _news(
            "台北 Typhoon Kirogi：國道因風雨管制，公路局公告替代道路",
            "Outlet A",
            now,
            "normalized-road-controls",
            "Kirogi;Taipei;road-control",
        ),
        _news(
            "花蓮 typhoon-kirogi／Taipei：消防署開放收容中心",
            "Outlet B",
            now - timedelta(hours=2),
            "normalized-shelter",
            "KIROGI;TAIPEI;shelter",
        ),
        _news(
            "台東 TYPHOON KIROGI—Taipei 港區封閉，海巡通知漁船返港",
            "Outlet C",
            now - timedelta(hours=4),
            "normalized-harbor",
            "kirogi;taipei;harbor",
        ),
    ]

    decision = select_news_candidate(
        rows, rng=random.Random(0), reference_time=now
    )

    assert decision.reason == "hot_event"
    assert decision.selected in rows
    assert decision.evidence["news_supported"] is True
    assert decision.evidence["publishers_6h"] >= 2


def test_user_given_many_recent_articles_from_one_publisher_when_selecting_then_one_source_cannot_make_an_event_hot():
    """User Given one publisher repeats a Taiwan event across several recent articles When selecting news Then the event falls back because independent coverage is missing."""
    now = datetime(2026, 10, 22, 18)
    repeated_event = [
        _news(
            "薔琵颱風影響台北交通，公路局公布道路措施",
            "Outlet A",
            now,
            "single-source-roads",
        ),
        _news(
            "薔琵颱風造成台北活動延期，主辦單位公告調整",
            "Outlet A",
            now - timedelta(hours=1),
            "single-source-events",
        ),
        _news(
            "薔琵颱風最新消息：台北交通異動與活動措施",
            "Outlet A",
            now - timedelta(hours=2),
            "single-source-update",
        ),
    ]

    decision = select_news_candidate(
        repeated_event, rng=random.Random(0), reference_time=now
    )

    assert decision.reason == "regular_fallback"
    assert decision.selected in repeated_event
    assert decision.evidence["eligible_event_count"] == 0


def test_user_given_unrelated_events_with_a_shared_generic_keyword_when_selecting_then_they_stay_out_of_the_hot_pool():
    """User Given unrelated stories share only a generic keyword When selecting news Then they do not become one hot event."""
    now = datetime(2026, 10, 22, 18)
    rows = [
        _news("台積電高雄廠擴大投資計畫", "Outlet A", now, "tsmc-investment", "今日焦點"),
        _news("中職金手套名單正式公布", "Outlet B", now - timedelta(hours=1), "cpbl-awards", "今日焦點"),
        _news("國旅連假旅客預訂量增加", "Outlet C", now - timedelta(hours=2), "travel-booking", "今日焦點"),
    ]

    decision = select_news_candidate(
        rows, rng=random.Random(0), reference_time=now
    )

    assert decision.reason == "regular_fallback"
    assert decision.selected in rows
    assert decision.evidence["eligible_event_count"] == 0


def test_user_given_news_without_a_publisher_or_article_url_when_selecting_then_it_is_rejected_as_untraceable():
    """User Given a candidate has no verifiable publisher and article URL When selecting news Then the selector rejects it instead of treating it as evidence."""
    with pytest.raises(ValueError, match="publisher and a traceable URL"):
        select_news_candidate(
            [{"title": "台北活動延期公告", "created_at": datetime(2026, 10, 22, 18)}],
            reference_time=datetime(2026, 10, 22, 18),
        )


def test_user_given_random_story_inspiration_when_selecting_then_it_chooses_uniformly_from_only_usable_traceable_articles():
    """User Given usable, untitled and untraceable recent article rows When choosing a random story seed Then the injected chooser receives only usable, traceable articles and the decision records its pool size."""
    allowed = _news("社區修復老橋讓居民重新通行", "Outlet A", "2026-10-24 09:00:00", "bridge")
    untitled = _news("...", "Outlet B", "2026-10-24 08:00:00", "politics")

    class ChooseLast:
        def __init__(self):
            self.seen = []

        def choice(self, values):
            self.seen = list(values)
            return values[-1]

    chooser = ChooseLast()
    decision = select_random_news_inspiration(
        [allowed, untitled, {"title": "untraceable", "keyword": "x"}],
        rng=chooser,
    )

    assert decision.reason == "random_inspiration"
    assert decision.selected is allowed
    assert chooser.seen == [allowed]
    assert decision.evidence["eligible_article_count"] == 1


def test_user_given_a_story_with_no_coverage_in_the_recent_24_hours_when_selecting_then_yesterday_only_coverage_is_not_hot():
    """User Given an event was covered only 25 to 27 hours ago When selecting news Then yesterday's coverage does not satisfy recent momentum."""
    now = datetime(2026, 10, 22, 18)
    rows = [
        _news("薔琵颱風影響台北交通與活動異動", "Outlet A", now - timedelta(hours=25), "yesterday-a"),
        _news("颱風薔琵台北交通活動調整一覽", "Outlet B", now - timedelta(hours=26), "yesterday-b"),
        _news("薔琵颱風來襲台北交通措施更新", "Outlet C", now - timedelta(hours=27), "yesterday-c"),
        _news("本日股市收盤行情整理", "Outlet D", now, "market-close", "股市收盤"),
    ]

    decision = select_news_candidate(
        rows, rng=random.Random(0), reference_time=now
    )

    assert decision.reason == "regular_fallback"
    assert decision.evidence["eligible_event_count"] == 0


def test_user_given_fresh_multi_board_ptt_coverage_when_selecting_then_community_evidence_can_support_a_hot_event():
    """User Given one traceable Taiwan event story and fresh matching PTT coverage from multiple boards When selecting news Then community volume can support the hot event without independent multi-publisher coverage."""
    now = datetime(2026, 10, 22, 18)
    local_offset = datetime.now().astimezone().utcoffset() or timedelta(0)
    ingested_at = now - local_offset - timedelta(hours=1)
    news = _news(
        "薔琵颱風影響台北交通，公路局公布道路措施",
        "Outlet A",
        now,
        "storm-road-controls",
        "薔琵颱風;台北交通",
    )
    ptt_rows = [
        {
            "title": title,
            "board": board,
            "created_at": now - timedelta(hours=1),
            "create_time": ingested_at,
            "comment_count": 40,
            "like_count": 12,
            "neutral_count": 2,
            "dislike_count": 1,
        }
        for title, board in (
            ("薔琵颱風台北交通管制討論與道路最新措施", "Gossiping"),
            ("台北薔琵颱風公路局交通公告調整", "Lifeismoney"),
            ("颱風薔琵路況更新，台北公路局公布影響", "Gossiping"),
        )
    ]

    decision = select_news_candidate(
        [news],
        ptt_rows=ptt_rows,
        news_volume={"6h": 10, "24h": 20, "previous_24h": 20},
        rng=random.Random(0),
        reference_time=now,
    )

    assert decision.reason == "hot_event"
    assert decision.selected is news
    assert decision.evidence["ptt_fresh"] is True
    assert decision.evidence["ptt_24h"] >= 3
    assert decision.evidence["ptt_boards_24h"] >= 2
    assert decision.evidence["ptt_supported"] is True
    assert decision.evidence["rising"] is True


# Reads the maintainer's live news store; CI has no such store.
@pytest.mark.integration
def test_user_given_a_configured_news_store_when_selecting_then_selected_article_content_matches_the_stored_article():
    """User Given a configured MySQL news store with traceable articles When the public service selects an article Then its returned content matches that selected article's stored content."""
    service = NewsContextService()
    if not service.is_configured():
        pytest.skip("MySQL news credentials are not configured.")

    selection = service.select_news()
    if selection is None:
        pytest.skip("The configured news store has no eligible article rows.")

    import pymysql

    connection = pymysql.connect(
        host=os.getenv("mysql_host"),
        port=int(os.getenv("mysql_port", "3306")),
        user=os.getenv("mysql_user"),
        password=os.getenv("mysql_password"),
        database=os.getenv("mysql_db_name"),
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT content
                FROM news_ch.news
                WHERE TRIM(article_url) = %s
                  AND TRIM(title) = %s
                  AND TRIM(COALESCE(keyword, '')) = %s
                  AND TRIM(COALESCE(category, '')) = %s
                  AND created_at = %s
                  AND TRIM(COALESCE(source, '')) = %s
                """,
                [
                    selection.url,
                    selection.title,
                    selection.keyword,
                    selection.category,
                    selection.created_at,
                    selection.source,
                ],
            )
            rows = cursor.fetchall()
    finally:
        connection.close()

    assert rows
    assert selection.content in {str(row.get("content") or "") for row in rows}


def test_user_given_related_articles_with_stale_and_invalid_timestamps_when_selecting_then_only_fresh_valid_coverage_counts():
    """User Given related reports include fresh, stale, and malformed timestamps When selecting a hot story Then only valid fresh coverage contributes to momentum evidence."""
    now = datetime(2026, 10, 22, 18)
    fresh_rows = [
        _news("薔琵颱風台北交通管制措施最新公告", "Outlet A", now.isoformat(sep=" "), "fresh-a"),
        _news("薔琵颱風台北交通管制措施更新公告", "Outlet B", (now - timedelta(hours=2)).isoformat(sep=" "), "fresh-b"),
        _news("薔琵颱風台北交通管制措施調整公告", "Outlet C", (now - timedelta(hours=4)).isoformat(sep=" "), "fresh-c"),
    ]
    rows = [
        *fresh_rows,
        _news("薔琵颱風台北交通管制措施補充", "Outlet D", "not-a-date", "invalid"),
        _news("薔琵颱風台北交通管制措施回顧", "Outlet E", (now - timedelta(hours=73)).isoformat(sep=" "), "stale"),
        _news("週末電影票價優惠活動開跑", "Outlet F", now.isoformat(sep=" "), "movie", "週末電影"),
    ]

    decision = select_news_candidate(
        rows, rng=random.Random(0), reference_time=now
    )

    assert decision.reason == "hot_event"
    assert decision.selected in fresh_rows
    assert decision.evidence["news_6h"] == len(fresh_rows)
    assert decision.evidence["news_supported"] is True


def test_user_given_a_loop_run_when_news_is_picked_then_it_is_a_light_random_item():
    """User Given a replayable loop run, When its news is picked, Then a headline about harm, crime, scandal, disaster, fortune-telling, drugs or a roundup is not light material."""
    assert not is_light_news("愛打扮被造謠私生活混亂 還原日本世紀性騷案", "")
    assert not is_light_news("板橋公寓火災 住戶逃生", "")
    assert not is_light_news("今年最後天赦日！命理師曝3大禁忌", "")
    assert not is_light_news("瘦瘦針健保給付放寬", "")
    assert not is_light_news("才送走爸爸！藝人再痛失94歲阿嬤 告別式悲喊想祢", "")
    assert not is_light_news("頭條新聞》今日各大報頭版一覽", "")
    assert is_light_news("騎YouBike注意！台北1.7萬輛車將暫停服務", "YouBike;系統維護")


# Reads the maintainer's live news store; CI has no such store.
@pytest.mark.integration
def test_user_given_the_configured_news_store_when_a_loop_run_picks_news_then_it_is_everyday_news():
    """User Given the configured news store, When a loop run picks its article, Then the article comes from an everyday category such as life, local, sport or travel, never business, markets, politics or celebrity news."""
    service = NewsContextService()
    if not service.is_configured():
        pytest.skip("MySQL news credentials are not configured.")
    options = news_selection_options("native_h3_loop_story")

    # Random(0) rolls past the season-theme share, so this is the ordinary everyday pick.
    pick = service.select_news(**options, random_source=random.Random(0))

    assert pick is not None and pick.selection_reason != "season_theme"
    categories = {part.strip() for part in str(pick.category).replace("；", ";").split(";")}
    assert categories & set(options["include_categories"])
    assert is_light_news(pick.title, pick.keyword)


def test_user_given_a_headline_about_people_in_a_relationship_when_checked_then_it_counts_as_a_human_situation_and_a_schedule_does_not():
    """User Given a headline about a grandmother and her son and a headline about a pumping-station schedule When each is checked for a human situation Then only the one naming people in a relationship passes."""
    assert names_human_situation("退休後想花自己的錢也不行？72歲阿嬤想出國玩 兒子反應讓她好心寒", "退休;退休生活")
    assert names_human_situation("鄰居輪流照顧獨居長輩 巷口多了一桌共餐", "")
    assert not names_human_situation("台南強化麻豆區治水 海埔中排抽水站拚汛期運作", "台南市政府;水利署")
    assert not names_human_situation("功夫巨星新片上映 母公司股價走高", "")


def test_user_given_a_story_card_run_when_its_news_is_picked_then_it_asks_for_a_light_human_situation_and_does_not_follow_the_season():
    """User Given a story-card run When its news options are built Then the pick is a random light item about people, taken from the ordinary pool and not from a season theme."""
    options = news_selection_options("story_card")

    assert options["random_inspiration"] is True
    assert options["human_situation"] is True
    assert "社會" not in options["exclude_categories"]


def test_user_given_an_article_body_when_checked_for_human_interaction_then_people_who_keep_talking_to_each_other_pass_and_an_institutional_notice_does_not():
    """User Given a body where a mother and her son speak to each other and a body that is only an institution's notice When each is checked Then only the first shows a situation people could seed a story from."""
    talking = "兒子問媽媽：「這趟花費沒問題嗎？」媽媽說：「這是我的錢。」兒子又說：「孩子要考大學。」"
    notice = "市府今天宣布抽水站完工，預計汛期前啟用，工程費三億元，由水利署審查。"
    assert shows_human_interaction(talking)
    assert not shows_human_interaction(notice)
    assert not shows_human_interaction("")


# Reads the maintainer's live news store; CI has no such store.
@pytest.mark.integration
def test_user_given_the_configured_news_store_when_a_story_card_run_picks_news_then_its_body_shows_people_talking():
    """User Given the configured news store When a story-card run picks its article Then the article is light and its body shows people in a relationship talking, never an institutional notice."""
    service = NewsContextService()
    if not service.is_configured():
        pytest.skip("MySQL news credentials are not configured.")

    pick = service.select_news(**news_selection_options("story_card"), random_source=random.Random(0))

    assert pick is not None
    assert is_light_news(pick.title, pick.keyword)
    assert shows_human_interaction(pick.content)

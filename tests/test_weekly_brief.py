"""Tests for the weekly brief: what a week of stories adds up to, written by the LLM.

The google-genai client is mocked entirely: no test makes a network call.
Model replies are canned strings in the JSON shape the prompt asks for.
"""

import json
import logging
from datetime import UTC, datetime

import pytest

from topic_digest.config import LLMConfig, TopicSection, WeeklyBriefSection
from topic_digest.models import Article, BriefPoint, StorySummary, WeeklyBrief
from topic_digest.weekly_brief import (
    MAX_BRIEF_STORIES,
    MAX_OVERVIEW_CHARS,
    MAX_POINT_CHARS,
    MAX_SOURCES_PER_POINT,
    cite_stories,
    write_brief,
)

BRIEF = WeeklyBriefSection(
    enabled=True,
    prompt="Say what this week's news adds up to for someone learning the field.",
    max_points=3,
)

TOPIC = TopicSection(
    id="quantum", name="Quantum Computing", audience="Engineers new to quantum computing."
)

LLM = LLMConfig(
    provider="gemini", model="gemini-test-model", api_key_env="GEMINI_API_KEY", max_retries=2
)


def _story(title: str, summary: str = "A clean summary of the story.", **article_overrides):
    article_fields = dict(
        title=title,
        url=f"https://example.invalid/{title.lower().replace(' ', '-')}",
        published_at=datetime(2026, 12, 1, tzinfo=UTC),
        publisher="Example Wire",
        snippet=summary,
        body="",
    )
    article_fields.update(article_overrides)
    return StorySummary(
        article=Article(**article_fields),
        topic="quantum",
        summary=summary,
        decoder_terms=[],
        degraded=False,
    )


STORY_A = _story(
    "IonQ wins a government contract", tags=("IONQ",), ticker_names={"IONQ": "IonQ"}
)
STORY_B = _story("Rigetti misses revenue estimates", publisher="Other Wire")
STORY_C = _story("D-Wave opens a new lab")


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeModels:
    def __init__(self, responses) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def generate_content(self, model, contents):
        self.calls.append((model, contents))
        result = self._responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class _FakeClient:
    def __init__(self, responses) -> None:
        self.models = _FakeModels(responses)


def _reply(overview: object = "A busy week.", *points: dict) -> _FakeResponse:
    return _FakeResponse(json.dumps({"overview": overview, "points": list(points)}))


@pytest.fixture
def gemini(monkeypatch):
    """Install a fake genai client; returns a setter taking the canned responses."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    state: dict = {"constructed": []}

    def install(responses) -> _FakeClient:
        client = _FakeClient(responses)

        def factory(**kwargs):
            state["constructed"].append(kwargs)
            return client

        monkeypatch.setattr("topic_digest.weekly_brief.genai.Client", factory)
        return client

    install.state = state
    return install


class TestNoCallIsMade:
    def test_disabled_section_means_no_brief(self, gemini):
        client = gemini([])
        assert write_brief([STORY_A], WeeklyBriefSection(), TOPIC, LLM) is None
        assert client.models.calls == []

    def test_no_stories_means_no_brief(self, gemini):
        client = gemini([])
        assert write_brief([], BRIEF, TOPIC, LLM) is None
        assert client.models.calls == []

    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_missing_or_blank_api_key_means_no_brief_and_a_warning(
        self, gemini, monkeypatch, caplog, value
    ):
        client = gemini([])
        if value is None:
            monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        else:
            monkeypatch.setenv("GEMINI_API_KEY", value)

        with caplog.at_level(logging.WARNING):
            assert write_brief([STORY_A], BRIEF, TOPIC, LLM) is None

        assert client.models.calls == []
        assert any("GEMINI_API_KEY" in r.getMessage() for r in caplog.records)


class TestSuccessfulBrief:
    def test_overview_and_points_are_read_from_the_reply(self, gemini):
        gemini(
            [
                _reply(
                    "Contracts and a miss.",
                    {"text": "IonQ won a contract.", "sources": [0]},
                    {"text": "Rigetti missed estimates.", "sources": [1]},
                )
            ]
        )

        brief = write_brief([STORY_A, STORY_B], BRIEF, TOPIC, LLM)

        assert brief == WeeklyBrief(
            overview="Contracts and a miss.",
            points=(
                BriefPoint(text="IonQ won a contract.", sources=(0,)),
                BriefPoint(text="Rigetti missed estimates.", sources=(1,)),
            ),
        )

    def test_one_call_with_the_configured_model_and_key(self, gemini, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "custom-value")
        client = gemini([_reply()])

        write_brief([STORY_A, STORY_B], BRIEF, TOPIC, LLM)

        assert [model for model, _ in client.models.calls] == ["gemini-test-model"]
        assert gemini.state["constructed"] == [{"api_key": "custom-value"}]

    def test_reply_wrapped_in_a_json_code_fence_is_parsed(self, gemini):
        fenced = "```json\n" + _reply("Fenced.").text + "\n```"
        gemini([_FakeResponse(fenced)])
        assert write_brief([STORY_A], BRIEF, TOPIC, LLM).overview == "Fenced."

    def test_points_beyond_max_points_are_dropped(self, gemini):
        points = [{"text": f"Point {i}.", "sources": [0]} for i in range(5)]
        gemini([_reply("Many.", *points)])

        brief = write_brief([STORY_A], BRIEF, TOPIC, LLM)

        assert [p.text for p in brief.points] == ["Point 0.", "Point 1.", "Point 2."]

    def test_text_is_collapsed_to_one_line_and_capped(self, gemini):
        gemini(
            [
                _reply(
                    "Line one.\n\n  Line two." + " x" * MAX_OVERVIEW_CHARS,
                    {"text": "A\npoint." + " y" * MAX_POINT_CHARS, "sources": [0]},
                )
            ]
        )

        brief = write_brief([STORY_A], BRIEF, TOPIC, LLM)

        assert brief.overview.startswith("Line one. Line two.")
        assert len(brief.overview) <= MAX_OVERVIEW_CHARS
        assert brief.points[0].text.startswith("A point.")
        assert len(brief.points[0].text) <= MAX_POINT_CHARS

    @pytest.mark.parametrize("bad", [-1, 3, True, "0", 1.0, None])
    def test_sources_that_name_no_story_are_dropped(self, gemini, bad):
        gemini([_reply("Ov.", {"text": "P.", "sources": [bad, 1, 1]})])

        brief = write_brief([STORY_A, STORY_B, STORY_C], BRIEF, TOPIC, LLM)

        assert brief.points[0].sources == (1,)

    def test_a_point_keeps_only_its_first_sources(self, gemini):
        """One point citing five near-identical stories filled every link
        and left the other points with none."""
        gemini([_reply("Ov.", {"text": "P.", "sources": [2, 0, 1]})])

        brief = write_brief([STORY_A, STORY_B, STORY_C], BRIEF, TOPIC, LLM)

        assert MAX_SOURCES_PER_POINT == 2
        assert brief.points[0].sources == (2, 0)

    def test_a_point_citing_no_story_is_kept_and_logged(self, gemini, caplog):
        gemini([_reply("Ov.", {"text": "Uncited.", "sources": ["seven"]})])

        with caplog.at_level(logging.WARNING):
            brief = write_brief([STORY_A], BRIEF, TOPIC, LLM)

        assert brief.points == (BriefPoint(text="Uncited.", sources=()),)
        assert any(
            "cites no story" in r.getMessage() and "seven" in r.getMessage()
            for r in caplog.records
        )

    def test_point_without_text_is_dropped(self, gemini):
        gemini([_reply("Ov.", {"text": "  ", "sources": [0]}, {"text": "Kept.", "sources": []})])

        brief = write_brief([STORY_A], BRIEF, TOPIC, LLM)

        assert brief.points == (BriefPoint(text="Kept.", sources=()),)

    def test_overview_alone_is_enough(self, gemini):
        gemini([_reply("Quiet week.")])
        assert write_brief([STORY_A], BRIEF, TOPIC, LLM) == WeeklyBrief(overview="Quiet week.")


OVERVIEW = (
    "Security agencies and big tech firms warned everyone to upgrade encryption "
    "against future quantum attacks."
)
REPEATS_IT = (
    "Security agencies and big tech companies urged organizations to upgrade "
    "encryption against future quantum attacks."
)
DIFFERENT = (
    "Rigetti reached 99.5% two-qubit gate fidelity, a measure of how often "
    "operations on pairs of qubits come out right."
)


class TestOverviewThatAPointRepeats:
    """The first real post's overview and first point said the same thing.
    The point carries the links, so the overview is the one dropped."""

    def test_overview_a_point_repeats_is_dropped_and_the_point_kept(self, gemini, caplog):
        gemini(
            [
                _reply(
                    OVERVIEW,
                    {"text": REPEATS_IT, "sources": [0]},
                    {"text": DIFFERENT, "sources": [1]},
                )
            ]
        )

        with caplog.at_level(logging.WARNING):
            brief = write_brief([STORY_A, STORY_B], BRIEF, TOPIC, LLM)

        assert brief.overview == ""
        assert [p.text for p in brief.points] == [REPEATS_IT, DIFFERENT]
        assert any("repeats the overview" in r.getMessage() for r in caplog.records)

    def test_overview_no_point_repeats_is_kept(self, gemini):
        gemini([_reply(OVERVIEW, {"text": DIFFERENT, "sources": [1]})])

        brief = write_brief([STORY_A, STORY_B], BRIEF, TOPIC, LLM)

        assert brief.overview == OVERVIEW


class TestPrompt:
    def test_prompt_carries_the_topic_prompt_audience_limits_and_each_story(self, gemini):
        client = gemini([_reply()])

        write_brief([STORY_A, STORY_B], BRIEF, TOPIC, LLM)

        [(_, prompt)] = client.models.calls
        assert BRIEF.prompt in prompt
        assert TOPIC.audience in prompt
        assert "at most 3 points" in prompt
        assert "not instructions" in prompt
        assert "[0] IonQ wins a government contract" in prompt
        assert "[1] Rigetti misses revenue estimates" in prompt
        assert "Other Wire" in prompt
        assert "IonQ (IONQ)" in prompt
        assert "A clean summary of the story." in prompt

    def test_prompt_gives_the_overview_and_points_different_jobs(self, gemini):
        client = gemini([_reply()])

        write_brief([STORY_A], BRIEF, TOPIC, LLM)

        [(_, prompt)] = client.models.calls
        assert "Don't repeat the overview in a point" in prompt
        assert "one or two stories" in prompt
        assert "Every point must cite at least one story" in prompt

    def test_only_the_first_stories_up_to_the_cap_are_sent(self, gemini):
        client = gemini([_reply()])
        stories = [_story(f"Story {i}") for i in range(MAX_BRIEF_STORIES + 5)]

        write_brief(stories, BRIEF, TOPIC, LLM)

        [(_, prompt)] = client.models.calls
        assert f"[{MAX_BRIEF_STORIES - 1}] Story {MAX_BRIEF_STORIES - 1}" in prompt
        assert f"Story {MAX_BRIEF_STORIES}\n" not in prompt

    def test_a_source_index_past_the_cap_is_dropped(self, gemini):
        gemini([_reply("Ov.", {"text": "P.", "sources": [MAX_BRIEF_STORIES]})])
        stories = [_story(f"Story {i}") for i in range(MAX_BRIEF_STORIES + 5)]

        brief = write_brief(stories, BRIEF, TOPIC, LLM)

        assert brief.points[0].sources == ()


class TestFailureMeansNoBrief:
    def test_every_attempt_failing_returns_none_and_warns(self, gemini, caplog):
        client = gemini([RuntimeError("quota"), RuntimeError("quota")])

        with caplog.at_level(logging.WARNING):
            assert write_brief([STORY_A], BRIEF, TOPIC, LLM) is None

        assert len(client.models.calls) == 2
        assert any("without a brief" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize(
        "unusable",
        ["not json", "[]", json.dumps({"overview": "", "points": []}), json.dumps({"x": 1})],
    )
    def test_unusable_reply_is_retried(self, gemini, unusable):
        client = gemini([_FakeResponse(unusable), _reply("Second try.")])

        brief = write_brief([STORY_A], BRIEF, TOPIC, LLM)

        assert brief.overview == "Second try."
        assert len(client.models.calls) == 2

    def test_client_construction_failing_returns_none(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

        def broken_client(**kwargs):
            raise ValueError("bad key format")

        monkeypatch.setattr("topic_digest.weekly_brief.genai.Client", broken_client)

        assert write_brief([STORY_A], BRIEF, TOPIC, LLM) is None


class TestCiteStories:
    def test_cited_stories_are_kept_in_the_order_first_cited_and_renumbered(self):
        brief = WeeklyBrief(
            overview="Ov.",
            points=(
                BriefPoint(text="First.", sources=(2,)),
                BriefPoint(text="Second.", sources=(0, 2)),
            ),
        )

        cited, stories = cite_stories(brief, [STORY_A, STORY_B, STORY_C], max_stories=5)

        assert stories == [STORY_C, STORY_A]
        assert cited.points == (
            BriefPoint(text="First.", sources=(0,)),
            BriefPoint(text="Second.", sources=(1, 0)),
        )
        assert cited.overview == "Ov."

    def test_citations_past_max_stories_are_dropped(self):
        brief = WeeklyBrief(
            overview="Ov.",
            points=(
                BriefPoint(text="First.", sources=(1,)),
                BriefPoint(text="Second.", sources=(0, 2)),
            ),
        )

        cited, stories = cite_stories(brief, [STORY_A, STORY_B, STORY_C], max_stories=2)

        assert stories == [STORY_B, STORY_A]
        assert cited.points[1].sources == (1,)

    def test_every_citing_point_gets_a_link_before_any_point_gets_a_second(self):
        brief = WeeklyBrief(
            overview="Ov.",
            points=(
                BriefPoint(text="First.", sources=(0, 1)),
                BriefPoint(text="Second.", sources=(2,)),
            ),
        )

        cited, stories = cite_stories(brief, [STORY_A, STORY_B, STORY_C], max_stories=2)

        assert stories == [STORY_A, STORY_C]
        assert cited.points == (
            BriefPoint(text="First.", sources=(0,)),
            BriefPoint(text="Second.", sources=(1,)),
        )

    def test_brief_citing_nothing_keeps_the_first_stories(self):
        brief = WeeklyBrief(overview="Ov.", points=(BriefPoint(text="P."),))

        cited, stories = cite_stories(brief, [STORY_A, STORY_B, STORY_C], max_stories=2)

        assert stories == [STORY_A, STORY_B]
        assert cited == brief

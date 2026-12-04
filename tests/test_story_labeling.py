"""Tests for tagging posted stories with an LLM label (e.g. Bullish/Neutral/Bearish).

The google-genai client is mocked entirely: no test makes a network call.
Model replies are canned strings in the JSON shape the prompt asks for.
"""

import json
import logging
from datetime import UTC, datetime

import pytest

from topic_digest.config import LLMConfig, StoryLabelsSection
from topic_digest.models import Article, StoryLabel, StorySummary
from topic_digest.story_labeling import MAX_REASON_CHARS, label_stories

STORY_LABELS = StoryLabelsSection(
    enabled=True,
    labels=["Bullish", "Neutral", "Bearish"],
    prompt="Judge the likely read for the companies named in each story.",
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
    "IonQ wins a government contract",
    tags=("IONQ",),
    ticker_names={"IONQ": "IonQ"},
)
STORY_B = _story("Rigetti misses revenue estimates")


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


def _reply(*entries: dict) -> _FakeResponse:
    return _FakeResponse(json.dumps(list(entries)))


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

        monkeypatch.setattr("topic_digest.story_labeling.genai.Client", factory)
        return client

    install.state = state
    return install


class TestNoCallIsMade:
    def test_disabled_section_returns_stories_unchanged(self, gemini):
        gemini([])
        stories = [STORY_A]

        result = label_stories(stories, StoryLabelsSection(), LLM)

        assert result == stories
        assert gemini.state["constructed"] == []

    def test_no_stories_means_no_call(self, gemini):
        gemini([])
        assert label_stories([], STORY_LABELS, LLM) == []
        assert gemini.state["constructed"] == []

    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_missing_or_blank_api_key_posts_unlabeled_and_warns(
        self, gemini, monkeypatch, caplog, value
    ):
        """GitHub passes a secret that doesn't exist as an empty string."""
        gemini([])
        if value is None:
            monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        else:
            monkeypatch.setenv("GEMINI_API_KEY", value)

        with caplog.at_level(logging.WARNING):
            result = label_stories([STORY_A], STORY_LABELS, LLM)

        assert result == [STORY_A]
        assert gemini.state["constructed"] == []
        assert any("GEMINI_API_KEY" in record.getMessage() for record in caplog.records)


class TestSuccessfulLabeling:
    def test_each_story_gets_its_label_and_reason_by_index(self, gemini):
        gemini(
            [
                _reply(
                    {"index": 0, "label": "Bullish", "reason": "A contract adds revenue."},
                    {"index": 1, "label": "Bearish", "reason": "Missed estimates."},
                )
            ]
        )

        result = label_stories([STORY_A, STORY_B], STORY_LABELS, LLM)

        assert result[0].label == StoryLabel(label="Bullish", reason="A contract adds revenue.")
        assert result[1].label == StoryLabel(label="Bearish", reason="Missed estimates.")

    def test_story_text_is_left_exactly_as_the_source_reported_it(self, gemini):
        gemini([_reply({"index": 0, "label": "Neutral", "reason": "No clear signal."})])

        [labeled] = label_stories([STORY_A], STORY_LABELS, LLM)

        assert labeled.article is STORY_A.article
        assert labeled.summary == STORY_A.summary
        assert labeled.degraded == STORY_A.degraded

    def test_one_call_labels_the_whole_batch_with_the_configured_model(self, gemini):
        client = gemini(
            [
                _reply(
                    {"index": 0, "label": "Bullish", "reason": "r0"},
                    {"index": 1, "label": "Bearish", "reason": "r1"},
                )
            ]
        )

        label_stories([STORY_A, STORY_B], STORY_LABELS, LLM)

        assert len(client.models.calls) == 1
        assert client.models.calls[0][0] == "gemini-test-model"

    def test_api_key_is_read_from_the_configured_env_var(self, gemini, monkeypatch):
        monkeypatch.setenv("CUSTOM_GEMINI_KEY", "custom-value")
        gemini([_reply({"index": 0, "label": "Neutral", "reason": "r"})])
        llm = LLMConfig(
            provider="gemini", model="m", api_key_env="CUSTOM_GEMINI_KEY", max_retries=1
        )

        label_stories([STORY_A], STORY_LABELS, llm)

        assert gemini.state["constructed"] == [{"api_key": "custom-value"}]

    def test_label_is_matched_ignoring_case_and_stored_in_the_configured_casing(self, gemini):
        gemini([_reply({"index": 0, "label": "  bullish ", "reason": "r"})])
        [labeled] = label_stories([STORY_A], STORY_LABELS, LLM)
        assert labeled.label.label == "Bullish"

    def test_reply_wrapped_in_a_json_code_fence_is_parsed(self, gemini):
        reply = json.dumps([{"index": 0, "label": "Bearish", "reason": "r"}])
        fenced = f"```json\n{reply}\n```"
        gemini([_FakeResponse(fenced)])

        [labeled] = label_stories([STORY_A], STORY_LABELS, LLM)

        assert labeled.label == StoryLabel(label="Bearish", reason="r")

    def test_reason_is_collapsed_to_a_single_line(self, gemini):
        gemini([_reply({"index": 0, "label": "Neutral", "reason": "  Two\nlines   here.  "})])
        [labeled] = label_stories([STORY_A], STORY_LABELS, LLM)
        assert labeled.label.reason == "Two lines here."

    def test_overlong_reason_is_truncated(self, gemini):
        """Slack rejects a section over 3,000 characters, which would sink the
        whole post; a runaway reason must not be able to do that."""
        gemini([_reply({"index": 0, "label": "Neutral", "reason": "x" * 5000})])
        [labeled] = label_stories([STORY_A], STORY_LABELS, LLM)
        assert len(labeled.label.reason) <= MAX_REASON_CHARS

    def test_label_outside_the_configured_set_leaves_only_that_story_unlabeled(self, gemini):
        gemini(
            [
                _reply(
                    {"index": 0, "label": "To the moon", "reason": "r0"},
                    {"index": 1, "label": "Bearish", "reason": "r1"},
                )
            ]
        )

        result = label_stories([STORY_A, STORY_B], STORY_LABELS, LLM)

        assert result[0].label is None
        assert result[1].label == StoryLabel(label="Bearish", reason="r1")

    def test_story_missing_from_the_reply_is_left_unlabeled(self, gemini):
        gemini([_reply({"index": 1, "label": "Bearish", "reason": "r1"})])

        result = label_stories([STORY_A, STORY_B], STORY_LABELS, LLM)

        assert result[0].label is None
        assert result[1].label.label == "Bearish"

    @pytest.mark.parametrize("bad_index", [-1, 2, "0", True, None])
    def test_entry_with_an_invalid_index_is_ignored(self, gemini, bad_index):
        gemini(
            [
                _reply(
                    {"index": bad_index, "label": "Bullish", "reason": "bad"},
                    {"index": 1, "label": "Bearish", "reason": "r1"},
                )
            ]
        )

        result = label_stories([STORY_A, STORY_B], STORY_LABELS, LLM)

        assert result[0].label is None
        assert result[1].label.label == "Bearish"


class TestPrompt:
    def test_prompt_carries_the_topic_prompt_the_labels_and_each_story(self, gemini):
        client = gemini(
            [
                _reply(
                    {"index": 0, "label": "Neutral", "reason": "r0"},
                    {"index": 1, "label": "Neutral", "reason": "r1"},
                )
            ]
        )

        label_stories([STORY_A, STORY_B], STORY_LABELS, LLM)

        prompt = client.models.calls[0][1]
        assert STORY_LABELS.prompt in prompt
        for label in STORY_LABELS.labels:
            assert label in prompt
        assert "IonQ wins a government contract" in prompt
        assert "Rigetti misses revenue estimates" in prompt
        assert STORY_A.summary in prompt

    def test_prompt_names_the_companies_a_story_is_tagged_with(self, gemini):
        client = gemini([_reply({"index": 0, "label": "Neutral", "reason": "r"})])

        label_stories([STORY_A], STORY_LABELS, LLM)

        assert "IonQ (IONQ)" in client.models.calls[0][1]


class TestFailureFallsBackToUnlabeledStories:
    def test_every_attempt_failing_returns_stories_unchanged_and_warns(self, gemini, caplog):
        client = gemini([RuntimeError("down"), RuntimeError("still down")])

        with caplog.at_level(logging.WARNING):
            result = label_stories([STORY_A, STORY_B], STORY_LABELS, LLM)

        assert result == [STORY_A, STORY_B]
        assert len(client.models.calls) == LLM.max_retries
        assert any("without labels" in record.getMessage() for record in caplog.records)

    @pytest.mark.parametrize(
        "unusable",
        [
            "Sure! Here are the labels you asked for.",
            json.dumps({"index": 0, "label": "Bullish", "reason": "not wrapped in a list"}),
            json.dumps([{"index": 0, "label": "Moonshot", "reason": "no usable label"}]),
        ],
    )
    def test_unusable_reply_is_retried(self, gemini, unusable):
        client = gemini(
            [
                _FakeResponse(unusable),
                _reply({"index": 0, "label": "Bullish", "reason": "Second try."}),
            ]
        )

        [labeled] = label_stories([STORY_A], STORY_LABELS, LLM)

        assert labeled.label == StoryLabel(label="Bullish", reason="Second try.")
        assert len(client.models.calls) == 2

    def test_client_construction_failing_returns_stories_unchanged(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

        def broken_client(**kwargs):
            raise ValueError("bad key format")

        monkeypatch.setattr("topic_digest.story_labeling.genai.Client", broken_client)

        assert label_stories([STORY_A], STORY_LABELS, LLM) == [STORY_A]

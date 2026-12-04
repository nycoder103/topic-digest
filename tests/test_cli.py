"""Tests for the CLI's `run` orchestration.

Every external boundary is mocked: the source adapter's fetch(), the
Gemini call (via google-genai), and the Slack POST. Everything in between
(filtering, story assembly, concept-track pairing, digest assembly) is the
real pipeline code, exercised end to end against a topic config written to
a temp file.
"""

import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest
import yaml

from topic_digest import cli
from topic_digest.config import (
    ConceptTrackSection,
    DigestSection,
    LLMConfig,
    RelevanceSection,
    SlackConfig,
    SourceSection,
    TopicConfig,
    TopicSection,
)
from topic_digest.models import Article, StorySummary
from topic_digest.sources import register

FAKE_WEBHOOK = "https://hooks.slack.invalid/services/T000/B000/FAKE"

FAKE_ARTICLE = Article(
    title="Quantum Breakthrough Announced",
    url="https://example.invalid/articles/quantum-breakthrough",
    published_at=datetime(2026, 10, 18, tzinfo=UTC),
    publisher="Example Wire",
    snippet="x" * 100,
    body="",
)


class _FakeSource:
    def __init__(self, options: dict, config_dir) -> None:
        self.options = options
        self.config_dir = config_dir

    def fetch(self, since):
        return [FAKE_ARTICLE]


@pytest.fixture(scope="module", autouse=True)
def _register_fake_source():
    register("cli_test_fake_source")(_FakeSource)


LESSON_PROMPT = "Teach lesson A."


DEFAULT_BRIEF_REPLY = json.dumps(
    {
        "overview": "A week of breakthroughs.",
        "points": [{"text": "A breakthrough was announced.", "sources": [0]}],
    }
)


def _is_brief_prompt(contents: str) -> bool:
    return '"overview"' in contents


class _FakeGenAIModels:
    """Answers the lesson prompt with a lesson body, the weekly brief prompt
    with a brief, and anything else (the story-labeling prompt) with a
    label reply for story index 0. A reply that is an Exception is raised."""

    def __init__(self, calls: list, label_reply: object = None, brief_reply: object = None):
        self._calls = calls
        self._label_reply = label_reply
        self._brief_reply = brief_reply

    def generate_content(self, model, contents):
        self._calls.append(("generate_content", model, contents))

        class _Response:
            text = "Generated lesson body."

        if contents.startswith(LESSON_PROMPT):
            return _Response()
        if _is_brief_prompt(contents):
            reply = self._brief_reply or DEFAULT_BRIEF_REPLY
        else:
            reply = self._label_reply or json.dumps(
                [{"index": 0, "label": "Bullish", "reason": "A breakthrough lifts the outlook."}]
            )
        if isinstance(reply, Exception):
            raise reply
        response = _Response()
        response.text = reply
        return response


class _FakeGenAIClient:
    def __init__(
        self, calls: list, label_reply: object = None, brief_reply: object = None, **kwargs
    ) -> None:
        self.models = _FakeGenAIModels(calls, label_reply, brief_reply)


def _write_topic_config(tmp_path, **section_overrides) -> str:
    data = {
        "topic": {"id": "quantum", "name": "Quantum Computing", "audience": "engineers"},
        "source": {"adapter": "cli_test_fake_source", "options": {}},
        "relevance": {"keywords": [], "exclude_keywords": [], "min_body_chars": 10},
        "digest": {
            "lookback_days": 7,
            "max_stories": 3,
            "summary_sentences": 3,
            "decoder_terms": 1,
            "taxonomy": ["x"],
        },
        "concept_track": {
            "enabled": True,
            # Anchored to the run's own date so week 0 (Lesson A, a real
            # Gemini call) is always this week's lesson. A fixed date here
            # rolls past the one-lesson syllabus a week later and silently
            # turns these tests into "syllabus complete, no Gemini call".
            "start_date": datetime.now(UTC).date().isoformat(),
            "syllabus": [{"slug": "a", "title": "Lesson A", "prompt": LESSON_PROMPT}],
        },
        "llm": {
            "provider": "gemini",
            "model": "gemini-2.5-flash",
            "api_key_env": "GEMINI_API_KEY",
            "max_retries": 2,
        },
        "slack": {
            "webhook_env": "SLACK_WEBHOOK_TEST_ONLY",
            "username": "Test Bot",
            "icon_emoji": ":robot_face:",
        },
    }
    for section, overrides in section_overrides.items():
        data.setdefault(section, {}).update(overrides)
    path = tmp_path / "topic.yaml"
    path.write_text(yaml.safe_dump(data))
    return str(path)


class TestCliRunOrchestration:
    def test_run_calls_fetch_then_gemini_then_slack_post_in_order(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        monkeypatch.setenv("SLACK_WEBHOOK_TEST_ONLY", FAKE_WEBHOOK)

        calls: list = []

        def tracking_fetch(self, since):
            calls.append(("fetch", since))
            return [FAKE_ARTICLE]

        monkeypatch.setattr(_FakeSource, "fetch", tracking_fetch)
        monkeypatch.setattr(
            "topic_digest.concept_track.genai.Client",
            lambda **kwargs: _FakeGenAIClient(calls, **kwargs),
        )

        def fake_post(url, json=None, timeout=None):
            calls.append(("slack_post", url, json))

            class _Response:
                status_code = 200

                def raise_for_status(self) -> None:
                    pass

            return _Response()

        monkeypatch.setattr("topic_digest.slack_poster.requests.post", fake_post)

        config_path = _write_topic_config(tmp_path)
        cli.run(config_path)

        kinds = [call[0] for call in calls]
        assert kinds == ["fetch", "generate_content", "slack_post"]

    def test_run_posts_the_assembled_digest_payload(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        monkeypatch.setenv("SLACK_WEBHOOK_TEST_ONLY", FAKE_WEBHOOK)

        monkeypatch.setattr(
            "topic_digest.concept_track.genai.Client",
            lambda **kwargs: _FakeGenAIClient([], **kwargs),
        )
        posted: dict = {}

        def fake_post(url, json=None, timeout=None):
            posted["url"] = url
            posted["json"] = json

            class _Response:
                status_code = 200

                def raise_for_status(self) -> None:
                    pass

            return _Response()

        monkeypatch.setattr("topic_digest.slack_poster.requests.post", fake_post)

        config_path = _write_topic_config(tmp_path)
        cli.run(config_path)

        assert posted["url"] == FAKE_WEBHOOK
        blocks = posted["json"]["blocks"]
        assert any("Quantum Breakthrough Announced" in str(b) for b in blocks)
        assert any("Generated lesson body." in str(b) for b in blocks)


STORY_LABELS = {
    "enabled": True,
    "labels": ["Bullish", "Neutral", "Bearish"],
    "prompt": "Judge the likely read for the companies named in each story.",
}


def _patch_genai(
    monkeypatch, calls: list, label_reply: object = None, brief_reply: object = None
) -> None:
    def factory(**kwargs):
        return _FakeGenAIClient(calls, label_reply, brief_reply, **kwargs)

    monkeypatch.setattr("topic_digest.concept_track.genai.Client", factory)
    monkeypatch.setattr("topic_digest.story_labeling.genai.Client", factory)
    monkeypatch.setattr("topic_digest.weekly_brief.genai.Client", factory)


def _record_slack_post(monkeypatch, calls: list) -> None:
    def fake_post(url, json=None, timeout=None):
        calls.append(("slack_post", url, json))

        class _Response:
            status_code = 200

            def raise_for_status(self) -> None:
                pass

        return _Response()

    monkeypatch.setattr("topic_digest.slack_poster.requests.post", fake_post)


class TestCliRunStoryLabels:
    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        monkeypatch.setenv("SLACK_WEBHOOK_TEST_ONLY", FAKE_WEBHOOK)

    def test_posted_stories_are_labeled_after_the_lesson_and_before_the_slack_post(
        self, tmp_path, monkeypatch
    ):
        calls: list = []
        _patch_genai(monkeypatch, calls)
        _record_slack_post(monkeypatch, calls)

        cli.run(_write_topic_config(tmp_path, story_labels=STORY_LABELS))

        assert [call[0] for call in calls] == ["generate_content", "generate_content", "slack_post"]
        assert calls[0][2].startswith(LESSON_PROMPT)
        payload = str(calls[-1][2])
        assert "[Bullish]" in payload

    def test_only_the_stories_that_will_be_posted_are_sent_for_labeling(
        self, tmp_path, monkeypatch
    ):
        older = replace(
            FAKE_ARTICLE,
            title="An Older Story",
            url="https://example.invalid/articles/older",
            published_at=FAKE_ARTICLE.published_at - timedelta(days=1),
        )
        monkeypatch.setattr(_FakeSource, "fetch", lambda self, since: [older, FAKE_ARTICLE])
        calls: list = []
        _patch_genai(monkeypatch, calls)
        _record_slack_post(monkeypatch, calls)

        cli.run(
            _write_topic_config(tmp_path, story_labels=STORY_LABELS, digest={"max_stories": 1})
        )

        label_prompt = next(
            call[2]
            for call in calls
            if call[0] == "generate_content" and not call[2].startswith(LESSON_PROMPT)
        )
        assert "Quantum Breakthrough Announced" in label_prompt
        assert "An Older Story" not in label_prompt

    def test_digest_still_posts_unlabeled_when_labeling_fails(self, tmp_path, monkeypatch):
        calls: list = []
        _patch_genai(monkeypatch, calls, label_reply=RuntimeError("labeling is down"))
        _record_slack_post(monkeypatch, calls)

        cli.run(_write_topic_config(tmp_path, story_labels=STORY_LABELS))

        assert calls[-1][0] == "slack_post"
        payload = str(calls[-1][2])
        assert "Quantum Breakthrough Announced" in payload
        assert "Generated lesson body." in payload
        assert "AI read" not in payload


WEEKLY_BRIEF = {"enabled": True, "prompt": "Say what this week's news adds up to."}

NEWEST = replace(FAKE_ARTICLE, title="Newest Story", url="https://example.invalid/newest")
MIDDLE = replace(
    FAKE_ARTICLE,
    title="Middle Story",
    url="https://example.invalid/middle",
    published_at=FAKE_ARTICLE.published_at - timedelta(days=1),
)
OLDEST = replace(
    FAKE_ARTICLE,
    title="Oldest Story",
    url="https://example.invalid/oldest",
    published_at=FAKE_ARTICLE.published_at - timedelta(days=2),
)


class TestCliRunWeeklyBrief:
    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        monkeypatch.setenv("SLACK_WEBHOOK_TEST_ONLY", FAKE_WEBHOOK)
        monkeypatch.setattr(
            _FakeSource, "fetch", lambda self, since: [OLDEST, NEWEST, MIDDLE]
        )

    def test_brief_is_written_first_and_posted_before_the_links(self, tmp_path, monkeypatch):
        calls: list = []
        _patch_genai(monkeypatch, calls)
        _record_slack_post(monkeypatch, calls)

        cli.run(_write_topic_config(tmp_path, weekly_brief=WEEKLY_BRIEF))

        prompts = [call[2] for call in calls if call[0] == "generate_content"]
        assert _is_brief_prompt(prompts[0])
        assert prompts[1].startswith(LESSON_PROMPT)
        blocks = calls[-1][2]["blocks"]
        assert "A week of breakthroughs." in blocks[1]["text"]["text"]
        assert blocks[2]["text"]["text"].startswith("*Read more*")

    def test_brief_reads_every_story_newest_first_and_only_cited_ones_are_linked(
        self, tmp_path, monkeypatch
    ):
        calls: list = []
        reply = json.dumps({"overview": "Ov.", "points": [{"text": "P.", "sources": [2]}]})
        _patch_genai(monkeypatch, calls, brief_reply=reply)
        _record_slack_post(monkeypatch, calls)

        cli.run(_write_topic_config(tmp_path, weekly_brief=WEEKLY_BRIEF, digest={"max_stories": 1}))

        brief_prompt = next(c[2] for c in calls if c[0] == "generate_content")
        assert brief_prompt.index("[0] Newest Story") < brief_prompt.index("[2] Oldest Story")
        payload = str(calls[-1][2])
        assert "Oldest Story" in payload
        assert "Newest Story" not in payload
        assert "Middle Story" not in payload

    def test_without_a_brief_the_newest_stories_post_with_their_snippets(
        self, tmp_path, monkeypatch
    ):
        calls: list = []
        _patch_genai(monkeypatch, calls, brief_reply=RuntimeError("brief is down"))
        _record_slack_post(monkeypatch, calls)

        cli.run(_write_topic_config(tmp_path, weekly_brief=WEEKLY_BRIEF, digest={"max_stories": 2}))

        assert calls[-1][0] == "slack_post"
        payload = str(calls[-1][2])
        assert "The week in brief" not in payload
        assert "Newest Story" in payload
        assert "Middle Story" in payload
        assert "Oldest Story" not in payload
        assert FAKE_ARTICLE.snippet in payload


class TestCliRunPreview:
    """`--preview` runs the real pipeline but prints the Slack message
    instead of posting it, so a run can be checked without reaching Slack."""

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        monkeypatch.delenv("SLACK_WEBHOOK_TEST_ONLY", raising=False)
        monkeypatch.setattr(
            _FakeSource, "fetch", lambda self, since: [OLDEST, NEWEST, MIDDLE]
        )

    def test_preview_prints_the_slack_message_and_posts_nothing(
        self, tmp_path, monkeypatch, capsys
    ):
        calls: list = []
        _patch_genai(monkeypatch, calls)
        _record_slack_post(monkeypatch, calls)

        cli.main(["run", _write_topic_config(tmp_path, weekly_brief=WEEKLY_BRIEF), "--preview"])

        assert [c for c in calls if c[0] == "slack_post"] == []
        payload = json.loads(capsys.readouterr().out)
        assert payload["text"].startswith("Quantum Computing: ")
        assert "A week of breakthroughs." in payload["blocks"][1]["text"]["text"]

    def test_without_preview_nothing_is_printed(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("SLACK_WEBHOOK_TEST_ONLY", FAKE_WEBHOOK)
        calls: list = []
        _patch_genai(monkeypatch, calls)
        _record_slack_post(monkeypatch, calls)

        cli.main(["run", _write_topic_config(tmp_path, weekly_brief=WEEKLY_BRIEF)])

        assert calls[-1][0] == "slack_post"
        assert capsys.readouterr().out == ""


class TestCliConfigErrorHandling:
    def test_missing_required_section_exits_cleanly_without_a_traceback(self, tmp_path, capsys):
        bad_path = tmp_path / "bad.yaml"
        bad_path.write_text(yaml.safe_dump({"topic": {"id": "x", "name": "X", "audience": "a"}}))

        with pytest.raises(SystemExit) as exc_info:
            cli.main(["run", str(bad_path)])

        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert "Traceback" not in captured.err
        assert "source" in captured.err


def _topic_config(max_stories: int) -> TopicConfig:
    return TopicConfig(
        topic=TopicSection(id="t", name="Topic", audience="engineers"),
        source=SourceSection(adapter="x", options={}),
        relevance=RelevanceSection(keywords=[], min_body_chars=0),
        digest=DigestSection(
            lookback_days=7, max_stories=max_stories, summary_sentences=1, decoder_terms=1,
            taxonomy=["x"],
        ),
        concept_track=ConceptTrackSection(enabled=False, syllabus=[], start_date=date(2025, 1, 1)),
        llm=LLMConfig(provider="gemini", model="m", api_key_env="K", max_retries=1),
        slack=SlackConfig(webhook_env="W", username="u", icon_emoji=":e:"),
    )


def _story(published_at: datetime, title: str) -> StorySummary:
    article = Article(
        title=title,
        url=f"https://example.invalid/{title}",
        published_at=published_at,
        publisher="Example Wire",
        snippet="x" * 50,
        body="",
    )
    return StorySummary(
        article=article, topic="t", summary="summary", decoder_terms=[], degraded=False
    )


class TestAssembleDigest:
    def test_stories_are_ordered_most_recent_first(self):
        older = _story(datetime(2026, 1, 1, tzinfo=UTC), "older")
        newer = _story(datetime(2026, 2, 1, tzinfo=UTC), "newer")
        topic_config = _topic_config(max_stories=5)

        digest = cli.assemble_digest(topic_config, [older, newer], None, datetime.now(UTC))

        assert [s.article.title for s in digest.stories] == ["newer", "older"]

    def test_truncates_to_max_stories(self):
        stories = [
            _story(datetime(2026, 1, day, tzinfo=UTC), f"story-{day}") for day in range(1, 6)
        ]
        topic_config = _topic_config(max_stories=2)

        digest = cli.assemble_digest(topic_config, stories, None, datetime.now(UTC))

        assert len(digest.stories) == 2
        assert [s.article.title for s in digest.stories] == ["story-5", "story-4"]

    def test_topic_id_and_name_and_concept_post_are_carried_through(self):
        from topic_digest.models import ConceptPost

        topic_config = _topic_config(max_stories=5)
        concept_post = ConceptPost(slug="a", title="A", body="b")

        generated_at = datetime(2026, 10, 19, tzinfo=UTC)
        digest = cli.assemble_digest(topic_config, [], concept_post, generated_at)

        assert digest.topic_id == "t"
        assert digest.topic_name == "Topic"
        assert digest.concept_post is concept_post
        assert digest.generated_at == datetime(2026, 10, 19, tzinfo=UTC)

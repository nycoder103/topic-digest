"""Tests for the Slack poster.

requests.post is mocked entirely; no test ever makes a network call or
holds a real-shaped webhook URL. SLACK_WEBHOOK_TEST_ONLY, pointing at a
hooks.slack.invalid-style fake value, follows the same convention as
tests/test_logging_setup.py's TEST_WEBHOOK.
"""

from datetime import UTC, datetime

import pytest

from topic_digest.config import SlackConfig
from topic_digest.models import (
    Article,
    BriefPoint,
    ConceptPost,
    Digest,
    StoryLabel,
    StorySummary,
    WeeklyBrief,
)
from topic_digest.slack_poster import (
    HEADER_TEXT_LIMIT,
    MAX_BLOCKS,
    SECTION_TEXT_LIMIT,
    build_payload,
    post_digest,
)

FAKE_WEBHOOK = "https://hooks.slack.invalid/services/T000/B000/FAKE"


@pytest.fixture(autouse=True)
def _webhook_env(monkeypatch):
    monkeypatch.setenv("SLACK_WEBHOOK_TEST_ONLY", FAKE_WEBHOOK)


def _slack_config(**overrides) -> SlackConfig:
    defaults = dict(
        webhook_env="SLACK_WEBHOOK_TEST_ONLY", username="Test Bot", icon_emoji=":robot_face:"
    )
    defaults.update(overrides)
    return SlackConfig(**defaults)


def _article(**overrides) -> Article:
    defaults = dict(
        title="A Quantum Headline",
        url="https://example.invalid/articles/quantum-headline",
        published_at=datetime(2026, 10, 18, tzinfo=UTC),
        publisher="Example Wire",
        snippet="A snippet.",
        body="",
    )
    defaults.update(overrides)
    return Article(**defaults)


def _story(**overrides) -> StorySummary:
    defaults = dict(
        article=_article(), topic="quantum", summary="A clean summary.", decoder_terms=[],
        degraded=False,
    )
    defaults.update(overrides)
    return StorySummary(**defaults)


def _digest(**overrides) -> Digest:
    defaults = dict(
        topic_id="quantum",
        topic_name="Quantum Computing",
        generated_at=datetime(2026, 10, 19, tzinfo=UTC),
        stories=[_story()],
        concept_post=None,
    )
    defaults.update(overrides)
    return Digest(**defaults)


class _FakeResponse:
    def __init__(self, status_code: int = 200, text: str = "ok") -> None:
        self.status_code = status_code
        self.text = text

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"simulated HTTP {self.status_code}")


def _patch_post(
    monkeypatch, status_code: int = 200, capture: dict | None = None, text: str = "ok"
):
    def fake_post(url, json=None, timeout=None):
        if capture is not None:
            capture["url"] = url
            capture["json"] = json
            capture["timeout"] = timeout
        return _FakeResponse(status_code, text)

    monkeypatch.setattr("topic_digest.slack_poster.requests.post", fake_post)


class TestPostDigestSkipsWhenEmpty:
    def test_empty_digest_is_not_posted(self, monkeypatch, caplog):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        digest = _digest(stories=[], concept_post=None)

        with caplog.at_level("INFO"):
            result = post_digest(digest, _slack_config())

        assert capture == {}
        assert result is False
        assert any("nothing to post" in r.getMessage().lower() for r in caplog.records)


class TestPostDigestRequestShape:
    def test_webhook_url_is_read_from_the_configured_env_var(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        post_digest(_digest(), _slack_config())
        assert capture["url"] == FAKE_WEBHOOK

    def test_payload_includes_username_and_icon_emoji(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        post_digest(_digest(), _slack_config(username="Quantum Digest", icon_emoji=":atom:"))

        payload = capture["json"]
        assert payload["username"] == "Quantum Digest"
        assert payload["icon_emoji"] == ":atom:"

    def test_payload_has_a_header_block_with_topic_name(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        post_digest(_digest(topic_name="Quantum Computing"), _slack_config())

        blocks = capture["json"]["blocks"]
        header = blocks[0]
        assert header["type"] == "header"
        assert "Quantum Computing" in header["text"]["text"]

    def test_payload_has_one_section_block_per_story_linking_the_url(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        story_a = _story(article=_article(url="https://example.invalid/a", title="Story A"))
        story_b = _story(article=_article(url="https://example.invalid/b", title="Story B"))
        post_digest(_digest(stories=[story_a, story_b]), _slack_config())

        blocks = capture["json"]["blocks"]
        story_blocks = [b for b in blocks if b["type"] == "section"]
        texts = [b["text"]["text"] for b in story_blocks]
        assert any("https://example.invalid/a" in t and "Story A" in t for t in texts)
        assert any("https://example.invalid/b" in t and "Story B" in t for t in texts)

    def test_story_summary_text_appears_in_its_block(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        story = _story(summary="This is the story summary text.")
        post_digest(_digest(stories=[story]), _slack_config())

        blocks = capture["json"]["blocks"]
        assert any(
            "This is the story summary text." in b.get("text", {}).get("text", "")
            for b in blocks
        )

    def test_degraded_story_gets_a_visual_marker_non_degraded_does_not(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        degraded = _story(
            article=_article(url="https://example.invalid/degraded"), degraded=True
        )
        healthy = _story(article=_article(url="https://example.invalid/healthy"), degraded=False)
        post_digest(_digest(stories=[degraded, healthy]), _slack_config())

        blocks = capture["json"]["blocks"]
        degraded_text = next(
            b["text"]["text"] for b in blocks if "example.invalid/degraded" in b["text"]["text"]
        )
        healthy_text = next(
            b["text"]["text"] for b in blocks if "example.invalid/healthy" in b["text"]["text"]
        )
        assert degraded_text != healthy_text.replace("healthy", "degraded")
        assert "thin" in degraded_text.lower() or "early" in degraded_text.lower()

    def test_payload_includes_a_divider(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        post_digest(_digest(), _slack_config())

        blocks = capture["json"]["blocks"]
        assert any(b["type"] == "divider" for b in blocks)

    def test_concept_post_section_includes_title_and_body_when_present(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        concept_post = ConceptPost(slug="a", title="What Is a Qubit?", body="A qubit is...")
        post_digest(_digest(concept_post=concept_post), _slack_config())

        blocks = capture["json"]["blocks"]
        assert any(
            "What Is a Qubit?" in b.get("text", {}).get("text", "")
            and "A qubit is..." in b.get("text", {}).get("text", "")
            for b in blocks
        )

    def test_no_concept_section_when_concept_post_is_none(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        post_digest(_digest(concept_post=None), _slack_config())

        blocks = capture["json"]["blocks"]
        assert len(blocks) == 1 + len(_digest().stories) + 1  # header + stories + divider


def _lesson_text(monkeypatch, body: str) -> str:
    capture: dict = {}
    _patch_post(monkeypatch, capture=capture)
    concept_post = ConceptPost(slug="a", title="T", body=body)
    post_digest(_digest(stories=[], concept_post=concept_post), _slack_config())
    return "\n".join(_section_texts(capture))


class TestModelTextIsConvertedToSlackFormatting:
    """Gemini writes Markdown; Slack's mrkdwn spells bold, bullets and
    headings differently, so unconverted text shows stray ** and ##."""

    def test_double_asterisk_bold_becomes_slack_bold(self, monkeypatch):
        text = _lesson_text(monkeypatch, "A **qubit** is not a coin.")
        assert "A *qubit* is not a coin." in text

    def test_single_asterisk_italic_becomes_slack_italic(self, monkeypatch):
        text = _lesson_text(monkeypatch, "It is *genuinely* different.")
        assert "It is _genuinely_ different." in text

    def test_heading_becomes_a_bold_line(self, monkeypatch):
        text = _lesson_text(monkeypatch, "## Why it matters\nBecause.")
        assert "*Why it matters*\nBecause." in text

    def test_bullets_become_slack_bullets(self, monkeypatch):
        text = _lesson_text(monkeypatch, "* first\n- second")
        assert "• first\n• second" in text

    def test_model_text_cannot_inject_slack_links_or_mentions(self, monkeypatch):
        text = _lesson_text(monkeypatch, "See <https://evil.invalid|this> & <!here>")
        assert "<https://evil.invalid" not in text
        assert "<!here>" not in text
        assert "&lt;!here&gt;" in text
        assert "&amp;" in text


def _story_text(capture: dict, url: str) -> str:
    texts = [b.get("text", {}).get("text", "") for b in capture["json"]["blocks"]]
    return next(text for text in texts if url in text)


class TestPostDigestStoryLabels:
    def test_label_sits_on_the_headline_line(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        story = _story(label=StoryLabel(label="Bullish", reason="A contract adds revenue."))
        post_digest(_digest(stories=[story]), _slack_config())

        headline_line = _story_text(capture, story.article.url).split("\n")[0]
        assert story.article.title in headline_line
        assert "Bullish" in headline_line

    def test_reason_is_left_out_to_keep_the_post_short(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        story = _story(label=StoryLabel(label="Bullish", reason="A contract adds revenue."))
        post_digest(_digest(stories=[story]), _slack_config())

        assert "A contract adds revenue." not in str(capture["json"])

    def test_story_text_is_unchanged_by_a_label(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        story = _story(
            summary="The source's own snippet.",
            label=StoryLabel(label="Neutral", reason="No clear signal."),
        )
        post_digest(_digest(stories=[story]), _slack_config())

        assert "\nThe source's own snippet." in _story_text(capture, story.article.url)

    def test_unlabeled_story_renders_without_a_label_or_reason(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        story = _story(summary="Just the summary.")
        post_digest(_digest(stories=[story]), _slack_config())

        text = _story_text(capture, story.article.url)
        assert text == f"*<{story.article.url}|{story.article.title}>*\nJust the summary."



STORY_A = _story(
    article=_article(url="https://example.invalid/a", title="Story A"),
    summary="Snippet of story A.",
    label=StoryLabel(label="Bullish", reason="Good news."),
)
STORY_B = _story(
    article=_article(url="https://example.invalid/b", title="Story B", publisher="Other Wire"),
    summary="Snippet of story B.",
)
BRIEF = WeeklyBrief(
    points=(
        BriefPoint(text="Story A's company won a contract.", sources=(0,)),
        BriefPoint(text="Both point the same way.", sources=(0, 1)),
        BriefPoint(text="Funding stayed quiet.", sources=()),
    ),
)


def _brief_digest(**overrides) -> Digest:
    defaults = dict(
        stories=[STORY_A, STORY_B],
        brief=BRIEF,
        concept_post=ConceptPost(slug="a", title="What Is a Qubit?", body="A qubit is..."),
    )
    defaults.update(overrides)
    return _digest(**defaults)


class TestPostDigestWithABrief:
    """With a brief, the post is: brief, numbered links to read more, lesson."""

    def test_brief_comes_right_after_the_header(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        post_digest(_brief_digest(), _slack_config())

        brief_text = capture["json"]["blocks"][1]["text"]["text"]
        assert brief_text.startswith("*The week in brief*\n• Story A's")
        assert "• Story A's company won a contract. [1]" in brief_text
        assert "• Both point the same way. [1, 2]" in brief_text
        assert "• Funding stayed quiet.\n" in brief_text + "\n"

    def test_read_more_lists_each_story_as_a_numbered_link(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        post_digest(_brief_digest(), _slack_config())

        read_more = capture["json"]["blocks"][2]["text"]["text"]
        assert read_more.startswith("*Read more*\n")
        assert "1. <https://example.invalid/a|Story A> (Example Wire) [Bullish]" in read_more
        assert "2. <https://example.invalid/b|Story B> (Other Wire)" in read_more

    def test_snippets_are_left_out_because_the_brief_covers_them(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        post_digest(_brief_digest(), _slack_config())

        payload = str(capture["json"])
        assert "Snippet of story A." not in payload
        assert "Snippet of story B." not in payload

    def test_lesson_follows_a_divider_after_the_links(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        post_digest(_brief_digest(), _slack_config())

        blocks = capture["json"]["blocks"]
        assert blocks[3]["type"] == "divider"
        assert blocks[4]["text"]["text"].startswith("*What Is a Qubit?*")

    def test_brief_text_is_escaped_and_converted_to_slack_formatting(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        brief = WeeklyBrief(
            points=(
                BriefPoint(text="**IonQ** & <!here>", sources=(0,)),
                BriefPoint(text="See <https://evil.invalid|this>.", sources=(0,)),
            ),
        )
        post_digest(_brief_digest(brief=brief), _slack_config())

        brief_text = capture["json"]["blocks"][1]["text"]["text"]
        assert "*IonQ* &amp; &lt;!here&gt;" in brief_text
        assert "<https://evil.invalid" not in brief_text

    def test_brief_is_its_title_and_one_bullet_per_point(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        brief = WeeklyBrief(points=(BriefPoint(text="Only point.", sources=(0,)),))
        post_digest(_brief_digest(brief=brief), _slack_config())

        brief_text = capture["json"]["blocks"][1]["text"]["text"]
        assert brief_text == "*The week in brief*\n• Only point. [1]"


def _section_texts(capture: dict) -> list[str]:
    return [b["text"]["text"] for b in capture["json"]["blocks"] if b["type"] == "section"]


class TestPostDigestStaysWithinSlackLimits:
    """Slack rejects the whole message (HTTP 400) if any one block breaks a limit.

    The 2026-12-04 Weekly Digest run failed this way: the lesson is free
    model text with no length cap, posted as one section block.
    """

    def test_long_lesson_is_split_across_sections_that_each_fit(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        paragraphs = [f"Paragraph {i}. " + "word " * 150 for i in range(10)]
        concept_post = ConceptPost(slug="a", title="What Is a Qubit?", body="\n\n".join(paragraphs))
        post_digest(_digest(stories=[], concept_post=concept_post), _slack_config())

        texts = _section_texts(capture)
        assert len(texts) > 1
        assert all(len(text) <= SECTION_TEXT_LIMIT for text in texts)
        assert texts[0].startswith("*What Is a Qubit?*")
        joined = "\n\n".join(texts)
        assert all(f"Paragraph {i}." in joined for i in range(10))
        assert joined.count("word") == 1500

    def test_a_split_lands_between_paragraphs_when_one_fits(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        first, second = "A" * 2000, "B" * 2000
        concept_post = ConceptPost(slug="a", title="T", body=f"{first}\n\n{second}")
        post_digest(_digest(stories=[], concept_post=concept_post), _slack_config())

        texts = _section_texts(capture)
        assert texts[0].endswith(first)
        assert texts[1] == second

    def test_one_unbroken_run_longer_than_the_limit_is_cut_hard(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        concept_post = ConceptPost(slug="a", title="T", body="x" * 7000)
        post_digest(_digest(stories=[], concept_post=concept_post), _slack_config())

        texts = _section_texts(capture)
        assert all(len(text) <= SECTION_TEXT_LIMIT for text in texts)
        assert "".join(texts).count("x") == 7000

    def test_long_story_snippet_is_split_too(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        story = _story(summary="snippet " * 700)
        post_digest(_digest(stories=[story]), _slack_config())

        assert all(len(text) <= SECTION_TEXT_LIMIT for text in _section_texts(capture))

    def test_header_text_is_cut_to_slacks_limit(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        post_digest(_digest(topic_name="Q" * 200), _slack_config())

        header = capture["json"]["blocks"][0]
        assert len(header["text"]["text"]) <= HEADER_TEXT_LIMIT

    def test_block_count_is_capped_and_the_cut_is_logged(self, monkeypatch, caplog):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        stories = [
            _story(article=_article(url=f"https://example.invalid/{i}", title=f"Story {i}"))
            for i in range(60)
        ]
        with caplog.at_level("WARNING"):
            post_digest(_digest(stories=stories), _slack_config())

        assert len(capture["json"]["blocks"]) <= MAX_BLOCKS
        assert any("block" in r.getMessage().lower() for r in caplog.records)

    def test_payload_has_plain_text_for_notifications(self, monkeypatch):
        """Slack shows top-level text in notifications and where blocks can't render."""
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        post_digest(_digest(topic_name="Quantum Computing"), _slack_config())

        assert "Quantum Computing" in capture["json"]["text"]

    def test_feed_text_cannot_inject_slack_links_or_mentions(self, monkeypatch):
        """Titles and snippets come from third-party feeds."""
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        story = _story(
            article=_article(title="Q&A <!channel>"),
            summary="See <https://evil.invalid|this> & <!here>",
        )
        post_digest(_digest(stories=[story]), _slack_config())

        text = _story_text(capture, story.article.url)
        assert "<!channel>" not in text
        assert "<!here>" not in text
        assert "<https://evil.invalid" not in text
        assert "Q&amp;A &lt;!channel&gt;" in text


class TestPostDigestErrorHandling:
    def test_non_2xx_response_raises(self, monkeypatch):
        _patch_post(monkeypatch, status_code=500)
        with pytest.raises(RuntimeError):
            post_digest(_digest(), _slack_config())

    def test_rejected_post_logs_slacks_status_and_reason(self, monkeypatch, caplog):
        """Slack names the problem in the response body (e.g. invalid_blocks);
        without it in the log, a failed run only says "400 Bad Request"."""
        _patch_post(monkeypatch, status_code=400, text="invalid_blocks")
        with caplog.at_level("ERROR"), pytest.raises(RuntimeError):
            post_digest(_digest(), _slack_config())

        messages = [r.getMessage() for r in caplog.records]
        assert any("400" in m and "invalid_blocks" in m for m in messages)
        assert all(FAKE_WEBHOOK not in m for m in messages)

    def test_returns_true_on_success(self, monkeypatch):
        _patch_post(monkeypatch, status_code=200)
        assert post_digest(_digest(), _slack_config()) is True


class TestPostDigestNeverLogsTheWebhook:
    def test_webhook_url_never_appears_in_log_output(self, monkeypatch, caplog):
        _patch_post(monkeypatch)
        with caplog.at_level("DEBUG"):
            post_digest(_digest(), _slack_config())

        for record in caplog.records:
            assert FAKE_WEBHOOK not in record.getMessage()


class TestBuildPayload:
    """A preview prints this payload instead of posting it, so it has to be
    exactly what post_digest sends, and it never needs the webhook."""

    def test_is_exactly_what_post_digest_sends(self, monkeypatch):
        capture: dict = {}
        _patch_post(monkeypatch, capture=capture)
        digest = _brief_digest()

        post_digest(digest, _slack_config())

        assert build_payload(digest, _slack_config()) == capture["json"]

    def test_needs_no_webhook(self, monkeypatch):
        monkeypatch.delenv("SLACK_WEBHOOK_TEST_ONLY")
        assert build_payload(_brief_digest(), _slack_config())["blocks"]

    def test_empty_digest_has_no_payload(self):
        assert build_payload(_digest(stories=[], concept_post=None), _slack_config()) is None


class TestHeader:
    def test_date_reads_naturally_with_no_leading_zero(self):
        payload = build_payload(
            _digest(generated_at=datetime(2026, 12, 4, tzinfo=UTC)), _slack_config()
        )

        assert payload["blocks"][0]["text"]["text"] == "Quantum Computing: December 4, 2026"
        assert payload["text"] == "Quantum Computing: December 4, 2026"

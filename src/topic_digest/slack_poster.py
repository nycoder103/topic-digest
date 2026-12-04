"""Posts a Digest to Slack as a Block Kit message via an incoming webhook.

The webhook URL is a credential: it's read from `os.environ[...]` inline,
in the same expression that calls requests.post(), and never assigned to a
variable that outlives that call. topic_digest.logging_setup's redaction is
only a backstop for an HTTP library embedding the URL in an exception
message; the primary defense is this function never giving the URL
anywhere else to leak from.
"""

import logging
import os
import re

import requests

from topic_digest.config import SlackConfig
from topic_digest.models import ConceptPost, Digest, StorySummary, WeeklyBrief

logger = logging.getLogger(__name__)

_DEGRADED_MARKER = "_(early/thin report)_"

# Slack's Block Kit limits. Breaking any one of them makes Slack reject the
# whole message with HTTP 400, so every block is built to stay inside them.
SECTION_TEXT_LIMIT = 3000
HEADER_TEXT_LIMIT = 150
MAX_BLOCKS = 50

# How much of Slack's error body to log on a rejected post. Slack names the
# problem there (e.g. "invalid_blocks"); the body never contains the URL.
_ERROR_BODY_CHARS = 300


def _title_line(digest: Digest) -> str:
    return f"{digest.topic_name}: {digest.generated_at.strftime('%B %d, %Y')}"


def _cap(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _header_block(digest: Digest) -> dict:
    return {
        "type": "header",
        "text": {"type": "plain_text", "text": _cap(_title_line(digest), HEADER_TEXT_LIMIT)},
    }


def _split_text(text: str, limit: int = SECTION_TEXT_LIMIT) -> list[str]:
    """Split text into pieces of at most `limit` characters.

    Cuts at the last paragraph break that fits, else the last line break,
    else the last space, and only cuts mid-word for a run with no break at
    all. Whitespace at a cut is dropped; nothing else is.
    """
    pieces = []
    while len(text) > limit:
        cut = -1
        for separator in ("\n\n", "\n", " "):
            cut = text.rfind(separator, 0, limit + 1)
            if cut > 0:
                break
        if cut <= 0:
            cut = limit
        pieces.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    pieces.append(text)
    return pieces


def _section_blocks(text: str) -> list[dict]:
    return [
        {"type": "section", "text": {"type": "mrkdwn", "text": piece}}
        for piece in _split_text(text)
    ]


def _escape_mrkdwn(text: str) -> str:
    """Escape the three characters Slack treats as control sequences in mrkdwn.

    Applied to every piece of text that came from a feed or a model:
    unescaped, a title or reply containing `<https://...|...>` or `<!here>`
    would render as a link or ping the channel.
    """
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


_HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
_BULLET = re.compile(r"^(\s*)[*-]\s+", re.MULTILINE)
_BOLD = re.compile(r"\*\*(\S(?:.*?\S)?)\*\*|__(\S(?:.*?\S)?)__")
_ITALIC = re.compile(r"(?<![*\w])\*(\S(?:.*?\S)?)\*(?![*\w])")
_BOLD_MARK = "\x00"


def _mrkdwn_from_model(text: str) -> str:
    """Escape model-written Markdown and convert it to Slack's mrkdwn.

    Gemini writes **bold**, *italic*, `## headings` and `* bullets`; Slack
    spells those *bold*, _italic_ and has no headings or list syntax, so
    unconverted text shows stray symbols. Links are left as plain text on
    purpose: a model reply is written from feed text and shouldn't be able
    to add a clickable link of its own.
    """
    text = _escape_mrkdwn(text)
    text = _HEADING.sub(lambda m: f"{_BOLD_MARK}{m.group(1).strip('*_ ')}{_BOLD_MARK}", text)
    text = _BULLET.sub(lambda m: f"{m.group(1)}• ", text)
    text = _BOLD.sub(lambda m: f"{_BOLD_MARK}{m.group(1) or m.group(2)}{_BOLD_MARK}", text)
    text = _ITALIC.sub(lambda m: f"_{m.group(1)}_", text)
    return text.replace(_BOLD_MARK, "*")


def _label(story: StorySummary) -> str:
    return f" [{_escape_mrkdwn(story.label.label)}]" if story.label else ""


def _brief_blocks(brief: WeeklyBrief) -> list[dict]:
    """The overview, then one bullet per point with its story numbers, e.g. [1, 2]."""
    lines = ["*The week in brief*"]
    if brief.overview:
        lines.append(_mrkdwn_from_model(brief.overview))
        if brief.points:
            lines.append("")
    for point in brief.points:
        refs = f" [{', '.join(str(i + 1) for i in point.sources)}]" if point.sources else ""
        lines.append(f"• {_mrkdwn_from_model(point.text)}{refs}")
    return _section_blocks("\n".join(lines))


def _read_more_blocks(stories: list[StorySummary]) -> list[dict]:
    """One numbered line per story: its link, publisher and tag, but no snippet."""
    lines = ["*Read more*"]
    for number, story in enumerate(stories, start=1):
        article = story.article
        title = _escape_mrkdwn(article.title)
        publisher = f" ({_escape_mrkdwn(article.publisher)})" if article.publisher.strip() else ""
        lines.append(f"{number}. <{article.url}|{title}>{publisher}{_label(story)}")
    return _section_blocks("\n".join(lines))


def _story_blocks(story: StorySummary) -> list[dict]:
    """A story on its own, with its snippet: the layout when there's no brief."""
    marker = f" {_DEGRADED_MARKER}" if story.degraded else ""
    title = _escape_mrkdwn(story.article.title)
    headline = f"*<{story.article.url}|{title}>*{_label(story)}{marker}"
    return _section_blocks(f"{headline}\n{_escape_mrkdwn(story.summary)}")


def _concept_blocks(concept_post: ConceptPost) -> list[dict]:
    title = _escape_mrkdwn(concept_post.title)
    return _section_blocks(f"*{title}*\n{_mrkdwn_from_model(concept_post.body)}")


def _build_blocks(digest: Digest) -> list[dict]:
    blocks = [_header_block(digest)]
    if digest.brief is not None:
        blocks.extend(_brief_blocks(digest.brief))
        if digest.stories:
            blocks.extend(_read_more_blocks(digest.stories))
    else:
        for story in digest.stories:
            blocks.extend(_story_blocks(story))
    blocks.append({"type": "divider"})
    if digest.concept_post is not None:
        blocks.extend(_concept_blocks(digest.concept_post))
    if len(blocks) > MAX_BLOCKS:
        logger.warning(
            "Digest has %s blocks, over Slack's limit of %s; dropping the last %s",
            len(blocks),
            MAX_BLOCKS,
            len(blocks) - MAX_BLOCKS,
        )
        blocks = blocks[:MAX_BLOCKS]
    return blocks


def build_payload(digest: Digest, slack: SlackConfig) -> dict | None:
    """The Slack message for `digest`, or None if there's nothing to post.

    This is exactly what post_digest sends, and it never reads the webhook,
    so a preview can print it without the webhook being set at all.
    """
    if digest.is_empty:
        return None
    return {
        "username": slack.username,
        "icon_emoji": slack.icon_emoji,
        "text": _title_line(digest),
        "blocks": _build_blocks(digest),
    }


def post_digest(digest: Digest, slack: SlackConfig) -> bool:
    """POST digest to Slack, or skip and return False if there's nothing to post.

    Raises on a non-2xx response from Slack. Returns True once the POST has
    succeeded.
    """
    payload = build_payload(digest, slack)
    if payload is None:
        logger.info("Digest for topic '%s' has nothing to post; skipping", digest.topic_id)
        return False

    response = requests.post(os.environ[slack.webhook_env], json=payload, timeout=30)
    if response.status_code >= 300:
        logger.error(
            "Slack rejected the digest for topic '%s': HTTP %s, %s",
            digest.topic_id,
            response.status_code,
            response.text[:_ERROR_BODY_CHARS],
        )
    response.raise_for_status()
    logger.info("Posted digest for topic '%s' to Slack", digest.topic_id)
    return True

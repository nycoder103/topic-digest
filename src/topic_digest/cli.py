"""Command-line entry point for topic-digest.

`topic-digest run <config path>` runs the full pipeline for one topic:
fetch -> filter -> assemble stories -> write the weekly brief (if the topic
enables weekly_brief) -> pick/generate this week's concept post ->
assemble into a Digest, keeping the stories the brief cites (or the newest
ones without a brief) -> label those stories (if the topic enables
story_labels) -> post to Slack. This is a single-topic
MVP; iterating over several topics in one run is out of scope here and can
be added later as a thin loop around `run()` without changing it.
"""

import argparse
import json
import logging
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from topic_digest.concept_track import build_concept_post
from topic_digest.config import ConfigError, TopicConfig, load_topic
from topic_digest.filtering import filter_articles
from topic_digest.logging_setup import configure_logging
from topic_digest.models import ConceptPost, Digest, StorySummary, WeeklyBrief
from topic_digest.slack_poster import build_payload, post_digest

# Imported for their registration side effect only: each module registers
# itself with topic_digest.sources under the adapter name a topic config
# names in source.adapter.
from topic_digest.sources import alpha_vantage, build, yahoo_finance  # noqa: F401
from topic_digest.story_assembly import assemble_story
from topic_digest.story_labeling import label_stories
from topic_digest.weekly_brief import cite_stories, write_brief

logger = logging.getLogger(__name__)


def newest_first(stories: list[StorySummary]) -> list[StorySummary]:
    return sorted(stories, key=lambda story: story.article.published_at, reverse=True)


def assemble_digest(
    topic_config: TopicConfig,
    stories: list[StorySummary],
    concept_post: ConceptPost | None,
    generated_at: datetime,
    brief: WeeklyBrief | None = None,
) -> Digest:
    """Combine this week's stories, brief and concept post into one Digest.

    Stories are ordered most-recent-first. Without a brief, the first
    `topic_config.digest.max_stories` are kept. With one, the stories it
    cites are kept instead (see weekly_brief.cite_stories), so `brief`'s
    sources must index into `stories` in that most-recent-first order.
    """
    ordered = newest_first(stories)
    max_stories = topic_config.digest.max_stories
    if brief is None:
        kept = ordered[:max_stories]
    else:
        brief, kept = cite_stories(brief, ordered, max_stories)
    return Digest(
        topic_id=topic_config.topic.id,
        topic_name=topic_config.topic.name,
        generated_at=generated_at,
        stories=kept,
        concept_post=concept_post,
        brief=brief,
    )


def run(config_path: str, preview: bool = False) -> None:
    """Run the full pipeline for one topic's config file.

    With `preview`, everything runs for real except the last step: the
    Slack message is printed to stdout as JSON instead of being posted, and
    the webhook is never read.
    """
    configure_logging()
    topic_config = load_topic(config_path)

    source = build(
        topic_config.source.adapter, topic_config.source.options, Path(config_path).parent
    )
    now = datetime.now(UTC)
    since = now - timedelta(days=topic_config.digest.lookback_days)

    articles = source.fetch(since)
    logger.info("Fetched %s article(s) for topic '%s'", len(articles), topic_config.topic.id)

    filtered = filter_articles(articles, topic_config.relevance)
    logger.info("%s article(s) passed the relevance filter", len(filtered))

    stories = newest_first(
        [assemble_story(article, topic_config.topic.id) for article in filtered]
    )
    # The brief reads the whole week, not just the stories that get posted:
    # which stories to link is decided by what the brief cites.
    brief = write_brief(stories, topic_config.weekly_brief, topic_config.topic, topic_config.llm)

    concept_post = build_concept_post(
        topic_config.concept_track, topic_config.llm, topic_config.topic.name, now.date()
    )

    digest = assemble_digest(topic_config, stories, concept_post, now, brief)
    # Labeled after truncation to max_stories, so the one labeling call only
    # covers stories that will actually be posted.
    digest = replace(
        digest,
        stories=label_stories(digest.stories, topic_config.story_labels, topic_config.llm),
    )
    if preview:
        payload = build_payload(digest, topic_config.slack)
        if payload is None:
            logger.info("Digest for topic '%s' has nothing to post", topic_config.topic.id)
        else:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        logger.info("Preview only: nothing was posted to Slack")
        return
    post_digest(digest, topic_config.slack)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="topic-digest")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run", help="Fetch, filter, assemble, and post one topic's weekly digest."
    )
    run_parser.add_argument("config_path", help="Path to the topic's YAML config file.")
    run_parser.add_argument(
        "--preview",
        action="store_true",
        help="Print the Slack message as JSON instead of posting it.",
    )

    args = parser.parse_args(argv)

    if args.command == "run":
        try:
            run(args.config_path, preview=args.preview)
        except ConfigError as exc:
            print(f"topic-digest: {exc}", file=sys.stderr)
            raise SystemExit(1) from None


if __name__ == "__main__":
    main()

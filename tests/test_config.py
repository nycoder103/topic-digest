"""Tests for topic config loading and validation.

`load_topic` is the only place a topic's raw YAML gets turned into typed,
trusted data, so these tests lean hardest on the two failure modes that
matter most: a broken or ambiguous syllabus, and a Slack webhook URL pasted
into a public repo instead of referenced by environment variable name.
"""

from datetime import date
from pathlib import Path

import pytest
import yaml

from topic_digest.config import ConfigError, TickerEntry, TopicConfig, load_tickers, load_topic

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def _valid_config() -> dict:
    return {
        "topic": {
            "id": "example-topic",
            "name": "Example Topic",
            "audience": "engineers",
        },
        "source": {
            "adapter": "rss",
            "options": {"feed_urls": ["https://example.com/feed.xml"]},
        },
        "relevance": {
            "keywords": ["example"],
            "exclude_keywords": ["sponsored"],
            "min_body_chars": 200,
        },
        "digest": {
            "lookback_days": 7,
            "max_stories": 5,
            "summary_sentences": 3,
            "decoder_terms": 2,
            "taxonomy": ["patterns"],
        },
        "concept_track": {
            "enabled": True,
            "start_date": date(2026, 1, 1),
            "syllabus": [
                {"slug": "lesson-one", "title": "Lesson One", "prompt": "Explain lesson one."},
                {"slug": "lesson-two", "title": "Lesson Two", "prompt": "Explain lesson two."},
            ],
        },
        "llm": {
            "provider": "google",
            "model": "gemini-2.5-flash",
            "api_key_env": "GEMINI_API_KEY",
            "max_retries": 3,
        },
        "slack": {
            "webhook_env": "SLACK_WEBHOOK_EXAMPLE",
            "username": "Example Bot",
            "icon_emoji": ":robot_face:",
        },
    }


def _write_config(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "topic.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


class TestLoadTopicValid:
    def test_loads_a_fully_populated_config(self, tmp_path):
        path = _write_config(tmp_path, _valid_config())
        config = load_topic(path)

        assert isinstance(config, TopicConfig)
        assert config.topic.id == "example-topic"
        assert config.source.adapter == "rss"
        assert config.source.options == {"feed_urls": ["https://example.com/feed.xml"]}
        assert config.relevance.min_body_chars == 200
        assert config.digest.taxonomy == ["patterns"]
        assert [lesson.slug for lesson in config.concept_track.syllabus] == [
            "lesson-one",
            "lesson-two",
        ]
        assert config.concept_track.start_date == date(2026, 1, 1)
        assert config.llm.provider == "google"
        assert config.slack.username == "Example Bot"

    def test_options_defaults_to_empty_dict_when_omitted(self, tmp_path):
        data = _valid_config()
        del data["source"]["options"]
        config = load_topic(_write_config(tmp_path, data))
        assert config.source.options == {}

    def test_exclude_keywords_defaults_to_empty_list_when_omitted(self, tmp_path):
        data = _valid_config()
        del data["relevance"]["exclude_keywords"]
        config = load_topic(_write_config(tmp_path, data))
        assert config.relevance.exclude_keywords == []


class TestLoadTopicMissingKeys:
    @pytest.mark.parametrize(
        "section", ["topic", "source", "relevance", "digest", "concept_track", "llm", "slack"]
    )
    def test_missing_top_level_section_raises_config_error(self, tmp_path, section):
        data = _valid_config()
        del data[section]
        path = _write_config(tmp_path, data)

        with pytest.raises(ConfigError, match=section):
            load_topic(path)

    @pytest.mark.parametrize(
        ("section", "key"),
        [
            ("topic", "id"),
            ("topic", "name"),
            ("topic", "audience"),
            ("source", "adapter"),
            ("relevance", "keywords"),
            ("relevance", "min_body_chars"),
            ("digest", "lookback_days"),
            ("digest", "max_stories"),
            ("digest", "taxonomy"),
            ("concept_track", "enabled"),
            ("concept_track", "start_date"),
            ("llm", "provider"),
            ("llm", "api_key_env"),
            ("slack", "webhook_env"),
            ("slack", "username"),
        ],
    )
    def test_missing_nested_key_names_it_in_the_error(self, tmp_path, section, key):
        data = _valid_config()
        del data[section][key]
        path = _write_config(tmp_path, data)

        with pytest.raises(ConfigError, match=f"{section}.{key}"):
            load_topic(path)

    def test_missing_syllabus_lesson_field_names_it_in_the_error(self, tmp_path):
        data = _valid_config()
        del data["concept_track"]["syllabus"][0]["slug"]
        path = _write_config(tmp_path, data)

        with pytest.raises(ConfigError, match="slug"):
            load_topic(path)


class TestLoadTopicSemanticValidation:
    def test_duplicate_syllabus_slugs_raise_config_error(self, tmp_path):
        data = _valid_config()
        data["concept_track"]["syllabus"][1]["slug"] = data["concept_track"]["syllabus"][0][
            "slug"
        ]
        path = _write_config(tmp_path, data)

        with pytest.raises(ConfigError, match="lesson-one"):
            load_topic(path)

    def test_webhook_env_holding_a_url_is_rejected(self, tmp_path):
        data = _valid_config()
        data["slack"]["webhook_env"] = "https://hooks.slack.com/services/T000/B000/xxxxxxxx"
        path = _write_config(tmp_path, data)

        with pytest.raises(ConfigError, match="https://"):
            load_topic(path)

    def test_webhook_env_as_a_plain_variable_name_is_accepted(self, tmp_path):
        data = _valid_config()
        data["slack"]["webhook_env"] = "SLACK_WEBHOOK_URL"
        config = load_topic(_write_config(tmp_path, data))
        assert config.slack.webhook_env == "SLACK_WEBHOOK_URL"

    def test_start_date_written_as_an_unquoted_yaml_date_is_accepted(self, tmp_path):
        """An unquoted `2026-01-01` in YAML parses to datetime.date before it
        ever reaches this module; from_dict must accept that native type,
        not just a string.
        """
        data = _valid_config()
        data["concept_track"]["start_date"] = date(2026, 3, 15)
        config = load_topic(_write_config(tmp_path, data))
        assert config.concept_track.start_date == date(2026, 3, 15)

    def test_start_date_written_as_a_quoted_iso_string_is_accepted(self, tmp_path):
        data = _valid_config()
        data["concept_track"]["start_date"] = "2026-03-15"
        config = load_topic(_write_config(tmp_path, data))
        assert config.concept_track.start_date == date(2026, 3, 15)

    def test_unparseable_start_date_raises_config_error(self, tmp_path):
        data = _valid_config()
        data["concept_track"]["start_date"] = "not-a-date"
        path = _write_config(tmp_path, data)

        with pytest.raises(ConfigError, match="concept_track.start_date"):
            load_topic(path)


def _story_labels(**overrides) -> dict:
    section = {
        "enabled": True,
        "labels": ["Bullish", "Neutral", "Bearish"],
        "prompt": "Judge the likely read for the companies named in each story.",
    }
    section.update(overrides)
    return section


class TestStoryLabelsSection:
    def test_absent_section_means_labeling_is_disabled(self, tmp_path):
        config = load_topic(_write_config(tmp_path, _valid_config()))
        assert config.story_labels.enabled is False
        assert config.story_labels.labels == []

    def test_enabled_section_is_parsed(self, tmp_path):
        data = _valid_config()
        data["story_labels"] = _story_labels()
        config = load_topic(_write_config(tmp_path, data))

        assert config.story_labels.enabled is True
        assert config.story_labels.labels == ["Bullish", "Neutral", "Bearish"]
        assert "companies named" in config.story_labels.prompt

    def test_disabled_section_needs_no_labels_or_prompt(self, tmp_path):
        data = _valid_config()
        data["story_labels"] = {"enabled": False}
        config = load_topic(_write_config(tmp_path, data))
        assert config.story_labels.enabled is False

    @pytest.mark.parametrize("key", ["enabled", "labels", "prompt"])
    def test_missing_key_when_enabled_names_it_in_the_error(self, tmp_path, key):
        data = _valid_config()
        section = _story_labels()
        del section[key]
        data["story_labels"] = section

        with pytest.raises(ConfigError, match=f"story_labels.{key}"):
            load_topic(_write_config(tmp_path, data))

    def test_empty_label_list_is_rejected(self, tmp_path):
        data = _valid_config()
        data["story_labels"] = _story_labels(labels=[])

        with pytest.raises(ConfigError, match="story_labels.labels"):
            load_topic(_write_config(tmp_path, data))

    def test_duplicate_labels_ignoring_case_are_rejected(self, tmp_path):
        """Model output is matched to labels case-insensitively, so two
        labels differing only in case would be indistinguishable."""
        data = _valid_config()
        data["story_labels"] = _story_labels(labels=["Bullish", "bullish", "Bearish"])

        with pytest.raises(ConfigError, match="(?i)bullish"):
            load_topic(_write_config(tmp_path, data))


def _weekly_brief(**overrides) -> dict:
    section = {
        "enabled": True,
        "prompt": "Say what this week's news adds up to for someone learning the field.",
    }
    section.update(overrides)
    return section


class TestWeeklyBriefSection:
    def test_absent_section_means_no_brief(self, tmp_path):
        config = load_topic(_write_config(tmp_path, _valid_config()))
        assert config.weekly_brief.enabled is False

    def test_enabled_section_is_parsed_with_three_points_by_default(self, tmp_path):
        data = _valid_config()
        data["weekly_brief"] = _weekly_brief()
        config = load_topic(_write_config(tmp_path, data))

        assert config.weekly_brief.enabled is True
        assert "adds up to" in config.weekly_brief.prompt
        assert config.weekly_brief.max_points == 3

    def test_max_points_can_be_set(self, tmp_path):
        data = _valid_config()
        data["weekly_brief"] = _weekly_brief(max_points=5)
        config = load_topic(_write_config(tmp_path, data))
        assert config.weekly_brief.max_points == 5

    def test_disabled_section_needs_no_prompt(self, tmp_path):
        data = _valid_config()
        data["weekly_brief"] = {"enabled": False}
        config = load_topic(_write_config(tmp_path, data))
        assert config.weekly_brief.enabled is False

    @pytest.mark.parametrize("key", ["enabled", "prompt"])
    def test_missing_key_when_enabled_names_it_in_the_error(self, tmp_path, key):
        data = _valid_config()
        section = _weekly_brief()
        del section[key]
        data["weekly_brief"] = section

        with pytest.raises(ConfigError, match=f"weekly_brief.{key}"):
            load_topic(_write_config(tmp_path, data))

    @pytest.mark.parametrize("bad", [0, 6, "3", True])
    def test_max_points_outside_one_to_five_is_rejected(self, tmp_path, bad):
        """A brief is meant to be read in a minute; more than five points stops being brief."""
        data = _valid_config()
        data["weekly_brief"] = _weekly_brief(max_points=bad)

        with pytest.raises(ConfigError, match="weekly_brief.max_points"):
            load_topic(_write_config(tmp_path, data))


class TestLoadTopicMalformedFile:
    def test_empty_file_raises_config_error(self, tmp_path):
        path = tmp_path / "empty.yaml"
        path.write_text("")

        with pytest.raises(ConfigError):
            load_topic(path)

    def test_non_mapping_top_level_raises_config_error(self, tmp_path):
        path = tmp_path / "list.yaml"
        path.write_text(yaml.safe_dump(["not", "a", "mapping"]))

        with pytest.raises(ConfigError):
            load_topic(path)


class TestRealConfigFiles:
    """Guards real topic configs under config/, not the schema itself.

    No example or demo file is kept here on purpose: a checked-in sample
    goes stale the moment the schema changes elsewhere and nobody notices,
    which is worse than no example at all. The schema itself is already
    fully exercised by the tests above; this just makes sure that whatever
    real topics land in config/ later keep loading in CI.
    """

    def test_every_config_file_loads_without_error(self):
        for path in sorted(CONFIG_DIR.glob("*.yaml")):
            load_topic(path)

    def test_quantum_topic_resolves_its_ticker_file(self):
        """First real ticker_file config; path resolution was only exercised
        against tmp_path fixtures before this, not a config that actually
        ships in config/.
        """
        config = load_topic(CONFIG_DIR / "quantum.yaml")
        entries = load_tickers(config.source.options, CONFIG_DIR)

        assert [entry.symbol for entry in entries] == ["IONQ", "RGTI", "QBTS", "QUBT"]

    def test_quantum_topic_fetches_from_a_source_needing_no_api_key(self):
        """Alpha Vantage's NEWS_SENTIMENT refuses free keys as a premium
        endpoint (seen live in the 2026-12-04 workflow run), so the quantum
        topic fetches from yahoo_finance, which takes no key.
        """
        config = load_topic(CONFIG_DIR / "quantum.yaml")
        assert config.source.adapter == "yahoo_finance"
        assert "api_key_env" not in config.source.options

    def test_quantum_topic_labels_stories_bullish_neutral_bearish(self):
        config = load_topic(CONFIG_DIR / "quantum.yaml")
        assert config.story_labels.enabled is True
        assert config.story_labels.labels == ["Bullish", "Neutral", "Bearish"]

    def test_quantum_topic_leads_with_a_weekly_brief(self):
        """The quantum digest is a weekly learning post: a short brief of the
        week's news, then links to read more."""
        config = load_topic(CONFIG_DIR / "quantum.yaml")
        assert config.weekly_brief.enabled is True
        assert config.weekly_brief.max_points <= 3


def _write_yaml(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data))
    return path


class TestLoadTickers:
    def test_inline_list_is_loaded(self, tmp_path):
        options = {
            "tickers": [
                {"symbol": "IONQ", "name": "IonQ", "category": "quantum"},
                {"symbol": "RGTI", "name": "Rigetti Computing"},
            ]
        }

        entries = load_tickers(options, tmp_path)

        assert entries == [
            TickerEntry(symbol="IONQ", name="IonQ", category="quantum"),
            TickerEntry(symbol="RGTI", name="Rigetti Computing"),
        ]

    def test_file_reference_is_loaded(self, tmp_path):
        _write_yaml(
            tmp_path / "tickers.yaml",
            {"tickers": [{"symbol": "IONQ", "name": "IonQ"}]},
        )
        options = {"tickers_file": "tickers.yaml"}

        entries = load_tickers(options, tmp_path)

        assert entries == [TickerEntry(symbol="IONQ", name="IonQ")]

    def test_relative_path_resolves_against_config_dir_not_cwd(self, tmp_path, monkeypatch):
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _write_yaml(
            config_dir / "tickers" / "quantum.yaml",
            {"tickers": [{"symbol": "IONQ", "name": "IonQ"}]},
        )
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)

        entries = load_tickers({"tickers_file": "tickers/quantum.yaml"}, config_dir)

        assert entries == [TickerEntry(symbol="IONQ", name="IonQ")]

    def test_both_tickers_and_tickers_file_raises_config_error_naming_both_keys(self, tmp_path):
        _write_yaml(tmp_path / "tickers.yaml", {"tickers": []})
        options = {
            "tickers": [{"symbol": "IONQ", "name": "IonQ"}],
            "tickers_file": "tickers.yaml",
        }

        with pytest.raises(ConfigError) as exc_info:
            load_tickers(options, tmp_path)

        assert "tickers" in str(exc_info.value)
        assert "tickers_file" in str(exc_info.value)

    def test_neither_tickers_nor_tickers_file_raises_config_error_naming_both_keys(
        self, tmp_path
    ):
        with pytest.raises(ConfigError) as exc_info:
            load_tickers({}, tmp_path)

        assert "tickers" in str(exc_info.value)
        assert "tickers_file" in str(exc_info.value)

    def test_duplicate_symbols_raise_config_error(self, tmp_path):
        options = {
            "tickers": [
                {"symbol": "IONQ", "name": "IonQ"},
                {"symbol": "IONQ", "name": "IonQ Inc."},
            ]
        }

        with pytest.raises(ConfigError, match="IONQ"):
            load_tickers(options, tmp_path)

    def test_disabled_entries_are_filtered_out(self, tmp_path):
        options = {
            "tickers": [
                {"symbol": "IONQ", "name": "IonQ", "enabled": True},
                {"symbol": "RGTI", "name": "Rigetti Computing", "enabled": False},
            ]
        }

        entries = load_tickers(options, tmp_path)

        assert [entry.symbol for entry in entries] == ["IONQ"]

    def test_enabled_defaults_to_true_when_omitted(self, tmp_path):
        entries = load_tickers({"tickers": [{"symbol": "IONQ", "name": "IonQ"}]}, tmp_path)
        assert entries[0].enabled is True

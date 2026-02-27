"""Tests for model-loading helpers."""

import json

from app.services.models import _ensure_tie_word_embeddings_disabled


def test_ensure_tie_word_embeddings_disabled_sets_false(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"tie_word_embeddings": True, "foo": "bar"}),
        encoding="utf-8",
    )

    _ensure_tie_word_embeddings_disabled(config_path)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["tie_word_embeddings"] is False
    assert config["foo"] == "bar"


def test_ensure_tie_word_embeddings_disabled_missing_file_noop(tmp_path):
    _ensure_tie_word_embeddings_disabled(tmp_path / "missing.json")

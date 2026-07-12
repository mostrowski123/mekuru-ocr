"""Tests for model-loading helpers."""

import json
import threading
from unittest.mock import patch

import pytest

from app.services.models import (
    ModelHolder,
    ModelLoadError,
    _ensure_tie_word_embeddings_disabled,
)


class TestEnsureLoaded:
    def test_loads_once_across_concurrent_callers(self):
        holder = ModelHolder()
        load_calls = []

        def fake_load():
            load_calls.append(1)
            holder.text_detector = object()
            holder.ocr = object()

        barrier = threading.Barrier(4)

        def call_ensure():
            barrier.wait()
            holder.ensure_loaded()

        with patch.object(ModelHolder, "load", side_effect=fake_load):
            threads = [threading.Thread(target=call_ensure) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        assert len(load_calls) == 1
        assert holder.is_loaded

    def test_noop_when_already_loaded(self):
        holder = ModelHolder()
        holder.text_detector = object()
        holder.ocr = object()

        with patch.object(ModelHolder, "load") as mock_load:
            holder.ensure_loaded()

        mock_load.assert_not_called()

    def test_load_failure_raises_model_load_error(self):
        holder = ModelHolder()

        with patch.object(
            ModelHolder, "load", side_effect=FileNotFoundError("no weights")
        ):
            with pytest.raises(ModelLoadError, match="no weights"):
                holder.ensure_loaded()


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

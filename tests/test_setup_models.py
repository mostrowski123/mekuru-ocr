"""Tests for setup_models helpers."""

import os
import stat

from setup_models import _retry_with_write_permission, remove_tree


def test_retry_with_write_permission_deletes_read_only_file(tmp_path):
    file_path = tmp_path / "locked.txt"
    file_path.write_text("x", encoding="utf-8")
    os.chmod(file_path, stat.S_IREAD)

    _retry_with_write_permission(
        os.unlink,
        str(file_path),
        (PermissionError, PermissionError("Access is denied"), None),
    )

    assert not file_path.exists()


def test_remove_tree_missing_path_noop(tmp_path):
    remove_tree(tmp_path / "missing")

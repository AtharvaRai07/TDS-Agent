import pytest

from app.json_utils import parse_json_object
from app.safe_tools import SafeMathError, git_object_hash, safe_calculate


def test_parse_json_with_markdown_fence():
    assert parse_json_object('```json\n{"ok": true}\n```') == {"ok": True}


def test_safe_calculator():
    assert safe_calculate("(12 + 8) * 3") == 60
    assert safe_calculate("2 ** 5") == 32


def test_safe_calculator_rejects_code():
    with pytest.raises(SafeMathError):
        safe_calculate("__import__('os').system('whoami')")


def test_git_blob_hash_known_value():
    # Git's canonical blob hash for the bytes b"hello world\\n".
    assert git_object_hash("hello world\n") == "3b18e512dba79e4c8300dd08aeb37f8e728b8dad"

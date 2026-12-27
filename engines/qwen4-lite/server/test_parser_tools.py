"""Unit tests for Qwen4 XML tool-call parameter parsing, including anyOf([string, array])."""
from __future__ import annotations

import json
import sys
import types
import unittest
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parents[1]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

try:
    import tiktoken  # noqa: F401
except ImportError:
    # Allow running parser unit tests on minimal Python hosts without tiktoken installed.
    server_pkg = types.ModuleType("server")
    server_pkg.__path__ = [str(ENGINE_ROOT / "server")]
    sys.modules.setdefault("server", server_pkg)
    tok_stub = types.ModuleType("server.tokenizer")
    tok_stub.StreamDecoder = object  # type: ignore[attr-defined]
    tok_stub.Tokenizer = object  # type: ignore[attr-defined]
    sys.modules["server.tokenizer"] = tok_stub

from server.parser import decode_value, parse_tool_call  # noqa: E402


SEARCH_CONTENT_TOOL = {
    "type": "function",
    "function": {
        "name": "search_content",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ]
                },
                "path": {"type": "string"},
                "context": {"type": "integer"},
            },
            "required": ["pattern"],
        },
    },
}


class TestParserTools(unittest.TestCase):
    def test_anyof_string_and_array(self) -> None:
        schema = SEARCH_CONTENT_TOOL["function"]["parameters"]["properties"]["pattern"]
        self.assertEqual(decode_value("a", schema), "a")
        self.assertEqual(decode_value("123", schema), "123")
        self.assertEqual(decode_value("[unclosed", schema), "[unclosed")
        self.assertEqual(decode_value('["a", "b"]', schema), ["a", "b"])
        self.assertEqual(decode_value('["אורך", "length"]', schema), ["אורך", "length"])

    def test_parse_tool_call_string_pattern(self) -> None:
        inner = "\n<function=search_content>\n<parameter=pattern>\na\n</parameter>\n<parameter=context>\n25\n</parameter>\n</function>\n"
        parsed = parse_tool_call(inner, [SEARCH_CONTENT_TOOL])
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["name"], "search_content")
        self.assertEqual(json.loads(parsed["arguments"]), {"pattern": "a", "context": 25})

    def test_parse_tool_call_array_pattern(self) -> None:
        inner = '\n<function=search_content>\n<parameter=pattern>\n["a", "b"]\n</parameter>\n<parameter=path>\nmanual.md\n</parameter>\n</function>\n'
        parsed = parse_tool_call(inner, [SEARCH_CONTENT_TOOL])
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["name"], "search_content")
        self.assertEqual(json.loads(parsed["arguments"]), {"pattern": ["a", "b"], "path": "manual.md"})


if __name__ == "__main__":
    unittest.main()

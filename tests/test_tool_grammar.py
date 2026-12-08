"""Unit tests for generalized Hy4 and ERNIE-5.5 constrained tool-call grammars."""
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "server")))

from tool_grammar import ernie_tool_grammar, hy4_tool_grammar, wants_tool_grammar  # noqa: E402


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "parameters": {
                "type": "object",
                "properties": {"tz": {"type": "string"}},
                "required": ["tz"],
                "additionalProperties": False,
            },
        },
    },
]


class TestToolGrammar(unittest.TestCase):
    def test_wants_tool_grammar(self):
        self.assertTrue(wants_tool_grammar(TOOLS, "required"))
        self.assertTrue(wants_tool_grammar(TOOLS, "named"))
        self.assertFalse(wants_tool_grammar(TOOLS, "auto"))
        self.assertFalse(wants_tool_grammar([], "required"))

    def test_ernie_named_tool(self):
        g = ernie_tool_grammar(TOOLS, "named", "get_weather")
        self.assertEqual(g.forced_prefix(), "<ernie:tool_call>")
        ok = g.feed('<ernie:tool_call>{"name":"get_weather","arguments":{"city":"Austin"}}</ernie:tool_call>')
        self.assertTrue(ok)
        self.assertTrue(g.is_complete())

        bad = ernie_tool_grammar(TOOLS, "named", "get_weather")
        self.assertFalse(bad.feed('<ernie:tool_call>{"name":"get_time","arguments":{"tz":"UTC"}}</ernie:tool_call>'))

    def test_hy4_named_and_required(self):
        g = hy4_tool_grammar(TOOLS, "named", "get_weather")
        self.assertEqual(g.forced_prefix(), "<tool_calls:opensource>")
        ok = g.feed(
            "<tool_calls:opensource><tool_call:opensource>get_weather"
            "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Austin</arg_value:opensource>"
            "</tool_call:opensource></tool_calls:opensource>"
        )
        self.assertTrue(ok)
        self.assertTrue(g.is_complete())

        # Missing required parameter 'city' must be rejected at </tool_call:opensource>
        bad = hy4_tool_grammar(TOOLS, "named", "get_weather")
        self.assertFalse(bad.feed("<tool_calls:opensource><tool_call:opensource>get_weather</tool_call:opensource>"))

        # Unknown tool name must be rejected
        bad2 = hy4_tool_grammar(TOOLS, "required", None)
        self.assertFalse(bad2.feed("<tool_calls:opensource><tool_call:opensource>bogus"))


if __name__ == "__main__":
    unittest.main()

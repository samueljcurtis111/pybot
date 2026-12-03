"""Tests for the coding agent in agent/. Run from the repository root:

    python -m unittest discover -s tests

They cover the workspace guard rails, the tools, and the tool-calling loop with a scripted
model, so nothing here touches the network.
"""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agent import knowledge  # noqa: E402
from agent.loop import Agent, SYSTEM_PROMPT  # noqa: E402
from agent.tools import ToolError, Workspace, build_tools  # noqa: E402


def tool_call(name, arguments, call_id="call_1"):
    """An assistant message that asks for one tool call, the way the API returns it."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }],
    }


class FakeClient(object):
    """A stand-in for the model: scripted replies, and every request recorded."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def chat(self, messages, tools=None, temperature=0.2):
        self.requests.append({"messages": messages, "tools": tools})
        return self.replies.pop(0)


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.workspace = Workspace(self.tmp)

    def test_refuses_paths_outside_the_workspace(self):
        for path in ("../outside.txt", "/etc/hostname", ".."):
            with self.assertRaises(ToolError):
                self.workspace.resolve(path)

    def test_resolve_allows_paths_inside(self):
        self.assertEqual(self.workspace.resolve("src/app.py"),
                         os.path.join(self.tmp, "src", "app.py"))
        self.assertEqual(self.workspace.resolve(""), self.workspace.root)


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.schemas, self.functions = build_tools(Workspace(self.tmp))

    def test_every_schema_has_a_function(self):
        names = {schema["function"]["name"] for schema in self.schemas}
        self.assertEqual(names, set(self.functions))
        self.assertLessEqual(
            {"run_python", "read_file", "write_file", "edit_file", "list_dir"}, names)

    def test_shell_is_opt_in(self):
        names = {schema["function"]["name"] for schema in self.schemas}
        self.assertNotIn("run_shell", names)
        _, with_shell = build_tools(Workspace(self.tmp), allow_shell=True)
        self.assertIn("run_shell", with_shell)

    def test_write_read_and_list(self):
        write = self.functions["write_file"]
        read = self.functions["read_file"]
        listing = self.functions["list_dir"]
        self.assertIn("wrote", write("src/app.py", "print('hi')\n"))
        self.assertEqual(read("src/app.py"), "print('hi')\n")
        self.assertIn("src/", listing(""))
        self.assertIn("app.py", listing("src"))

    def test_edit_replaces_exact_text(self):
        edit = self.functions["edit_file"]
        self.functions["write_file"]("notes.txt", "hello world\n")
        self.assertIn("1 occurrence", edit("notes.txt", "world", "there"))
        self.assertEqual(self.functions["read_file"]("notes.txt"), "hello there\n")

    def test_edit_refuses_missing_text(self):
        self.functions["write_file"]("notes.txt", "hello\n")
        with self.assertRaises(ToolError):
            self.functions["edit_file"]("notes.txt", "nope", "x")

    def test_read_refuses_a_missing_file(self):
        with self.assertRaises(ToolError):
            self.functions["read_file"]("missing.txt")

    def test_read_file_trims_large_results(self):
        content = "x" * 25000
        self.functions["write_file"]("large.txt", content)
        result = self.functions["read_file"]("large.txt")
        self.assertIn("characters dropped", result)
        self.assertLess(len(result), len(content))

    def test_search_files_returns_matching_path_and_line(self):
        self.functions["write_file"](
            "src/math_utils.py",
            """def add(a, b):
    return a + b

def calculate_total(items):
    return sum(items)
""",
        )
        result = self.functions["search_files"]("CALCULATE_TOTAL")
        self.assertIn("src/math_utils.py:4:", result)
        self.assertIn("def calculate_total", result)

    def test_search_files_respects_case_sensitive_option(self):
        self.functions["write_file"]("src/example.py", "target = 1")
        result = self.functions["search_files"]("TARGET", case_sensitive=True)
        self.assertIn("no matches found", result)

    def test_run_python_reports_output(self):
        result = self.functions["run_python"]("print('hello agent')")
        self.assertIn("exit code: 0", result)
        self.assertIn("hello agent", result)

    def test_run_python_reports_failures(self):
        result = self.functions["run_python"]("raise ValueError('boom')")
        self.assertNotIn("exit code: 0", result)
        self.assertIn("ValueError", result)
        self.assertIn("boom", result)


class CodingKnowledgeTests(unittest.TestCase):
    def test_prompt_teaches_project_aware_python_development(self):
        expected_guidance = (
            "minimum supported Python version",
            "mutable default arguments",
            "context managers",
            "time and memory complexity",
            "underlying cause",
        )
        for guidance in expected_guidance:
            with self.subTest(guidance=guidance):
                self.assertIn(guidance, SYSTEM_PROMPT)

    def test_prompt_requires_real_testing_and_honest_reporting(self):
        self.assertIn("Run the smallest relevant test first", SYSTEM_PROMPT)
        self.assertIn("Never report a test as passing unless you actually observed it pass", SYSTEM_PROMPT)
        self.assertIn("Review the final diff", SYSTEM_PROMPT)


class PythonNotesTests(unittest.TestCase):
    """The curated notes module and the tool that exposes it."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.schemas, self.functions = build_tools(Workspace(self.tmp))

    def test_every_topic_returns_notes(self):
        for topic in knowledge.TOPICS:
            with self.subTest(topic=topic):
                result = knowledge.lookup(topic)
                self.assertFalse(result.startswith("Unknown topic"))
                self.assertIn("- ", result)

    def test_an_empty_lookup_lists_every_topic(self):
        result = knowledge.lookup("")
        self.assertIn("testing", result)
        self.assertIn("pitfalls", result)

    def test_an_unknown_topic_lists_the_topics(self):
        result = knowledge.lookup("frobnication")
        self.assertIn("Unknown topic", result)
        self.assertIn("testing", result)

    def test_close_misses_suggest_the_nearest_topic(self):
        result = knowledge.lookup("typng")
        self.assertIn("typing", result)

    def test_aliases_point_at_real_topics(self):
        for alias, topic in knowledge.ALIASES.items():
            with self.subTest(alias=alias):
                self.assertIn(topic, knowledge.TOPICS)
                self.assertFalse(knowledge.lookup(alias).startswith("Unknown topic"))

    def test_the_notes_tool_is_registered(self):
        names = {schema["function"]["name"] for schema in self.schemas}
        self.assertIn("lookup_python_notes", names)
        self.assertIn("Idiomatic style", self.functions["lookup_python_notes"]("style"))

    def test_the_notes_tool_lists_topics_without_an_argument(self):
        result = self.functions["lookup_python_notes"]()
        self.assertIn("stdlib_map", result)

    def test_the_prompt_points_at_the_notes_tool(self):
        self.assertIn("lookup_python_notes", SYSTEM_PROMPT)


class AgentLoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.workspace = Workspace(self.tmp)

    def agent(self, replies, **options):
        options.setdefault("max_steps", 5)
        return Agent(FakeClient(replies), self.workspace, **options)

    def test_plain_reply_ends_the_loop(self):
        agent = self.agent([{"role": "assistant", "content": "Done."}])
        self.assertEqual(agent.run("say something"), "Done.")

    def test_tool_calls_then_reply(self):
        agent = self.agent([
            tool_call("write_file", {"path": "hello.py", "content": "print('hi')\n"}, "call_1"),
            tool_call("run_python", {"code": "print(1 + 1)"}, "call_2"),
            {"role": "assistant", "content": "Wrote hello.py and ran it."},
        ])
        reply = agent.run("write hello.py that prints hi, then run it")
        self.assertEqual(reply, "Wrote hello.py and ran it.")
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "hello.py")))
        tool_messages = [m for m in agent.messages if m["role"] == "tool"]
        self.assertEqual(len(tool_messages), 2)
        self.assertIn("wrote hello.py", tool_messages[0]["content"])
        self.assertIn("2", tool_messages[1]["content"])

    def test_tool_errors_go_back_to_the_model(self):
        agent = self.agent([
            tool_call("read_file", {"path": "missing.txt"}, "call_1"),
            {"role": "assistant", "content": "It is not there."},
        ])
        self.assertEqual(agent.run("read missing.txt"), "It is not there.")
        tool_messages = [m for m in agent.messages if m["role"] == "tool"]
        self.assertIn("Error:", tool_messages[0]["content"])

    def test_an_unknown_tool_is_reported_not_raised(self):
        agent = self.agent([
            tool_call("deploy_to_mars", {}, "call_1"),
            {"role": "assistant", "content": "Sorry."},
        ])
        self.assertEqual(agent.run("do it"), "Sorry.")

    def test_the_agent_can_consult_the_notes_mid_task(self):
        agent = self.agent([
            tool_call("lookup_python_notes", {"topic": "pitfalls"}, "call_1"),
            {"role": "assistant", "content": "Checked the pitfalls."},
        ])
        self.assertEqual(agent.run("check the pitfalls first"), "Checked the pitfalls.")
        tool_messages = [m for m in agent.messages if m["role"] == "tool"]
        self.assertIn("mutable default", tool_messages[0]["content"])

    def test_stops_at_max_steps(self):
        replies = [tool_call("list_dir", {}, "call_%d" % index) for index in range(3)]
        agent = self.agent(replies, max_steps=2)
        self.assertIn("Stopped after 2 tool steps", agent.run("keep going"))

    def test_sends_the_system_prompt_and_the_schemas(self):
        agent = self.agent([{"role": "assistant", "content": "Ok."}])
        agent.run("hi")
        request = agent.client.requests[0]
        self.assertEqual(request["messages"][0]["role"], "system")
        self.assertIn("coding agent", request["messages"][0]["content"])
        self.assertTrue(request["tools"])


if __name__ == "__main__":
    unittest.main()

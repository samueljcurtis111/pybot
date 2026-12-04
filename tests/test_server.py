"""Tests for the OpenAI-compatible server in agent/server.py. Run from the repo root:

    python -m unittest discover -s tests

They cover the tool-name bridge, path normalization, the message preparation, the
SSE framing, and one HTTP round trip, all with a scripted model and a temporary
workspace, so nothing here touches the network.
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agent.llm import LLMError  # noqa: E402
from agent.server import (  # noqa: E402
    PyBotApp, ToolBridge, _strip_uri, normalize_path, serve, sse_chunks)
from agent.tools import Workspace  # noqa: E402


class FakeClient(object):
    """A stand-in for the model: scripted replies, and every request recorded."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def chat(self, messages, tools=None, temperature=0.2):
        self.requests.append({"messages": messages, "tools": tools})
        if not self.replies:
            raise LLMError("the scripted model is out of replies")
        return self.replies.pop(0)


class BlockingFakeClient(FakeClient):
    """Fake model that lets an HTTP test observe the stream before completion."""

    def __init__(self, replies):
        super(BlockingFakeClient, self).__init__(replies)
        self.started = threading.Event()
        self.release = threading.Event()

    def chat(self, messages, tools=None, temperature=0.2):
        self.started.set()
        if not self.release.wait(5):
            raise LLMError("test model timed out waiting to be released")
        return super(BlockingFakeClient, self).chat(
            messages, tools=tools, temperature=temperature)


def assistant_text(text):
    return {"role": "assistant", "content": text}


def tool_call_message(name, arguments, call_id="call_1"):
    return {"role": "assistant", "content": "", "tool_calls": [{
        "id": call_id, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }]}


class PathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.workspace_path = os.path.join(self.tmp, "project")
        os.makedirs(self.workspace_path)
        self.workspace = Workspace(self.workspace_path)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_file_uris_and_relative_paths(self):
        self.assertEqual(_strip_uri("file:///home/me/app.py"), "/home/me/app.py")
        self.assertEqual(_strip_uri("src/app.py"), "src/app.py")

    def test_absolute_path_inside_the_workspace(self):
        inside = os.path.join(self.workspace.root, "a.txt")
        self.assertEqual(normalize_path(self.workspace, inside), "a.txt")
        self.assertEqual(normalize_path(self.workspace, "file://" + inside), "a.txt")

    def test_absolute_path_outside_the_workspace(self):
        self.assertIsNone(normalize_path(self.workspace, "/etc/hostname"))


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.workspace = Workspace(self.tmp)
        with open(os.path.join(self.tmp, "app.py"), "w") as handle:
            handle.write("print('hello')\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def bridge(self, allow_shell=False):
        return ToolBridge(self.workspace, allow_shell=allow_shell)

    def test_own_tool_names_pass_through(self):
        result = self.bridge().run("read_file", {"path": "app.py"})
        self.assertIn("print('hello')", result)

    def test_continue_read_maps_to_read_file(self):
        for name, key in (("read_file", "filepath"), ("read_file_path", "path")):
            result = self.bridge().run(name, {key: "app.py"})
            self.assertIn("print('hello')", result, name)

    def test_continue_edit_maps_to_edit_file(self):
        result = self.bridge().run("edit_existing_file", {
            "filepath": "app.py", "old_string": "hello", "new_string": "goodbye"})
        self.assertIn("1 occurrence", result)
        with open(os.path.join(self.tmp, "app.py")) as handle:
            self.assertEqual(handle.read(), "print('goodbye')\n")

    def test_continue_create_maps_to_write_file(self):
        result = self.bridge().run("create_new_file", {
            "filepath": "new.py", "content": "x = 1\n"})
        self.assertIn("wrote", result)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "new.py")))

    def test_continue_grep_maps_to_search_files(self):
        result = self.bridge().run("grep_search", {"query": "hello"})
        self.assertIn("app.py:1", result)

    def test_continue_list_dir(self):
        result = self.bridge().run("list_dir", {"dirpath": ""})
        self.assertIn("app.py", result)

    def test_terminal_is_refused_without_allow_shell(self):
        result = self.bridge().run("run_terminal_command", {"command": "ls"})
        self.assertIn("Error:", result)
        self.assertIn("--allow-shell", result)

    def test_terminal_runs_with_allow_shell(self):
        result = self.bridge(allow_shell=True).run(
            "run_terminal_command", {"command": "echo pybot"})
        self.assertIn("pybot", result)

    def test_unknown_tool_names_an_error_the_model_can_read(self):
        result = self.bridge().run("make_me_a_sandwich", {})
        self.assertIn("Error:", result)
        self.assertIn("read_file", result)

    def test_editor_state_tools_are_refused_plainly(self):
        result = self.bridge().run("read_current_file", {})
        self.assertIn("Error:", result)
        self.assertIn("read_file", result)

    def test_paths_outside_the_workspace_are_refused(self):
        result = self.bridge().run("read_file", {"path": "/etc/hostname"})
        self.assertIn("Error:", result)


class AppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        with open(os.path.join(self.tmp, "app.py"), "w") as handle:
            handle.write("print('hello')\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def app(self, client):
        return PyBotApp(self.tmp, client=client)

    def test_final_reply_arrives_as_a_completion(self):
        client = FakeClient([assistant_text("All done.")])
        completion = self.app(client).chat_completion({
            "model": "pybot-agent",
            "messages": [{"role": "user", "content": "say hello"}],
        })
        self.assertEqual(completion["choices"][0]["message"]["content"], "All done.")
        self.assertEqual(completion["model"], "pybot-agent")
        self.assertEqual(client.requests[0]["messages"][0]["role"], "system")
        self.assertIn("PyBot Agent", client.requests[0]["messages"][0]["content"])

    def test_client_system_prompt_is_kept(self):
        client = FakeClient([assistant_text("ok")])
        self.app(client).chat_completion({
            "messages": [
                {"role": "system", "content": "You are helping in VS Code."},
                {"role": "user", "content": "hi"},
            ],
        })
        system = client.requests[0]["messages"][0]["content"]
        self.assertIn("PyBot Agent", system)
        self.assertIn("VS Code", system)

    def test_continue_tool_schemas_are_not_forwarded_to_the_server_agent(self):
        client = FakeClient([assistant_text("ok")])
        self.app(client).chat_completion({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "read_file",
                        "description": "", "parameters": {}}},
                      {"type": "function", "function": {"name": "client_only_tool",
                        "description": "", "parameters": {}}},
                      {"type": "function", "function": {"name": "edit_existing_file",
                        "description": "", "parameters": {}}}],
        })
        names = [schema["function"]["name"] for schema in client.requests[0]["tools"]]
        self.assertNotIn("client_only_tool", names)
        self.assertNotIn("edit_existing_file", names)
        self.assertEqual(names.count("read_file"), 1)
        self.assertIn("edit_file", names)

    def test_server_tool_contract_overrides_editor_only_tool_instructions(self):
        client = FakeClient([assistant_text("ok")])
        self.app(client).chat_completion({
            "messages": [
                {"role": "system", "content": "Use Continue editor tools."},
                {"role": "user", "content": "hi"},
            ],
            "tools": [{"type": "function", "function": {"name": "edit_existing_file",
                        "description": "", "parameters": {}}}],
        })
        system = client.requests[0]["messages"][0]["content"]
        self.assertIn("CONTINUE SERVER TOOL CONTRACT", system)
        self.assertIn("use edit_file with exact old_text and new_text", system)
        self.assertIn("Use Continue editor tools.", system)

    def test_tool_calls_run_inside_the_server(self):
        client = FakeClient([
            tool_call_message("edit_existing_file",
                              {"filepath": "app.py", "old_string": "hello",
                               "new_string": "goodbye"}),
            assistant_text("Edited app.py."),
        ])
        completion = self.app(client).chat_completion({
            "messages": [{"role": "user", "content": "fix the greeting"}],
        })
        self.assertEqual(completion["choices"][0]["message"]["content"], "Edited app.py.")
        # The tool result reached the model as a tool message.
        roles = [m["role"] for m in client.requests[1]["messages"]]
        self.assertIn("tool", roles)

    def test_tool_history_from_the_client_is_dropped(self):
        client = FakeClient([assistant_text("ok")])
        self.app(client).chat_completion({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "tool", "tool_call_id": "x", "content": "stale"},
                {"role": "assistant", "content": "earlier answer"},
                {"role": "user", "content": "go on"},
            ],
        })
        roles = [m["role"] for m in client.requests[0]["messages"]]
        self.assertNotIn("tool", roles)


class SseTests(unittest.TestCase):
    def test_stream_framing(self):
        completion = {
            "id": "chatcmpl-1", "object": "chat.completion", "created": 0,
            "model": "pybot-agent",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "abc"},
                         "finish_reason": "stop"}],
        }
        chunks = sse_chunks(completion)
        self.assertTrue(chunks[0].startswith("data: {"))
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")
        joined = "".join(chunks)
        self.assertIn('"content": "abc"', joined)
        self.assertIn('"finish_reason": "stop"', joined)


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        with open(os.path.join(self.tmp, "app.py"), "w") as handle:
            handle.write("print('hello')\n")
        client = FakeClient([assistant_text("Hello from the server.")])
        self.server, self.app = serve(self.tmp, host="127.0.0.1", port=0, client=client)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_models_and_health(self):
        with urllib.request.urlopen(self.base + "/v1/models", timeout=10) as response:
            body = json.loads(response.read().decode("utf-8"))
        self.assertEqual(body["data"][0]["id"], "pybot-agent")
        with urllib.request.urlopen(self.base + "/health", timeout=10) as response:
            body = json.loads(response.read().decode("utf-8"))
        self.assertEqual(body["status"], "ok")

    def test_one_completion_over_http(self):
        payload = json.dumps({
            "model": "pybot-agent",
            "messages": [{"role": "user", "content": "hi"}],
        }).encode("utf-8")
        request = urllib.request.Request(
            self.base + "/v1/chat/completions", data=payload,
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=10) as response:
            body = json.loads(response.read().decode("utf-8"))
        self.assertEqual(body["choices"][0]["message"]["content"],
                         "Hello from the server.")

    def test_streamed_completion_over_http(self):
        payload = json.dumps({
            "model": "pybot-agent", "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }).encode("utf-8")
        request = urllib.request.Request(
            self.base + "/v1/chat/completions", data=payload,
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=10) as response:
            text = response.read().decode("utf-8")
        self.assertTrue(text.endswith("data: [DONE]\n\n"))
        self.assertIn("Hello from the server.", text)

    def test_stream_headers_arrive_before_agent_completion(self):
        client = BlockingFakeClient([assistant_text("Finished after the hold.")])
        self.app.client = client
        payload = json.dumps({
            "model": "pybot-agent", "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }).encode("utf-8")
        request = urllib.request.Request(
            self.base + "/v1/chat/completions", data=payload,
            headers={"Content-Type": "application/json"}, method="POST")
        response = urllib.request.urlopen(request, timeout=3)
        try:
            self.assertTrue(client.started.wait(1))
            self.assertIn(b"processing", response.readline())
            client.release.set()
            text = response.read().decode("utf-8")
        finally:
            client.release.set()
            response.close()
        self.assertIn("Finished after the hold.", text)
        self.assertTrue(text.endswith("data: [DONE]\n\n"))

    def test_model_failure_is_an_http_error(self):
        self.app.client = FakeClient([])  # the scripted model is out of replies
        payload = json.dumps({
            "messages": [{"role": "user", "content": "hi"}],
        }).encode("utf-8")
        request = urllib.request.Request(
            self.base + "/v1/chat/completions", data=payload,
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(request, timeout=10)
            self.fail("expected an HTTP error")
        except urllib.error.HTTPError as error:
            self.assertEqual(error.code, 502)


if __name__ == "__main__":
    unittest.main()

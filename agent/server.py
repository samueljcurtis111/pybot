"""An OpenAI-compatible server that exposes PyBot's coding agent to editors.

Standard library only, like the rest of PyBot. Point Continue (the VS Code extension)
or any OpenAI-compatible client at this server, and PyBot Agent works as a model:

    python -m pybot --agent --serve --workspace /path/to/project

The server answers POST /v1/chat/completions (streamed or not) and GET /v1/models.
Each request runs the agent's tool loop against the workspace: the model's tool calls
are executed here through the workspace tools, so the client receives a final reply.
Tool names the client sends its own way (Continue's read_file, edit_existing_file,
create_new_file, grep_search, run_terminal_command, ...) are mapped onto the
equivalent workspace tools, and file:// URIs or absolute paths are translated into
workspace-relative paths. Tool results stay in this server's loop; the client sees
the finished answer.
"""
import json
import os
import queue
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .llm import LLMClient, LLMError
from .loop import SYSTEM_PROMPT, Agent
from .tools import ToolError, Workspace, build_tools

SERVER_MODEL = "pybot-agent"

# Every argument key a client might use for a file or directory path.
PATH_KEYS = ("path", "filepath", "file_path", "filename", "file", "uri",
             "path_or_url", "dirpath", "dir_path", "directory", "folder", "root")
# Argument keys for the two sides of a text replacement.
OLD_KEYS = ("old_string", "old_text", "original", "search", "find")
NEW_KEYS = ("new_string", "new_text", "updated", "replace", "replacement")

_WINDOWS_URI = re.compile(r"^/[A-Za-z]:[/\\]")


def _strip_uri(path):
    """file:///home/me/project/app.py into /home/me/project/app.py (Windows too)."""
    if isinstance(path, str) and path.startswith("file://"):
        path = path[len("file://"):]
        if _WINDOWS_URI.match(path):
            path = path[1:]
    return path


def normalize_path(workspace, path):
    """A file URI or absolute path into a workspace-relative path, or None outside."""
    if path is None:
        return None
    path = _strip_uri(str(path))
    if not path:
        return None
    if os.path.isabs(path):
        real = os.path.realpath(path)
        if real == workspace.root or real.startswith(workspace.root + os.sep):
            return os.path.relpath(real, workspace.root)
        return None
    return path


class ToolBridge(object):
    """Routes the client's tool names onto the workspace tools.

    PyBot's own tool names pass straight through. Continue's names, which differ
    across versions, are mapped by pattern; anything unknown comes back as an error
    the model can read and route around.
    """

    def __init__(self, workspace, allow_shell=False):
        self.workspace = workspace
        self.allow_shell = allow_shell
        _, self.functions = build_tools(workspace, allow_shell=allow_shell)
        self._note = None  # an optional prefix on the next result

    def run(self, name, arguments):
        """One tool call, whatever happens, into a string for the model."""
        arguments = dict(arguments or {})
        self._note = None
        try:
            tool, kwargs = self._route(name, arguments)
            result = self.functions[tool](**kwargs)
        except ToolError as error:
            result = "Error: %s" % error
        except KeyError as error:
            result = "Error: %s has no tool named %s" % (SERVER_MODEL, error)
        except TypeError as error:
            result = "Error: bad arguments for %s: %s" % (name, error)
        except Exception as error:  # noqa: BLE001 - tool failures go back to the model
            result = "Error: %s: %s" % (type(error).__name__, error)
        result = str(result).strip()
        if self._note:
            result = self._note + result
        return result or "(no output)"

    # -- argument helpers ---------------------------------------------------

    def _pick_path(self, arguments):
        """The first path-like argument, made workspace-relative."""
        for key in PATH_KEYS:
            if arguments.get(key):
                relative = normalize_path(self.workspace, arguments[key])
                if relative is None:
                    raise ToolError("path is outside the workspace: %s" % arguments[key])
                return relative
        return ""

    @staticmethod
    def _first(arguments, keys, default=None):
        for key in keys:
            if key in arguments and arguments[key] is not None:
                return arguments[key]
        return default

    # -- routing ------------------------------------------------------------

    def _route(self, name, arguments):
        """(workspace tool name, keyword arguments) for one client tool call."""
        if name in self.functions:
            if name in ("read_file", "write_file", "edit_file", "list_dir", "search_files"):
                # PyBot's own tools take `path`; clients send any of several names.
                arguments = dict(arguments)
                relative = self._pick_path(arguments)
                for key in PATH_KEYS:
                    arguments.pop(key, None)
                arguments["path"] = relative
            return name, arguments

        lowered = name.lower()
        if lowered in ("read_current_file", "open_file"):
            raise ToolError("'%s' needs the editor's open file, which this server does "
                            "not have; use read_file with a path" % name)
        if lowered in ("read_problems", "test_results", "project_info",
                       "request_higher_tier_reasoning"):
            raise ToolError("'%s' is not available on this server; carry on with the "
                            "workspace tools (read_file, edit_file, write_file, "
                            "list_dir, search_files, run_python)" % name)

        if "terminal" in lowered or lowered in ("run_command", "execute_command",
                                                "run_shell_command"):
            if not self.allow_shell:
                raise ToolError("shell commands are off; start the server with "
                                "--allow-shell, or use run_python to run code")
            command = self._first(arguments, ("command", "cmd", "command_line"))
            if not command:
                raise ToolError("%s needs the command to run" % name)
            return "run_shell", {"command": command}

        if "edit" in lowered or "patch" in lowered or "apply" in lowered:
            path = self._pick_path(arguments)
            old = self._first(arguments, OLD_KEYS)
            new = self._first(arguments, NEW_KEYS, "")
            if not old:
                raise ToolError("%s needs the exact text to replace" % name)
            return "edit_file", {"path": path, "old_text": old, "new_text": new}

        if any(word in lowered for word in ("grep", "search", "find")):
            query = self._first(arguments, ("query", "pattern", "search_query",
                                            "search", "regex"), "")
            kwargs = {"query": str(query)}
            relative = self._pick_path(arguments)
            if relative:
                kwargs["path"] = relative
            if isinstance(arguments.get("case_sensitive"), bool):
                kwargs["case_sensitive"] = arguments["case_sensitive"]
            if arguments.get("is_regex") or arguments.get("use_regex"):
                self._note = ("(searched as literal text; this server's search does "
                              "not use regular expressions)\n")
            return "search_files", kwargs

        if "list" in lowered or lowered.startswith("ls") or "tree" in lowered:
            return "list_dir", {"path": self._pick_path(arguments)}

        if "read" in lowered:
            return "read_file", {"path": self._pick_path(arguments)}

        if "write" in lowered or "create" in lowered:
            content = self._first(arguments, ("content", "contents", "new_content",
                                              "text", "code"), "")
            return "write_file", {"path": self._pick_path(arguments),
                                  "content": str(content)}

        available = ", ".join(sorted(self.functions))
        raise ToolError("unknown tool: %s; this server runs the workspace tools: %s"
                        % (name, available))


class PyBotApp(object):
    """One request's worth of agent: messages in, an OpenAI-style completion out."""

    def __init__(self, workspace_root, allow_shell=False, max_steps=None, client=None):
        self.workspace = Workspace(workspace_root)
        self.allow_shell = allow_shell
        self.max_steps = max_steps
        self.client = client
    def _agent(self):
        """Build an agent using PyBot's own server-side workspace tools.

        Continue's tools operate inside the VS Code client (open editor buffers,
        diff UI, terminal, etc.). They are not interchangeable with this server's
        filesystem tools, so do not forward those schemas to the upstream model.
        PyBot executes its own function calls here and returns the final answer.
        """
        client = self.client or LLMClient()
        bridge = ToolBridge(self.workspace, allow_shell=self.allow_shell)
        return Agent(client=client, workspace=self.workspace, allow_shell=self.allow_shell,
                     max_steps=self.max_steps, tool_executor=bridge.run)

    def _prepare_messages(self, messages):
        """The client's conversation over PyBot's system prompt.

        PyBot's prompt goes first and the client's system message is kept, so both
        the agent's working rules and the editor's instructions reach the model.
        Tool-role history and empty messages are dropped: this server runs the tool
        loop itself, so nothing the client holds has tool calls in it.
        """
        prepared = [{"role": "system", "content": SYSTEM_PROMPT}]
        for message in messages or []:
            role = (message or {}).get("role")
            content = (message or {}).get("content") or ""
            if role == "system" and str(content).strip():
                prepared[0]["content"] += "\n\n" + str(content)
            elif role in ("user", "assistant") and str(content).strip():
                prepared.append({"role": role, "content": str(content)})
        if not any(message["role"] == "user" for message in prepared):
            prepared.append({"role": "user", "content": "Hello"})
        prepared[0]["content"] += """

CONTINUE SERVER TOOL CONTRACT
This request comes from an editor such as Continue, but you are running inside the
PyBot Agent server. Execute coding work using only the function tools supplied by
PyBot in this request. The server runs those tools internally and returns your final
answer; do not try to call Continue's IDE-side tools.

Use read_file, list_dir, search_files, write_file, edit_file, run_python, and
lookup_python_notes when they are present in the tools list. For an edit, read the
current file first and use edit_file with exact old_text and new_text. Use write_file
for a new file or a complete replacement. Do not use editor-only tools such as
read_currently_open_file, edit_existing_file, multi_edit, view_diff, or
run_terminal_command: this server has no access to unsaved editor buffers, the VS
Code diff UI, or Continue's terminal. Use run_shell only if it is actually present.
The workspace file tools are restricted to the configured workspace; run_python
executes with the server process's OS permissions.
"""
        return prepared

    def chat_completion(self, payload):
        """One chat completion: the agent runs the task and the final reply comes back."""
        agent = self._agent()
        messages = self._prepare_messages(payload.get("messages"))
        reply = agent.run_messages(messages)
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": payload.get("model") or SERVER_MODEL,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }


def sse_chunks(completion, piece_size=800):
    """An OpenAI-style completion as server-sent events, one content piece at a time."""
    base = {"id": completion["id"], "object": "chat.completion.chunk",
            "created": completion["created"], "model": completion["model"]}

    def chunk(delta, finish_reason):
        payload = dict(base, choices=[{"index": 0, "delta": delta,
                                       "finish_reason": finish_reason}])
        return "data: %s\n\n" % json.dumps(payload)

    chunks = [chunk({"role": "assistant", "content": ""}, None)]
    text = completion["choices"][0]["message"]["content"] or ""
    for start in range(0, len(text), piece_size):
        chunks.append(chunk({"content": text[start:start + piece_size]}, None))
    chunks.append(chunk({}, "stop"))
    chunks.append("data: [DONE]\n\n")
    return chunks


class Handler(BaseHTTPRequestHandler):
    """HTTP plumbing: route requests, wrap PyBotApp's answers in responses."""

    app = None  # set by serve()
    server_version = "PyBotAgent"
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        pass  # quiet by default; editors poll and logs fill up fast

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/") or "/"
        if path in ("/v1/models", "/models"):
            self._send_json(200, {"object": "list", "data": [
                {"id": SERVER_MODEL, "object": "model", "created": 0,
                 "owned_by": "pybot"}]})
        elif path in ("/", "/health"):
            self._send_json(200, {"status": "ok", "model": SERVER_MODEL,
                                  "workspace": self.app.workspace.root})
        else:
            self._send_json(404, {"error": {"message": "unknown path: %s" % path}})

    def do_POST(self):
        path = self.path.split("?")[0]
        if path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self._send_json(404, {"error": {"message": "unknown path: %s; "
                                                     "use /v1/chat/completions" % path}})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError) as error:
            self._send_json(400, {"error": {"message": "invalid JSON body: %s" % error}})
            return
        if payload.get("stream"):
            self._send_stream(payload)
            return
        try:
            completion = self.app.chat_completion(payload)
        except LLMError as error:
            self._send_json(502, {"error": {"message": str(error)}})
            return
        except Exception as error:  # noqa: BLE001 - report it, keep the server up
            self._send_json(500, {"error": {"message": "%s: %s"
                                                       % (type(error).__name__, error)}})
            return
        self._send_json(200, completion)

    def _send_stream(self, payload):
        """Keep the SSE connection alive while the agent runs its tool loop.

        The agent is synchronous and may take much longer than a client's idle
        timeout. Send the response headers immediately, then emit SSE comments as
        heartbeats until the final completion is ready.
        """
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.wfile.write(b": PyBot is processing\\n\\n")
            self.wfile.flush()

            results = queue.Queue(maxsize=1)

            def run_completion():
                try:
                    results.put(("completion", self.app.chat_completion(payload)))
                except LLMError as error:
                    results.put(("error", str(error)))
                except Exception as error:  # noqa: BLE001 - report through the stream
                    results.put(("error", "%s: %s" % (type(error).__name__, error)))

            worker = threading.Thread(target=run_completion, daemon=True)
            worker.start()

            while True:
                try:
                    kind, value = results.get(timeout=10)
                except queue.Empty:
                    self.wfile.write(b": PyBot is still working\\n\\n")
                    self.wfile.flush()
                    continue

                if kind == "completion":
                    chunks = sse_chunks(value)
                else:
                    error_event = {"error": {"message": value}}
                    chunks = ["data: %s\\n\\n" % json.dumps(error_event),
                              "data: [DONE]\\n\\n"]
                for piece in chunks:
                    self.wfile.write(piece.encode("utf-8"))
                    self.wfile.flush()
                break
        except OSError:
            # Continue may cancel or close a request. Do not print a server traceback.
            # A tool operation already running in the worker cannot be interrupted.
            pass
        finally:
            self.close_connection = True


def serve(workspace_root, host="127.0.0.1", port=8000, allow_shell=False,
          max_steps=None, client=None):
    """Build the server. Call serve_forever() on the result to run it."""
    app = PyBotApp(workspace_root, allow_shell=allow_shell, max_steps=max_steps,
                   client=client)
    Handler.app = app
    server = ThreadingHTTPServer((host, port), Handler)
    return server, app

"""The tools the coding agent can call, and the JSON schemas that describe them.

Standard library only, like the rest of PyBot. Every file path a tool takes is resolved
inside one workspace directory: anything outside it is refused. Tools return plain strings;
the agent loop feeds those back to the model as tool results.
"""
import os
import subprocess
import sys
import tempfile

from . import knowledge

DEFAULT_TIMEOUT = 30.0
MAX_TIMEOUT = 300.0
MAX_OUTPUT = 20000       # characters of command output kept in full
KEEP_EDGES = 6000        # characters kept at each end of longer output
MAX_LISTED = 2000        # entries shown by list_dir
MAX_SEARCH_FILES = 5000  # files examined by one search_files call
MAX_SEARCH_FILE_SIZE = 1000000  # bytes; larger files are skipped
MAX_SEARCH_RESULTS = 100
IGNORED_SEARCH_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "__pycache__",
    "node_modules", ".mypy_cache", ".pytest_cache", ".tox", "build", "dist",
}


class ToolError(Exception):
    """A tool refused or failed a request in a way the model should see."""


def _clip(text):
    """Long tool output down to a model-friendly size, keeping the head and the tail."""
    text = text or ""
    if len(text) <= MAX_OUTPUT:
        return text
    dropped = len(text) - 2 * KEEP_EDGES
    return text[:KEEP_EDGES] + "\n... [%d characters dropped] ...\n" % dropped + text[-KEEP_EDGES:]


class RunResult(object):
    """What a command run in the workspace produced."""

    def __init__(self, returncode, stdout, stderr, timed_out=False):
        self.returncode = returncode
        self.stdout = stdout or ""
        self.stderr = stderr or ""
        self.timed_out = timed_out


def _text(value):
    """Subprocess output as text, whatever the platform and the timeout did to it."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value


def run_command(argv, cwd, timeout, shell_command=None):
    """Run a command in the workspace; never raise, timeouts come back as a result."""
    if shell_command is not None:
        try:
            proc = subprocess.run(shell_command, shell=True, cwd=cwd, timeout=timeout,
                                  capture_output=True, text=True)
        except subprocess.TimeoutExpired as error:
            return RunResult(None, _text(error.stdout), _text(error.stderr), timed_out=True)
    else:
        try:
            proc = subprocess.run(argv, cwd=cwd, timeout=timeout, capture_output=True, text=True)
        except subprocess.TimeoutExpired as error:
            return RunResult(None, _text(error.stdout), _text(error.stderr), timed_out=True)
    return RunResult(proc.returncode, proc.stdout, proc.stderr)


def _seconds(timeout):
    """A timeout argument into the allowed range."""
    if timeout is None:
        return DEFAULT_TIMEOUT
    try:
        seconds = float(timeout)
    except (TypeError, ValueError):
        raise ToolError("timeout must be a number of seconds")
    if seconds <= 0:
        raise ToolError("timeout must be positive")
    return min(seconds, MAX_TIMEOUT)


def _format_run(result):
    """A RunResult as the model sees it."""
    parts = []
    if result.timed_out:
        parts.append("TIMED OUT")
    else:
        parts.append("exit code: %s" % result.returncode)
    shown = False
    if result.stdout:
        parts.append("--- stdout ---\n" + _clip(result.stdout))
        shown = True
    if result.stderr:
        parts.append("--- stderr ---\n" + _clip(result.stderr))
        shown = True
    if not shown and not result.timed_out:
        parts.append("(no output)")
    return "\n".join(parts)


class Workspace(object):
    """The one directory the file tools may touch."""

    def __init__(self, root):
        self.root = os.path.realpath(os.path.abspath(root or os.getcwd()))
        if not os.path.isdir(self.root):
            raise ToolError("workspace is not a directory: %s" % self.root)

    def resolve(self, path):
        """A workspace-relative path into a real path inside the workspace, or refuse it."""
        if path in (None, ""):
            return self.root
        candidate = os.path.realpath(os.path.join(self.root, str(path)))
        if candidate != self.root and not candidate.startswith(self.root + os.sep):
            raise ToolError("path is outside the workspace: %s" % path)
        return candidate

    def display(self, full):
        """A full path as the model should see it: relative to the workspace."""
        full = os.path.realpath(os.path.abspath(full))
        if full == self.root:
            return "."
        return os.path.relpath(full, self.root)


def build_tools(workspace, allow_shell=False):
    """The agent's tools: (OpenAI tool schemas, {name: function}).

    Each function takes the arguments its schema declares and returns a string.
    """
    functions = {}

    def register(schema, function):
        functions[schema["function"]["name"]] = function

    def run_python(code, timeout=None):
        """Run a Python script in the workspace: its exit code, stdout and stderr."""
        if not isinstance(code, str) or not code.strip():
            raise ToolError("run_python needs the code to run as a string")
        seconds = _seconds(timeout)
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".py", prefix="pybot_run_", dir=workspace.root,
            delete=False, encoding="utf-8")
        script = handle.name
        try:
            handle.write(code)
            handle.close()
            result = run_command([sys.executable, script], workspace.root, seconds)
        finally:
            try:
                os.unlink(script)
            except OSError:
                pass
        return _format_run(result)

    def list_dir(path=""):
        """List a directory in the workspace: folders with / and files with their size."""
        full = workspace.resolve(path)
        if not os.path.isdir(full):
            raise ToolError("not a directory: %s" % workspace.display(full))
        try:
            names = sorted(os.listdir(full))
        except OSError as error:
            raise ToolError("could not list %s: %s" % (workspace.display(full), error))
        lines = []
        for name in names[:MAX_LISTED]:
            inside = os.path.join(full, name)
            if os.path.isdir(inside):
                lines.append(name + "/")
            else:
                try:
                    lines.append("%s (%d bytes)" % (name, os.path.getsize(inside)))
                except OSError:
                    lines.append(name)
        if not lines:
            return "(empty directory: %s)" % workspace.display(full)
        if len(names) > MAX_LISTED:
            lines.append("... [%d more entries]" % (len(names) - MAX_LISTED))
        return "\n".join(lines)

    def search_files(query, path="", case_sensitive=False, max_results=50):
        """Find a literal string in workspace text files and return path/line matches."""
        if not isinstance(query, str) or not query.strip():
            raise ToolError("search_files needs a non-empty query string")
        if not isinstance(case_sensitive, bool):
            raise ToolError("case_sensitive must be true or false")
        if isinstance(max_results, bool) or not isinstance(max_results, int):
            raise ToolError("max_results must be an integer")
        if max_results < 1 or max_results > MAX_SEARCH_RESULTS:
            raise ToolError("max_results must be between 1 and %d" % MAX_SEARCH_RESULTS)

        root = workspace.resolve(path)
        if not os.path.isdir(root):
            raise ToolError("not a directory: %s" % workspace.display(root))

        needle = query if case_sensitive else query.casefold()
        matches = []
        scanned = 0
        scan_limited = False
        for current, directories, filenames in os.walk(root, topdown=True, followlinks=False):
            directories[:] = sorted(
                name for name in directories
                if name not in IGNORED_SEARCH_DIRS
                and not os.path.islink(os.path.join(current, name))
            )
            for filename in sorted(filenames):
                full = os.path.join(current, filename)
                if os.path.islink(full):
                    continue
                scanned += 1
                if scanned > MAX_SEARCH_FILES:
                    scan_limited = True
                    break
                try:
                    relative = workspace.display(full)
                    safe = workspace.resolve(relative)
                    if not os.path.isfile(safe) or os.path.getsize(safe) > MAX_SEARCH_FILE_SIZE:
                        continue
                    with open(safe, "r", encoding="utf-8", errors="replace") as handle:
                        sample = handle.read(4096)
                        if chr(0) in sample:
                            continue
                        handle.seek(0)
                        for line_number, line in enumerate(handle, 1):
                            candidate = line if case_sensitive else line.casefold()
                            if needle not in candidate:
                                continue
                            snippet = line.strip()
                            if len(snippet) > 300:
                                snippet = snippet[:297] + "..."
                            matches.append("%s:%d: %s" % (relative, line_number, snippet))
                            if len(matches) >= max_results:
                                result = "\n".join(matches)
                                result += "\n... [result limit reached; narrow the query or raise max_results]"
                                return _clip(result)
                except (OSError, UnicodeError, ToolError):
                    continue
            if scan_limited:
                break

        if not matches:
            result = "(no matches found)"
        else:
            result = "\n".join(matches)
        if scan_limited:
            result += "\n... [stopped after scanning %d files]" % MAX_SEARCH_FILES
        return _clip(result)

    def read_file(path, max_bytes=100000):
        """Read a file in the workspace as text."""
        full = workspace.resolve(path)
        if not os.path.isfile(full):
            raise ToolError("no such file: %s" % workspace.display(full))
        try:
            with open(full, "r", encoding="utf-8", errors="replace") as handle:
                content = handle.read(max_bytes + 1)
        except OSError as error:
            raise ToolError("could not read %s: %s" % (workspace.display(full), error))
        if len(content) > max_bytes:
            content = content[:max_bytes] + "\n... [file truncated at %d characters]" % max_bytes
        return _clip(content)

    def write_file(path, content):
        """Create or overwrite a file in the workspace with this text."""
        if not isinstance(content, str):
            raise ToolError("write_file needs content as a string")
        full = workspace.resolve(path)
        if os.path.isdir(full):
            raise ToolError("%s is a directory" % workspace.display(full))
        parent = os.path.dirname(full)
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
        try:
            with open(full, "w", encoding="utf-8") as handle:
                handle.write(content)
        except OSError as error:
            raise ToolError("could not write %s: %s" % (workspace.display(full), error))
        return "wrote %s (%d characters)" % (workspace.display(full), len(content))

    def edit_file(path, old_text, new_text, replace_all=False):
        """Replace an exact piece of text in a file in the workspace."""
        if not isinstance(old_text, str) or not old_text:
            raise ToolError("edit_file needs the exact old_text to replace")
        if not isinstance(new_text, str):
            raise ToolError("new_text must be a string (use an empty string to delete)")
        full = workspace.resolve(path)
        if not os.path.isfile(full):
            raise ToolError("no such file: %s" % workspace.display(full))
        try:
            with open(full, "r", encoding="utf-8", errors="replace") as handle:
                content = handle.read()
        except OSError as error:
            raise ToolError("could not read %s: %s" % (workspace.display(full), error))
        count = content.count(old_text)
        if count == 0:
            raise ToolError("old_text not found in %s; read the file and copy it exactly"
                            % workspace.display(full))
        if count > 1 and not replace_all:
            raise ToolError("old_text appears %d times in %s; add more context or pass replace_all"
                            % (count, workspace.display(full)))
        if replace_all:
            updated = content.replace(old_text, new_text)
            replaced = count
        else:
            updated = content.replace(old_text, new_text, 1)
            replaced = 1
        try:
            with open(full, "w", encoding="utf-8") as handle:
                handle.write(updated)
        except OSError as error:
            raise ToolError("could not write %s: %s" % (workspace.display(full), error))
        return "edited %s: %d occurrence(s) replaced" % (workspace.display(full), replaced)

    def run_shell(command, timeout=None):
        """Run a shell command in the workspace (only built when --allow-shell is set)."""
        if not isinstance(command, str) or not command.strip():
            raise ToolError("run_shell needs the command to run as a string")
        return _format_run(run_command(None, workspace.root, _seconds(timeout),
                                       shell_command=command))

    def _schema(name, description, properties, required):
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required},
            },
        }

    timeout_property = {
        "type": "number",
        "description": "seconds before the command is killed, at most %g" % MAX_TIMEOUT,
    }

    run_python_schema = _schema(
        "run_python",
        "Run a Python script in the workspace. Use it to run code, try ideas, and check that "
        "what you wrote works before you claim it does. Returns the exit code, stdout and stderr.",
        {"code": {"type": "string", "description": "the Python code to run"},
         "timeout": timeout_property},
        ["code"],
    )
    list_dir_schema = _schema(
        "list_dir",
        "List a directory in the workspace. Folders end with / and files show their size.",
        {"path": {"type": "string",
                  "description": "directory to list, relative to the workspace; "
                                 "the default is the workspace itself"}},
        [],
    )
    read_file_schema = _schema(
        "read_file",
        "Read a file in the workspace as text. Long results are trimmed to fit the model context.",
        {"path": {"type": "string", "description": "file to read, relative to the workspace"}},
        ["path"],
    )
    search_files_schema = _schema(
        "search_files",
        "Search workspace text files for a literal string (case-insensitive by default). "
        "Returns matching file paths, line numbers, and snippets. Skips common generated "
        "directories and very large files; the search is bounded.",
        {
            "query": {"type": "string", "description": "literal text to find"},
            "path": {"type": "string", "description": "directory to search, relative to the workspace; defaults to the workspace"},
            "case_sensitive": {"type": "boolean", "description": "whether matching respects letter case"},
            "max_results": {"type": "integer", "description": "maximum matches to return, from 1 to 100"},
        },
        ["query"],
    )
    write_file_schema = _schema(
        "write_file",
        "Create or overwrite a file in the workspace with the full new content.",
        {"path": {"type": "string", "description": "file to write, relative to the workspace"},
         "content": {"type": "string", "description": "the complete content of the file"}},
        ["path", "content"],
    )
    edit_file_schema = _schema(
        "edit_file",
        "Replace an exact piece of text in a file in the workspace. Copy old_text from reading "
        "the file, character for character.",
        {"path": {"type": "string", "description": "file to edit, relative to the workspace"},
         "old_text": {"type": "string", "description": "the exact text to replace"},
         "new_text": {"type": "string", "description": "what replaces it"},
         "replace_all": {"type": "boolean",
                         "description": "replace every occurrence instead of just one"}},
        ["path", "old_text", "new_text"],
    )
    knowledge_schema = _schema(
        "lookup_python_notes",
        "Look up short, curated notes on Python engineering, one topic at a time: style, "
        "typing, data_structures, iterators, errors, files, testing, debugging, performance, "
        "concurrency, packaging, api_design, pitfalls, and stdlib_map (what the standard "
        "library offers, by task). Call it before writing code the topic covers.",
        {"topic": {"type": "string",
                   "description": "the topic to look up; leave it out to list every topic"}},
        [],
    )

    schemas = [run_python_schema, list_dir_schema, read_file_schema, search_files_schema,
               write_file_schema, edit_file_schema, knowledge_schema]
    register(run_python_schema, run_python)
    register(list_dir_schema, list_dir)
    register(read_file_schema, read_file)
    register(search_files_schema, search_files)
    register(write_file_schema, write_file)
    register(edit_file_schema, edit_file)
    register(knowledge_schema, knowledge.lookup)

    if allow_shell:
        shell_schema = _schema(
            "run_shell",
            "Run a shell command in the workspace, such as pip installing a package or running "
            "the test suite. Returns the exit code, stdout and stderr.",
            {"command": {"type": "string", "description": "the shell command to run"},
             "timeout": timeout_property},
            ["command"],
        )
        schemas.append(shell_schema)
        register(shell_schema, run_shell)

    return schemas, functions

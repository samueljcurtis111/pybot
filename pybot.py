#!/usr/bin/env python3
"""Chat with PyBot in a terminal, or run it as a coding agent.

    python -m pybot                          interactive chat
    python -m pybot -p "your message"        one reply, then exit
    echo "your message" | python -m pybot    one reply per input line
    python -m pybot --agent                  a coding agent: an LLM with tools
    python -m pybot --agent --serve          an OpenAI-compatible server for the agent,
                                             so editors like Continue can use it

PyBot itself is the `bot` package next to this file, exactly as the swarm of agents wrote it.
The coding agent in `agent/` adds a model and tools on top. This file only adds the command
line. It holds no chatbot logic of its own.
"""
import argparse
import os
import random
import sys
import time

__version__ = "0.2.0"

# The commit that `bot/` was copied from.
SOURCE_COMMIT = "24cbc0439e07fd015c0747ab3be6e782a42b5c5b"

# The first lines of the interactive chat: the name in FIGlet's "slant" lettering, then one line
# saying what PyBot is.
LOGO = r"""
    ____        ____        __
   / __ \__  __/ __ )____  / /_
  / /_/ / / / / __  / __ \/ __/
 / ____/ /_/ / /_/ / /_/ / /_
/_/    \__, /____/\____/\__/
      /____/
""".strip("\n")
TAGLINE = "A chatbot written in plain Python. No weights, no training, just rules."

# What agent mode shows, in the same style.
USER_PREFIX = "user: "
BOT_PREFIX = "pybot: "

HINT = "Type a message and press Enter. /reset starts a new conversation, /exit quits."

HELP = """Commands:
  /reset   clear the screen and start again (PyBot forgets what was said)
  /help    show this help
  /exit    quit (Ctrl+D works too)"""

AGENT_TAGLINE = ("PyBot Agent: a coding agent. It reads and writes files in the workspace, "
                 "runs Python, and checks its work.")
AGENT_HINT = "Describe a coding task and press Enter. /reset starts a new conversation, /exit quits."
AGENT_HELP = """Commands:
  /reset   clear the conversation (the agent starts fresh)
  /help    show this help
  /exit    quit (Ctrl+D works too)"""


def load_bot():
    """Import the bot's runtime. The first start compiles every module, so it takes longer."""
    try:
        from bot import runtime
    except ModuleNotFoundError as error:
        if error.name != "bot":
            raise
        # Run from another directory: the bot package sits next to this file.
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from bot import runtime
    return runtime


def answer(runtime, text, memory):
    """One turn: (reply, module, seconds).

    Mirrors bot/__main__.py: the reply is one non-empty line, and a turn never raises.
    """
    start = time.perf_counter()
    try:
        result = runtime.turn(text, memory)
        reply = " ".join(str(result["reply"]).split()) or "Hello!"
        module = result.get("module")
    except Exception:  # noqa: BLE001 - keep the bot's interface: always one reply
        reply, module = "Hello!", None
    return reply, module, time.perf_counter() - start


def details(module, seconds):
    return "[module: %s | %.0f ms]" % (module or "none", seconds * 1000)


def one_shot(runtime, args):
    """-p without -i: print the reply to one message and exit."""
    reply, module, seconds = answer(runtime, args.prompt, {})
    print(reply, flush=True)
    if args.verbose:
        print(details(module, seconds), file=sys.stderr)


def pipe(runtime, args):
    """Input that is not a terminal: one reply per line, like `python -m bot`."""
    memory = {}
    for line in sys.stdin:
        reply, module, seconds = answer(runtime, line.rstrip("\r\n"), memory)
        print(reply, flush=True)
        if args.verbose:
            print(details(module, seconds), file=sys.stderr, flush=True)


def opening():
    """What the chat shows when it starts, and again after /reset."""
    print(LOGO + "\n")
    print(TAGLINE)
    print(HINT + "\n")


def clear_screen():
    """Wipe the terminal, including what has scrolled off the top."""
    if os.name == "nt":
        os.system("cls")
    else:
        # Cursor to the top, erase the screen, erase the scrollback.
        sys.stdout.write("\033[H\033[2J\033[3J")
        sys.stdout.flush()


def chat(runtime, args):
    """An interactive conversation in the terminal.

    Every turn is labelled with who is speaking: `user: ` in front of what you type and
    `pybot: ` in front of the reply. /reset clears the conversation: PyBot forgets it, and in a
    terminal the screen is wiped back to the opening.
    """
    try:
        import readline  # noqa: F401 - line editing and history for input()
    except ImportError:
        pass
    opening()
    memory = {}
    first = args.prompt
    while True:
        if first is not None:
            text, first = first, None
            print(USER_PREFIX + text)
        else:
            try:
                text = input(USER_PREFIX)
            except (EOFError, KeyboardInterrupt):
                print()
                break
        command = text.strip().lower()
        if command in ("/exit", "/quit", "/bye"):
            break
        if command == "/reset":
            memory = {}
            if args.seed is not None:
                random.seed(args.seed)
            if sys.stdout.isatty():
                clear_screen()
                opening()
            else:
                print("New conversation.\n")
            continue
        if command == "/help":
            print(HELP + "\n")
            continue
        if not command:
            continue
        reply, module, seconds = answer(runtime, text, memory)
        print(BOT_PREFIX + reply)
        if args.verbose:
            print(details(module, seconds))
        print()


def build_agent(args):
    """The coding agent: a model client, a workspace, and the tool loop."""
    from agent.llm import LLMClient
    from agent.loop import Agent
    from agent.tools import Workspace

    client = LLMClient(base_url=args.base_url, model=args.model)
    workspace = Workspace(args.workspace or os.getcwd())
    return Agent(client=client, workspace=workspace, allow_shell=args.allow_shell,
                 max_steps=args.max_steps, verbose=args.verbose)


def agent_chat(agent, args):
    """An interactive conversation with the coding agent, in the style of chat()."""
    from agent.llm import LLMError

    try:
        import readline  # noqa: F401 - line editing and history for input()
    except ImportError:
        pass
    print(LOGO + "\n")
    print(AGENT_TAGLINE)
    print(AGENT_HINT + "\n")
    first = args.prompt
    while True:
        if first is not None:
            text, first = first, None
            print(USER_PREFIX + text)
        else:
            try:
                text = input(USER_PREFIX)
            except (EOFError, KeyboardInterrupt):
                print()
                break
        command = text.strip().lower()
        if command in ("/exit", "/quit", "/bye"):
            break
        if command == "/reset":
            agent.reset()
            print("New conversation.\n")
            continue
        if command == "/help":
            print(AGENT_HELP + "\n")
            continue
        if not command:
            continue
        try:
            reply = agent.run(text)
        except KeyboardInterrupt:
            print("(interrupted)\n")
            continue
        except LLMError as error:
            print(BOT_PREFIX + str(error) + "\n")
            continue
        print(BOT_PREFIX + reply)
        print()


def agent_one_shot(agent, args):
    """--agent -p without -i: one task, the reply, then exit."""
    from agent.llm import LLMError

    try:
        reply = agent.run(args.prompt)
    except LLMError as error:
        print(str(error), file=sys.stderr)
        return 1
    print(reply, flush=True)
    return 0


def agent_pipe(agent):
    """--agent with piped input: one task per line, one reply per line."""
    from agent.llm import LLMError

    for line in sys.stdin:
        task = line.strip()
        if not task:
            continue
        try:
            reply = agent.run(task)
        except LLMError as error:
            print(str(error), flush=True)
            return 1
        print(reply, flush=True)
    return 0


def run_server(args):
    """--agent --serve: an OpenAI-compatible server that exposes the coding agent.

    Editors such as Continue (the VS Code extension) point at it as a model: each
    request runs the agent's tool loop in the workspace and returns the final reply.
    """
    from agent.llm import LLMClient
    from agent.server import serve

    root = args.workspace or os.getcwd()
    host = args.host or "127.0.0.1"
    port = args.port if args.port is not None else 8000
    try:
        # Keep server mode consistent with build_agent(): CLI options override
        # environment variables, while API keys still come from the environment.
        client = LLMClient(base_url=args.base_url, model=args.model)
        server, app = serve(root, host=host, port=port,
                            allow_shell=args.allow_shell, max_steps=args.max_steps,
                            client=client)
    except Exception as error:  # noqa: BLE001 - a bad workspace or port should not traceback
        print("Could not start the server: %s" % error, file=sys.stderr)
        return 1
    print("PyBot Agent server: http://%s:%d/v1" % (host, server.server_address[1]))
    print("Workspace: %s" % app.workspace.root)
    print("Point Continue at it as an OpenAI-compatible model; see the README.")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


def run_agent(args):
    """--agent: a coding agent instead of the rule-based chatbot."""
    # Make the agent package importable no matter where pybot is run from.
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from agent.llm import LLMError

    if args.serve:
        return run_server(args)

    try:
        agent = build_agent(args)
    except LLMError as error:
        print(str(error), file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 - a bad workspace or URL should not traceback
        print("Could not start the agent: %s" % error, file=sys.stderr)
        return 1
    if args.verbose:
        agent.on_event = lambda line: print(line, flush=True)
    interactive = (args.prompt is None and sys.stdin.isatty()) or (args.prompt is not None and args.interactive)
    if interactive:
        agent_chat(agent, args)
    elif args.prompt is not None:
        return agent_one_shot(agent, args)
    else:
        return agent_pipe(agent)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="pybot",
        description="Chat with PyBot, a chatbot written in plain Python: no model, no weights. "
                    "Or run it as a coding agent with --agent.",
        epilog="With no options, PyBot starts an interactive chat. "
               "When input is piped in, it prints one reply per input line. "
               "Add --agent to get a coding agent instead of the rule-based chatbot.")
    parser.add_argument("-p", "--prompt", metavar="TEXT",
                        help="reply to this one message and exit")
    parser.add_argument("-i", "--interactive", action="store_true",
                        help="with -p: keep chatting after the first reply")
    parser.add_argument("-s", "--seed", type=int, metavar="N",
                        help="seed for PyBot's choice of wording, to get the same replies again")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="after each reply, show the module that produced it and the time it took")
    parser.add_argument("--version", action="version",
                        version="pybot %s (bot at commit %s)" % (__version__, SOURCE_COMMIT[:12]))
    agent = parser.add_argument_group(
        "agent mode", "an LLM coding agent with tools, instead of the rule-based chatbot")
    agent.add_argument("--agent", action="store_true",
                       help="run as a coding agent: it reads and writes files in the workspace "
                            "and runs Python")
    agent.add_argument("--model", metavar="NAME",
                       help="model for --agent (default: mistral-large-latest, or PYBOT_MODEL)")
    agent.add_argument("--base-url", metavar="URL",
                       help="OpenAI-compatible API base URL for --agent "
                            "(default: https://api.mistral.ai/v1)")
    agent.add_argument("--workspace", metavar="DIR",
                       help="the one directory the agent's file tools may touch "
                            "(default: the current directory)")
    agent.add_argument("--max-steps", type=int, metavar="N",
                       help="tool steps per task in --agent mode (default: 15)")
    agent.add_argument("--allow-shell", action="store_true",
                       help="let the agent run shell commands with run_shell")
    agent.add_argument("--serve", action="store_true",
                       help="with --agent: serve the coding agent as an OpenAI-compatible API "
                            "(POST /v1/chat/completions) so editors such as Continue can use "
                            "it as a model, instead of running an interactive chat")
    agent.add_argument("--host", metavar="HOST", default="127.0.0.1",
                       help="interface for --serve (default: 127.0.0.1)")
    agent.add_argument("--port", type=int, metavar="N", default=8000,
                       help="port for --serve (default: 8000)")
    args = parser.parse_args(argv)

    if args.seed is not None:
        random.seed(args.seed)

    if getattr(args, "agent", False):
        return run_agent(args)

    interactive = (args.prompt is None and sys.stdin.isatty()) or (args.prompt is not None and args.interactive)
    if interactive:
        print("Loading PyBot...", end="", file=sys.stderr, flush=True)
    runtime = load_bot()
    if interactive:
        print("\r" + " " * 16 + "\r", end="", file=sys.stderr, flush=True)
        chat(runtime, args)
    elif args.prompt is not None:
        one_shot(runtime, args)
    else:
        pipe(runtime, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

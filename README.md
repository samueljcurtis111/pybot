<p align="center"><img src="assets/banner.png" alt="PyBot: no weights, no training, just rules" width="100%"></p>

<div align="center">
  <a href="https://huggingface.co/spaces/HuggingFaceSwarms/PyBot" target="_blank">
    <img alt="Hugging Face Space: PyBot demo" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-ffc107?color=ffc107&logoColor=white" />
  </a>
</div>

# PyBot: can Python be a chatbot?

LLMs drive today’s chatbots and agents, but chatbots long predate them. Sixty years ago, [ELIZA](https://en.wikipedia.org/wiki/ELIZA) held conversations by matching patterns in what the user typed and answering with predefined templates. It could seem insightful, but its repertoire was narrow, and expanding it meant writing more rules by hand. How far could a rule-based chatbot go if a swarm of agents did that work instead?

We challenged a swarm of over 1,000 agents to build a chatbot entirely in Python: no weights, no training, just if-else branches, regex patterns and lookup tables. The agents wrote and evaluated over 5,000 versions, and the chatbot’s win rate on [SmolTalkBench](https://huggingface.co/datasets/HuggingFaceSwarms/SmolTalkBench), where an LLM judge compares each reply with a reference answer, climbed from 0% to 26%. That puts it on par with SmolLM-360M-Instruct, which just a few years ago was state of the art for models under 1B parameters.

![PyBot's win rate over the evaluated commits on a log scale: every commit as a dot and the best so far as a line, with three SmolLM baselines as dashed lines, and its lines of Python code in grey on the right axis](assets/progress.png)

The result is PyBot: around 640k lines of code that can answer everyday questions, backed by 550k lines of tests the agents wrote themselves.

## Try it out

Try PyBot in your terminal below, or in the browser on [Hugging Face](https://huggingface.co/spaces/HuggingFaceSwarms/PyBot), where each reply shows which of PyBot’s modules produced it.

PyBot needs Python 3.8 or newer and nothing else: no packages to install and no model to download.

```sh
git clone https://github.com/huggingface/pybot
cd pybot
python -m pybot
```

That starts a chat in your terminal:

```text
    ____        ____        __
   / __ \__  __/ __ )____  / /_
  / /_/ / / / / __  / __ \/ __/
 / ____/ /_/ / /_/ / /_/ / /_
/_/    \__, /____/\____/\__/
      /____/

A chatbot written in plain Python. No weights, no training, just rules.
Type a message and press Enter. /reset starts a new conversation, /exit quits.

user: hi, i'm Sam
pybot: Nice to meet you, Sam. What can I help with?

user: my kettle is full of limescale, how do i get rid of it?
pybot: Half fill the kettle with equal parts water and white vinegar, or a sachet of citric acid, boil it and leave it half an hour, then tip it out and boil fresh water twice before you use it again. In a hard-water area do it every couple of months: the scale forms because hard water leaves calcium behind as it boils, and a thick layer makes the kettle slow and puts a scum on the tea.

user: how long does that take
pybot: Half an hour.

user: what's my name?
pybot: You're Sam.
```

Type `/reset` to clear the screen and start a new conversation, and `/exit` to quit. PyBot takes a few seconds to start, because Python has about 640,000 lines of code to load, and about a second to reply.

To ask one question and exit, or to pipe messages in and get one reply per line:

```sh
python -m pybot -p "Why do onions make you cry?"
echo "how long should i boil an egg" | python -m pybot
```

| Option | What it does |
|---|---|
| `-p TEXT`, `--prompt TEXT` | reply to this one message and exit |
| `-i`, `--interactive` | with `-p`, keep chatting after the first reply |
| `-s N`, `--seed N` | fix PyBot's choice of wording, to get the same replies again |
| `-v`, `--verbose` | after each reply, show the module that produced it and the time it took |

For a `pybot` command you can run from anywhere, install the clone with `pip install .`.

## Agent mode

PyBot's rules can hold a conversation, but they cannot write code. Agent mode adds a coding agent on top: an LLM that plans, calls tools and checks its own work. The rule-based chatbot stays exactly as the swarm wrote it, and agent mode still needs nothing but the standard library.

```sh
export PYBOT_API_KEY=...          # or MISTRAL_API_KEY / OPENAI_API_KEY
python -m pybot --agent
python -m pybot --agent -p "write fizzbuzz.py, run it, and show the output"
echo "write a script that renames every .txt file to .md" | python -m pybot --agent
```

| Option | What it does |
|---|---|
| `--agent` | run as a coding agent instead of the rule-based chatbot |
| `--model NAME` | model to use (default `mistral-large-latest`, or set `PYBOT_MODEL`) |
| `--base-url URL` | any OpenAI-compatible API (default `https://api.mistral.ai/v1`) |
| `--workspace DIR` | the one directory the agent's file tools may touch (default: where you run it) |
| `--max-steps N` | tool-calling steps per task (default 15) |
| `--allow-shell` | also let the agent run shell commands with `run_shell` |
| `-v`, `--verbose` | show each tool call as the agent makes it |

The agent's tools are `run_python` (run a script in the workspace), `list_dir`, `search_files` (bounded literal-text search with file and line matches), `read_file`, `write_file`, `edit_file`, and, with `--allow-shell`, `run_shell` (for `pip install` or a test suite). The file tools resolve paths inside the workspace and reject symlink escapes. File and command output is trimmed before it goes back to the model.

The agent also carries its own reference library: `lookup_python_notes` returns short, curated engineering notes on one topic at a time (style, typing, data structures, iterators, errors, files, testing, debugging, performance, concurrency, packaging, API design, classic pitfalls, and a map of the standard library), so the coding knowledge the agent works from is checked and on hand rather than half-remembered. The notes live in `agent/knowledge.py`, and the system prompt tells the agent to consult them when a task touches one.

**Security note:** the workspace is not an operating-system sandbox. `run_python` executes model-generated Python with the same permissions as the user running PyBot, so that code can access files and network resources outside the workspace. `run_shell` has the same permissions when enabled. Use a separate, disposable workspace or an OS-level sandbox for untrusted tasks; do not assume `--workspace` limits what executed code can access.

The client speaks the OpenAI chat completions format, so it works with Mistral out of the box and with anything else that serves `/chat/completions`. For a local model, for example:

```sh
PYBOT_BASE_URL=http://localhost:11434/v1 PYBOT_MODEL=llama3.1 PYBOT_API_KEY=ollama \
  python -m pybot --agent
```

The key is read from `PYBOT_API_KEY`, `MISTRAL_API_KEY` or `OPENAI_API_KEY`; there is no `--api-key` flag, so keys stay out of your shell history.

### PyBot as a model in Continue (VS Code)

Continue, the VS Code extension, connects to models over HTTP. PyBot's agent can serve exactly that: `--serve` starts an OpenAI-compatible server that runs the agent's tool loop in your project, so Continue can use PyBot Agent as a coding agent model. Each request is one agent run: the model's tool calls are executed against the workspace here, and Continue receives the finished reply. Tool names Continue sends, such as `edit_existing_file`, `create_new_file`, `grep_search` or `run_terminal_command`, are mapped onto the equivalent workspace tools, and `file://` URIs or absolute paths are translated into workspace-relative ones.

```sh
export PYBOT_API_KEY=...          # or MISTRAL_API_KEY / OPENAI_API_KEY
python -m pybot --agent --serve --workspace /path/to/your/project
```

The server uses the same `--model` and `--base-url` options as regular agent mode. For example, to use a local Ollama model:

```sh
python -m pybot --agent --serve --workspace /path/to/your/project \
  --base-url http://127.0.0.1:11434/v1 --model llama3.1
```

Then add PyBot to Continue's config file (`.continue/config.yaml`):

```yaml
name: PyBot Agent
version: 1.0.0
schema: v1

models:
  - name: PyBot Agent
    provider: openai
    model: pybot-agent
    apiBase: http://127.0.0.1:8000/v1
    apiKey: pybot
    roles:
      - chat
      - edit
      - apply
    capabilities:
      - tool_use
```

Notes:

| Option | What it does |
|---|---|
| `--serve` | serve the agent at `POST /v1/chat/completions` (streamed or not), plus `GET /v1/models` |
| `--host HOST` | interface to listen on (default `127.0.0.1`) |
| `--port N` | port to listen on (default `8000`) |

- PyBot runs its own tool loop inside the server. It uses its own workspace tools (`read_file`, `list_dir`, `search_files`, `write_file`, `edit_file`, `run_python`, and `lookup_python_notes`) rather than Continue's IDE-side tools. This avoids asking a remote process to emulate open-editor buffers, VS Code diff state, or Continue's terminal.
- Add `--allow-shell` to enable PyBot's own `run_shell` tool for shell commands. Without it, the agent can still use `run_python` and its workspace file tools.
- Keep the default `127.0.0.1` host unless you have deliberately secured remote access. The server does not authenticate incoming requests; the `apiKey: pybot` value in Continue is a client-side placeholder, not a server password. Do not expose this endpoint to an untrusted network.
- Each request runs a fresh agent over the conversation Continue sends, capped by `--max-steps` tool steps.
- The same security note applies: the workspace is not a sandbox, so point the server at a project you are happy for model-generated code to touch.

The server speaks plain OpenAI chat completions, so anything else that accepts an OpenAI-compatible endpoint can use it too.

## What is in this repository

| Path | What it holds |
|---|---|
| `bot/` | PyBot itself: 528 Python files and about 640,000 lines, exactly as the swarm wrote them |
| `agent/` | the coding agent: an OpenAI-compatible client, workspace tools, curated Python notes, the tool-calling loop, and an OpenAI-compatible server so editors such as Continue can use the agent as a model |
| `pybot.py` | the command line shown above. It contains no chatbot logic |
| `tests/` | tests for the command line and the agent: `python -m unittest discover -s tests` |
| `assets/` | the banner and the chart |

Every turn, each module in `bot/modules/` may propose a reply, and an arbiter (`bot/modules/arbiter.py`) picks the one you get. The modules build on four shared parts:

| Part | Where | Lines |
|---|---|---:|
| Understanding engine: what you typed and meant, with typos, chat-speak, the topic and what "it" refers to | `bot/understanding/` | 25,000 |
| Memory store: what you and PyBot have said so far | `bot/memory/` | 109,000 |
| Knowledge base: facts about the world, kept as data | `bot/knowledge/` | 317,000 |
| Response composer: how a reply is phrased, and what to say when nothing fits | `bot/compose/` | 104,000 |

The modules themselves are another 81,000 lines.

## License

Apache License 2.0. See [LICENSE](LICENSE).

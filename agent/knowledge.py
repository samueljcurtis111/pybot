"""Curated Python engineering notes the agent can look up mid-task.

A model's coding knowledge is uneven and drifts under pressure; these notes are short,
checked, and opinionated, and they arrive as a tool result exactly where the model is
working. One topic per entry. Python 3.8 is the floor, like the rest of PyBot.
"""
import difflib

TOPICS = {
    "style": {
        "title": "Idiomatic style and naming",
        "notes": [
            "Four-space indents, never mixed with tabs; lines about 88 to 100 characters.",
            "Names: snake_case for functions, variables and modules; PascalCase for classes; "
            "UPPER_CASE for module constants; _leading_underscore for things internal to a module.",
            "Imports at the top of the file, grouped in order: standard library, third-party, "
            "local; alphabetical within each group.",
            "Every public module, class and function gets a docstring: what it does, its "
            "arguments, its return value, what it raises.",
            "Prefer EAFP (try/except) over LBYL (check first) when the check and the use can "
            "race, and when missing data is the exceptional case.",
            "f-strings for formatting: '%s: %d' % (a, b) is fine, a.format() and + concatenation "
            "are harder to read.",
            "One-letter names only for throwaway loop variables (i, k, v) and with-bindings; "
            "otherwise say what the thing is.",
            "Comment why the code does something, not what it does; delete comments the code "
            "already says.",
        ],
    },
    "typing": {
        "title": "Type hints that work on older Pythons",
        "notes": [
            "Match the project's minimum Python: on 3.8 use typing.List, typing.Dict, "
            "typing.Tuple, typing.Optional and typing.Union; list[str] and dict[str, int] "
            "annotations need 3.9+.",
            "Annotate public function signatures and module boundaries; leave obvious locals "
            "alone.",
            "Optional[X] means Union[X, None]; an annotation of 'X or None' is not valid 3.8 "
            "typing.",
            "Accept broad, return narrow: take Iterable[str], return List[str].",
            "typing.Callable[[int], str] for callables; typing.Any when anything goes; "
            "typing.NoReturn for functions that always raise or exit.",
            "Hints are not checked at runtime; they only pay off if the project runs mypy or "
            "pyright. Follow the project; do not add a checker it has not chosen.",
            "from __future__ import annotations turns annotations into strings: cheaper at "
            "import time and forward references just work (3.7+).",
        ],
    },
    "data_structures": {
        "title": "Choosing data structures",
        "notes": [
            "Membership tests in a loop need a set or dict for O(1) `in`; a list makes the loop "
            "O(n^2).",
            "collections.deque for queues and stacks that push or pop at both ends; list.pop(0) "
            "is O(n).",
            "heapq for the k smallest or largest items; bisect for inserting into sorted lists.",
            "collections.Counter for counting; collections.defaultdict(list) for grouping; "
            "dicts keep insertion order on 3.7+.",
            "collections.namedtuple or dataclasses (3.7+) for records; bare tuples only for "
            "internal pairs.",
            "frozenset when a set must be hashable (a dict key or a set member).",
            "itertools.combinations, permutations and product for combinatorics instead of "
            "hand-rolled nested loops.",
        ],
    },
    "iterators": {
        "title": "Generators and iteration",
        "notes": [
            "Generators (yield) stream results lazily; a pipeline of generator expressions keeps "
            "memory flat for large inputs.",
            "Iterators are single-use: an exhausted generator yields nothing the second time. "
            "Return a list if the caller may iterate twice.",
            "enumerate(seq) instead of range(len(seq)); zip(a, b) to walk two sequences "
            "together. On 3.8 check len(a) == len(b) yourself; zip(strict=True) needs 3.10.",
            "next(iterator, default) instead of catching StopIteration by hand.",
            "Iterate the file handle to stream lines; handle.read() loads the whole file into "
            "memory.",
            "itertools.islice bounds a stream; itertools.chain joins streams; itertools.groupby "
            "only groups consecutive items, so sort first.",
        ],
    },
    "errors": {
        "title": "Exceptions and error handling",
        "notes": [
            "Catch the narrowest exception you can actually handle: except ValueError, not "
            "except Exception.",
            "Group related catches: except (KeyError, IndexError) as error.",
            "Chain causes with `raise OtherError(...) from error` so the traceback keeps the "
            "full story.",
            "Error messages say what failed, what was expected, and what to do: \"config.toml "
            "missing required key [server] port\".",
            "Never silence a failure with bare `except:` or `except Exception: pass`; log it, "
            "re-raise it, or convert it to a domain error.",
            "Validate untrusted input at boundaries (user, files, network) and trust internal "
            "calls; raise early, fail loudly.",
            "contextlib.suppress(SpecificError) is honest shorthand for 'this absence is fine'.",
        ],
    },
    "files": {
        "title": "Files, paths and encodings",
        "notes": [
            "pathlib.Path for paths: Path(__file__).parent, path / 'sub' / 'file.txt', "
            "path.read_text(encoding='utf-8').",
            "Always pass encoding='utf-8' to open and read_text; the platform default differs "
            "across machines.",
            "Use `with open(...)` so the file closes on every path, including exceptions; "
            "read_text and write_text cover the simple cases.",
            "os.makedirs(path, exist_ok=True) creates nested directories idempotently.",
            "Write atomically when a half-written file would hurt: write a temp file in the same "
            "directory, then os.replace(tmp, target).",
            "Catch FileNotFoundError and IsADirectoryError rather than pre-checking existence; "
            "the check can go stale between the check and the use.",
            "tempfile.TemporaryDirectory() and NamedTemporaryFile for scratch; never write "
            "scratch files into the repository.",
        ],
    },
    "testing": {
        "title": "Testing that catches bugs",
        "notes": [
            "unittest is in the standard library; pytest only if the project already uses it. "
            "Follow the project's runner; do not introduce a new one.",
            "Name tests after the behavior: test_edit_rejects_paths_outside_the_workspace.",
            "Arrange, act, assert; one behavior per test; tests independent enough to pass in "
            "any order.",
            "Cover the edges: empty input, one item, many items, unicode, None, missing files, "
            "wrong types, raised exceptions.",
            "Keep tests deterministic: seed random, avoid sleeps and wall-clock time, use "
            "tempfile directories and mock.patch for clocks, network and filesystem.",
            "Test behavior through the public interface, not private helpers; rewrite tests only "
            "when behavior changes.",
            "Run the narrowest relevant test first, then the suite; a test you have not run is a "
            "guess, not a check.",
        ],
    },
    "debugging": {
        "title": "Debugging method",
        "notes": [
            "Read the traceback from the bottom: exception type and message on the last line, "
            "then walk up to the first frame in the project's code.",
            "Reproduce with the smallest input that fails; a bug you can trigger on demand is "
            "half fixed.",
            "breakpoint() drops into pdb (3.7+): p variable prints, u and d move between frames, "
            "q quits.",
            "logging.debug('value: %s', value) beats print: lazy, levelled, timestamped, easy to "
            "remove.",
            "Check your assumptions directly: print(type(x), repr(x)) on the value you are sure "
            "about.",
            "Bisect: comment out half the pipeline, or check out an earlier commit, to find where "
            "behavior diverged.",
            "Before blaming the code, check the environment: the wrong interpreter, a stale "
            "install, an unsaved file, a different working directory.",
        ],
    },
    "performance": {
        "title": "Performance and complexity",
        "notes": [
            "Measure before optimizing: timeit for micro-benchmarks, cProfile for whole "
            "programs; optimize the measured hot spot, not the guess.",
            "Classic O(n^2) traps: `x in some_list` inside a loop (use a set), string += in a "
            "loop (collect parts and ''.join them), re.match with the same pattern repeatedly "
            "(compile it once).",
            "Bind hot-loop attribute lookups to locals: append = result.append.",
            "functools.lru_cache caches pure functions; never cache anything whose result "
            "depends on mutable state or time.",
            "Stream with generators instead of building lists for large data; sort once outside "
            "the loop, not inside it.",
            "Hoist invariant work out of loops: len(), datetime.now(), compiled patterns, "
            "constant subexpressions.",
            "Consider time and memory complexity for large inputs: O(n log n) that streams beats "
            "O(n) that loads everything, when the data does not fit in memory.",
        ],
    },
    "concurrency": {
        "title": "Threads, processes and asyncio",
        "notes": [
            "I/O-bound work: threads or asyncio. CPU-bound work: multiprocessing. The GIL means "
            "threads do not speed up pure-Python computation.",
            "concurrent.futures.ThreadPoolExecutor and ProcessPoolExecutor with .map or .submit "
            "are the simple API; avoid raw threads and manual locks when an executor will do.",
            "asyncio only fits async libraries; one blocking call inside an event loop stalls "
            "every task.",
            "Share as little as possible: pass data with queue.Queue between threads, pickles "
            "between processes.",
            "Lock the smallest critical section, and always acquire multiple locks in the same "
            "order to avoid deadlock.",
            "Exceptions in executor workers surface when the future is awaited; collect every "
            "result and check the errors.",
        ],
    },
    "packaging": {
        "title": "Packaging and project layout",
        "notes": [
            "pyproject.toml is the standard: [project] with name, version, requires-python, "
            "dependencies; [project.scripts] for command-line entry points.",
            "Pin requires-python to the oldest version you actually support, and do not use "
            "syntax newer than it.",
            "Zero dependencies installs anywhere; add a dependency only when the standard "
            "library genuinely lacks the feature.",
            "__init__.py exposes the public API: from .loop import Agent, so users write one "
            "import.",
            "pip install -e . gives a development install that picks up edits; python -m package "
            "runs the code without installing.",
            "Keep modules importable on their own: no work at import time beyond constants and "
            "definitions.",
        ],
    },
    "api_design": {
        "title": "Designing functions and modules",
        "notes": [
            "A function does one thing at one level of abstraction; if the docstring needs "
            "'and', split it.",
            "Do not mutate the caller's data unless the name says so: list.sort() mutates, "
            "sorted() returns; follow that precedent.",
            "Raise on failure; do not return error codes. Return None only when absence is a "
            "normal outcome.",
            "Put keyword-only arguments after `*` for booleans and rarely used options: def "
            "resize(image, *, width=None).",
            "Validate types and ranges once at the boundary, then trust the internals; repeated "
            "isinstance checks deep inside code signal a design problem.",
            "Docstrings state what, arguments, returns, raises; the name should carry the rest.",
            "Prefer plain functions and composition to deep class hierarchies; subclass only "
            "for real polymorphism.",
        ],
    },
    "pitfalls": {
        "title": "Classic Python pitfalls",
        "notes": [
            "mutable default arguments: def f(items=[]) shares one list across all calls; use "
            "None and build inside.",
            "`is` compares identity, == compares value; the only idiomatic identity checks are "
            "`is None` and `is not None`.",
            "Late-binding closures: a lambda in a loop captures the variable, not the value; "
            "bind it with a default (lambda i=i: ...).",
            "Do not shadow builtins: variables named list, dict, id, type or sum break code "
            "further down the file.",
            "Never modify a list or dict while iterating it; iterate over a copy or build a new "
            "container.",
            "// is floor division (7 // 2 == 3); / is float division. Mixing ints and floats "
            "changes result types silently.",
            "str and bytes are different types; UnicodeDecodeError usually means someone mixed "
            "them. Decide which one a boundary speaks.",
            "copy.deepcopy for nested structures; list.copy() and dict.copy() are shallow, so "
            "inner containers are still shared.",
            "Floats are binary: 0.1 + 0.2 != 0.3; use decimal.Decimal for money and round() only "
            "for display.",
            "Circular imports mean the layout is wrong; move the shared code to a lower module "
            "instead of importing inside a function.",
            "d[key] raises on a missing key; d.get(key, default) or collections.defaultdict when "
            "absence is expected.",
        ],
    },
    "stdlib_map": {
        "title": "What the standard library offers, by task",
        "notes": [
            "Paths and files: pathlib, shutil, tempfile, os.path (legacy).",
            "Text and data formats: re, json, csv, textwrap, string, difflib, unicodedata.",
            "Dates and time: datetime, time, calendar; datetime.timezone.utc for UTC on 3.8 "
            "(zoneinfo needs 3.9+).",
            "Structures and algorithms: collections, itertools, heapq, bisect, array, functools.",
            "Numbers: math, statistics, decimal, fractions, random (seed it for reproducibility).",
            "Systems and CLIs: os, sys, subprocess, argparse, logging, signal.",
            "Persistence: sqlite3 for real queries; pickle only for trusted data.",
            "Networking: urllib.request and http.client without dependencies; socket for raw "
            "protocols; email for messages.",
            "Testing and quality: unittest, doctest, timeit, cProfile, typing.",
            "Concurrency: threading, multiprocessing, concurrent.futures, asyncio, queue.",
        ],
    },
}

# Common names for the same topic.
ALIASES = {
    "pep8": "style",
    "idioms": "style",
    "naming": "style",
    "formatting": "style",
    "type_hints": "typing",
    "types": "typing",
    "hints": "typing",
    "annotations": "typing",
    "structures": "data_structures",
    "datastructures": "data_structures",
    "containers": "data_structures",
    "collections": "data_structures",
    "generators": "iterators",
    "itertools": "iterators",
    "comprehensions": "iterators",
    "exceptions": "errors",
    "error_handling": "errors",
    "robustness": "errors",
    "paths": "files",
    "pathlib": "files",
    "io": "files",
    "encodings": "files",
    "unittest": "testing",
    "pytest": "testing",
    "tests": "testing",
    "perf": "performance",
    "optimization": "performance",
    "complexity": "performance",
    "threads": "concurrency",
    "threading": "concurrency",
    "async": "concurrency",
    "asyncio": "concurrency",
    "multiprocessing": "concurrency",
    "parallelism": "concurrency",
    "pyproject": "packaging",
    "pip": "packaging",
    "distribution": "packaging",
    "layout": "packaging",
    "design": "api_design",
    "interfaces": "api_design",
    "functions": "api_design",
    "refactoring": "api_design",
    "gotchas": "pitfalls",
    "gotcha": "pitfalls",
    "bugs": "pitfalls",
    "mistakes": "pitfalls",
    "stdlib": "stdlib_map",
    "standard_library": "stdlib_map",
    "modules": "stdlib_map",
}


def topic_list():
    """Every topic with its title, one per line."""
    return "\n".join("%s: %s" % (name, TOPICS[name]["title"]) for name in sorted(TOPICS))


def lookup(topic=""):
    """The notes for one topic, or the list of topics when the name is missing or unknown."""
    if not isinstance(topic, str) or not topic.strip():
        return "Call with one of these topics to read its notes:\n" + topic_list()
    key = topic.strip().lower().replace("-", "_").replace(" ", "_")
    key = ALIASES.get(key, key)
    if key in TOPICS:
        entry = TOPICS[key]
        return entry["title"] + ":\n" + "\n".join("- " + note for note in entry["notes"])
    close = difflib.get_close_matches(key, sorted(TOPICS), n=3, cutoff=0.6)
    hint = " Closest topics: %s." % ", ".join(close) if close else ""
    return "Unknown topic: %s.%s Topics:\n%s" % (topic, hint, topic_list())

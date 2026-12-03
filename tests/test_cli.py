"""Regression tests for the PyBot command-line interface."""
import os
import sys
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pybot  # noqa: E402


class FakeAgent(object):
    def __init__(self):
        self.tasks = []

    def run(self, task):
        self.tasks.append(task)
        return "Completed: " + task

    def reset(self):
        pass


class AgentCliTests(unittest.TestCase):
    def test_interactive_mode_runs_the_supplied_first_prompt(self):
        agent = FakeAgent()
        args = Namespace(prompt="create hello.py", interactive=True)
        output = StringIO()

        with mock.patch("builtins.input", side_effect=EOFError):
            with redirect_stdout(output):
                pybot.agent_chat(agent, args)

        self.assertEqual(agent.tasks, ["create hello.py"])
        self.assertIn("user: create hello.py", output.getvalue())
        self.assertIn("pybot: Completed: create hello.py", output.getvalue())


if __name__ == "__main__":
    unittest.main()

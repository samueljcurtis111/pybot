"""Offline tests for the OpenAI-compatible LLM client."""
import io
import json
import os
import unittest
from unittest import mock

from agent.llm import LLMClient, LLMError


class LLMClientTests(unittest.TestCase):
    def make_client(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            return LLMClient(base_url="http://localhost:11434/v1", model="test-model")

    def test_chat_sends_openai_compatible_tool_payload(self):
        response_body = {
            "choices": [{"message": {"role": "assistant", "content": "hello"}}]
        }
        response = io.BytesIO(json.dumps(response_body).encode("utf-8"))
        client = self.make_client()
        tools = [{"type": "function", "function": {"name": "read_file"}}]

        with mock.patch("agent.llm.urllib.request.urlopen", return_value=response) as urlopen:
            message = client.chat([{"role": "user", "content": "hi"}], tools=tools)

        self.assertEqual(message["content"], "hello")
        request = urlopen.call_args[0][0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["tools"], tools)
        self.assertEqual(payload["tool_choice"], "auto")

    def test_api_key_is_optional_for_local_endpoints(self):
        response_body = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
        response = io.BytesIO(json.dumps(response_body).encode("utf-8"))
        client = self.make_client()

        with mock.patch("agent.llm.urllib.request.urlopen", return_value=response) as urlopen:
            client.chat([{"role": "user", "content": "hi"}])

        request = urlopen.call_args[0][0]
        self.assertIsNone(request.get_header("Authorization"))

    def test_invalid_json_is_reported_as_llm_error(self):
        client = self.make_client()
        with mock.patch("agent.llm.urllib.request.urlopen", return_value=io.BytesIO(b"not json")):
            with self.assertRaises(LLMError):
                client.chat([{"role": "user", "content": "hi"}])

    def test_missing_or_invalid_assistant_message_is_reported(self):
        cases = [
            {"choices": []},
            {"choices": [{"message": None}]},
            {"choices": [{"message": "not an object"}]},
        ]
        for body in cases:
            with self.subTest(body=body):
                response = io.BytesIO(json.dumps(body).encode("utf-8"))
                with mock.patch("agent.llm.urllib.request.urlopen", return_value=response):
                    with self.assertRaises(LLMError):
                        self.make_client().chat([{"role": "user", "content": "hi"}])


if __name__ == "__main__":
    unittest.main()

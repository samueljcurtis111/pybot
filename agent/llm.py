"""A minimal client for an OpenAI-compatible chat completions API.

Standard library only, like the rest of PyBot. Point it at any service that serves
POST /chat/completions: Mistral, OpenAI, Ollama, vLLM, ...
"""
import json
import os
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MODEL = "mistral-large-latest"
REQUEST_TIMEOUT = 180.0


class LLMError(RuntimeError):
    """The model API could not be reached, or answered in a usable way."""


def _setting(explicit, *names):
    """The first value found: an explicit argument, then environment variables."""
    if explicit:
        return explicit
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


class LLMClient(object):
    """One endpoint and one model. chat() sends messages and returns the assistant reply."""

    def __init__(self, api_key=None, base_url=None, model=None, timeout=REQUEST_TIMEOUT):
        self.api_key = _setting(api_key, "PYBOT_API_KEY", "MISTRAL_API_KEY", "OPENAI_API_KEY")
        self.base_url = (_setting(base_url, "PYBOT_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = _setting(model, "PYBOT_MODEL") or DEFAULT_MODEL
        self.timeout = timeout

    def chat(self, messages, tools=None, temperature=0.2):
        """One chat completion: messages in, the assistant message (a dict) out."""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw_body = response.read()
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise LLMError("The API returned an invalid JSON response: %s" % error) from error
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = error.read().decode("utf-8", "replace")[:500]
            except Exception:  # noqa: BLE001 - the body is only for the message
                pass
            raise LLMError("The API returned HTTP %s: %s" % (error.code, detail)) from error
        except urllib.error.URLError as error:
            raise LLMError("Could not reach %s: %s" % (self.base_url, error.reason)) from error
        except OSError as error:
            raise LLMError("Could not reach %s: %s" % (self.base_url, error)) from error
        try:
            message = body["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise LLMError("Unexpected API response: %s" % json.dumps(body)[:500]) from error
        if not isinstance(message, dict):
            raise LLMError("Unexpected API response: assistant message must be an object")
        return message

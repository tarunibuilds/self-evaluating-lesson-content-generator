"""
Thin wrapper around the Anthropic API.

Kept as its own module (rather than calling anthropic.Anthropic() inline
everywhere) for one reason: it's the single seam where I swap in a
MockLLMClient for tests and for the offline sample run, without touching
graph logic. Same interface, two implementations.
"""

import os
import json
from typing import Optional


class LLMClient:
    """Real client -- calls the Anthropic API."""

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: Optional[str] = None):
        import anthropic

        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set. Export it or pass api_key= explicitly. "
                "See .env.example."
            )
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def complete(self, system: str, user: str, max_tokens: int = 2000, temperature: float = 0.7) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in resp.content if block.type == "text")


class GeminiLLMClient:
    """
    Free-tier alternative to LLMClient/GroqLLMClient. Same .complete(system, user)
    interface, so graph.py never needs to know which provider it's talking to.

    Uses Google's current unified SDK (`google-genai`, `from google import genai`)
    -- the older `google-generativeai` package is deprecated and conflicts with
    this one if both are installed.

    Get a free key (no credit card) at https://aistudio.google.com/apikey
    Default model is gemini-3.6-flash: fast, strong free-tier limits, good
    instruction-following for a generate/judge loop like this one.
    """

    def __init__(self, model: str = "gemini-3.6-flash", api_key: Optional[str] = None):
        from google import genai

        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY not set. Export it or pass api_key= explicitly. "
                "Get a free key at https://aistudio.google.com/apikey -- see .env.example."
            )
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def complete(self, system: str, user: str, max_tokens: int = 2000, temperature: float = 0.7) -> str:
        from google.genai import types

        resp = self.client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        return resp.text


class GroqLLMClient:
    """
    Free-tier alternative to LLMClient. Same .complete(system, user) interface,
    so graph.py never needs to know which provider it's talking to.

    Groq's free tier needs a Groq account (phone verification, no card) and
    gives generous rate limits on open models like Llama 3.3. Get a key at
    https://console.groq.com/keys
    """

    def __init__(self, model: str = "openai/gpt-oss-120b", api_key: Optional[str] = None):
        # NOTE: llama-3.3-70b-versatile was Groq's long-time flagship free model
        # but is being deprecated (announced June 2026). openai/gpt-oss-120b is
        # Groq's recommended replacement -- an open-weight 120B MoE model that
        # matches/beats o4-mini on many benchmarks, runs fast on Groq's LPUs,
        # and free-tier limits (1K requests/day, 200K tokens/day) comfortably
        # cover a two-call-per-attempt pipeline like this one.
        from groq import Groq

        api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY not set. Export it or pass api_key= explicitly. "
                "Get a free key at https://console.groq.com/keys -- see .env.example."
            )
        self.client = Groq(api_key=api_key)
        self.model = model

    def complete(self, system: str, user: str, max_tokens: int = 2000, temperature: float = 0.7) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content


class MockLLMClient:
    """
    Deterministic stand-in used by the test suite (tests/test_pipeline.py).

    It does NOT call any network. It plays back canned responses so the
    graph's control flow (generate -> evaluate -> conditional regenerate ->
    terminate) can be verified without an API key. This is what lets
    `pytest` pass in CI with zero credentials.
    """

    def __init__(self, script: list[str]):
        self.script = list(script)
        self.calls = 0

    def complete(self, system: str, user: str, max_tokens: int = 2000, temperature: float = 0.7) -> str:
        if self.calls >= len(self.script):
            raise AssertionError("MockLLMClient script exhausted -- test asked for more calls than scripted")
        out = self.script[self.calls]
        self.calls += 1
        return out


def parse_json_response(raw: str) -> dict:
    """Judge responses should be pure JSON, but strip fences defensively."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    return json.loads(cleaned.strip())

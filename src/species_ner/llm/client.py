"""Provider clients. Each returns a Completion with normalised token usage.

Normalisation: input_tokens = ALL prompt tokens (including cached ones); cached_tokens = the cached part.
SDKs are imported lazily so the core package needs no provider packages.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0      # includes reasoning/thinking tokens (billed as output)
    cached_tokens: int = 0
    stop_reason: str = ""


class LLM(Protocol):
    name: str

    def complete(self, prompt: str) -> Completion: ...


class EchoLLM:
    """Offline stub: predicts nothing, costs nothing."""

    name = "echo"

    def complete(self, prompt: str) -> Completion:
        return Completion("[]", input_tokens=len(prompt) // 4, output_tokens=2)


@dataclass
class AnthropicLLM:
    """Anthropic Messages API. Newest models reject temperature/thinking-off, so only send what is configured."""

    model: str
    effort: str | None = None          # output_config.effort, e.g. "low" (not supported on Haiku 4.5)
    temperature: float | None = None   # only for older models that accept it
    max_tokens: int = 1024
    api_key_env: str | None = None     # set => use this env var (never ANTHROPIC_*) together with base_url: third-party gateway
    base_url: str | None = None
    name: str = field(init=False)
    _client: object = field(init=False, default=None, repr=False)

    def __post_init__(self):
        label = "anthropic-gw" if self.base_url else "anthropic"
        self.name = f"{label}/{self.model}/effort={self.effort}/T={self.temperature}/max={self.max_tokens}"

    def complete(self, prompt: str) -> Completion:
        if self._client is None:
            import anthropic  # official route: ANTHROPIC_API_KEY (or an `ant auth login` profile) is read by the SDK
            if self.api_key_env:  # gateway route: explicit key + URL, deliberately NOT the ANTHROPIC_* variables
                key = os.environ.get(self.api_key_env)
                if not key:
                    raise RuntimeError(f"{self.api_key_env} is not set")
                self._client = anthropic.Anthropic(api_key=key, base_url=self.base_url)
            else:
                self._client = anthropic.Anthropic()
        kw: dict = dict(model=self.model, max_tokens=self.max_tokens,
                        messages=[{"role": "user", "content": prompt}])
        if self.effort:
            kw["output_config"] = {"effort": self.effort}
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        r = self._client.messages.create(**kw)
        u = r.usage
        cached = getattr(u, "cache_read_input_tokens", 0) or 0
        created = getattr(u, "cache_creation_input_tokens", 0) or 0
        text = "".join(b.text for b in r.content if b.type == "text")
        return Completion(text, u.input_tokens + cached + created, u.output_tokens, cached, r.stop_reason or "")


@dataclass
class OpenAICompatLLM:
    """OpenAI Chat Completions (also DeepSeek via base_url). `extra` passes model-specific params verbatim,
    e.g. {"reasoning_effort": "low"}; the pilot run surfaces any 400s for unsupported parameters."""

    model: str
    api_key_env: str = "OPENAI_API_KEY"
    base_url: str | None = None
    max_tokens: int = 2048
    max_tokens_param: str = "max_completion_tokens"   # DeepSeek uses "max_tokens"
    temperature: float | None = None
    extra: dict = field(default_factory=dict)
    name: str = field(init=False)
    _client: object = field(init=False, default=None, repr=False)

    def __post_init__(self):
        self.name = f"{'deepseek' if self.base_url else 'openai'}/{self.model}/T={self.temperature}/max={self.max_tokens}/{sorted(self.extra.items())}"

    def complete(self, prompt: str) -> Completion:
        if self._client is None:
            import openai
            key = os.environ.get(self.api_key_env)
            if not key:
                raise RuntimeError(f"{self.api_key_env} is not set")
            self._client = openai.OpenAI(api_key=key, base_url=self.base_url, max_retries=8)   # DeepSeek rate-limits by balance-based concurrency: back off and retry
        kw: dict = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                    self.max_tokens_param: self.max_tokens, **self.extra}
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        r = self._client.chat.completions.create(**kw)
        u = r.usage
        details = getattr(u, "prompt_tokens_details", None)
        cached = (getattr(details, "cached_tokens", 0) if details else 0) or getattr(u, "prompt_cache_hit_tokens", 0) or 0
        ch = r.choices[0]
        return Completion(ch.message.content or "", u.prompt_tokens, u.completion_tokens, cached, ch.finish_reason or "")


@dataclass
class ClaudeCLILLM:
    """Claude via `claude -p` (uses the user's Claude Code login / subscription, no API key needed).

    Stripped down for experiment hygiene: own minimal system prompt (replaces Claude Code's default), no tools,
    no skills, no settings/MCP, neutral cwd (no CLAUDE.md / memory), no session persistence, thinking off
    (MAX_THINKING_TOKENS=0) so results match the API route. Cost fields are LIST-PRICE equivalents; the real
    constraint is the subscription's usage limit. Not for bulk use: ~seconds per call, sequential.
    """

    model: str
    effort: str | None = None
    system: str = "You are a helpful assistant."
    timeout_s: int = 300
    name: str = field(init=False)

    def __post_init__(self):
        self.name = f"claude-cli/{self.model}/effort={self.effort}/think=0"

    def complete(self, prompt: str) -> Completion:
        import json
        import subprocess
        import tempfile

        cmd = ["claude", "-p", "--model", self.model, "--system-prompt", self.system, "--tools", "",
               "--disable-slash-commands", "--no-session-persistence", "--setting-sources", "",
               "--strict-mcp-config", "--output-format", "json"]
        if self.effort:
            cmd += ["--effort", self.effort]
        env = {**os.environ, "MAX_THINKING_TOKENS": "0"}
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=self.timeout_s,
                           cwd=tempfile.gettempdir(), env=env)
        try:
            j = json.loads(r.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"claude CLI returned non-JSON (exit {r.returncode}): {(r.stdout or r.stderr)[:300]}")
        if j.get("is_error"):
            raise RuntimeError(f"claude CLI error: {str(j.get('result'))[:300]}")
        u = j.get("usage", {})
        cached = u.get("cache_read_input_tokens", 0) or 0
        total_in = (u.get("input_tokens", 0) or 0) + cached + (u.get("cache_creation_input_tokens", 0) or 0)
        return Completion(j.get("result", "") or "", total_in, u.get("output_tokens", 0) or 0, cached, j.get("stop_reason", "") or "")

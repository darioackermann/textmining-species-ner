"""Model registry: IDs, run settings and prices (USD per 1M tokens: input, cached input, output).

Prices read 2026-12-20 (see report/worklog.md); RE-CHECK in each console before spending real money.
DeepSeek prices are the PEAK-hour ones, so the spending guard is conservative.
Settings follow each model's API constraints: the newest Claude models reject non-default temperature
(use effort), older ones accept temperature=0. OpenAI/DeepSeek params for the newest models are unverified:
the pilot run is what reveals unsupported parameters.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import os

from .client import AnthropicLLM, ClaudeCLILLM, EchoLLM, LLM, OpenAICompatLLM


@dataclass(frozen=True)
class ModelSpec:
    key: str
    make: Callable[[], LLM]
    price_in: float
    price_cached: float
    price_out: float
    note: str = ""


DEEPSEEK = dict(api_key_env="DEEPSEEK_API_KEY", base_url="https://api.deepseek.com", max_tokens_param="max_tokens",
                max_tokens=8192)  # thinking counts against the limit: 2048 truncated 4/100 v4-pro answers to empty

MODELS: dict[str, ModelSpec] = {m.key: m for m in [
    ModelSpec("claude-haiku-5-5", lambda: AnthropicLLM("claude-haiku-5-5", effort="low"), 0.10, 0.01, 0.50, "latest small; thinking on by default -> low effort"),
    ModelSpec("claude-haiku-4-5", lambda: AnthropicLLM("claude-haiku-4-5", temperature=0.0), 1.00, 0.10, 5.00, "established small"),
    ModelSpec("claude-sonnet-5-5", lambda: AnthropicLLM("claude-sonnet-5-5", effort="low"), 2.00, 0.10, 10.00, "optional mid-tier pair"),
    ModelSpec("claude-sonnet-4-6", lambda: AnthropicLLM("claude-sonnet-4-6", temperature=0.0), 3.00, 0.30, 15.00, "optional mid-tier pair"),
    ModelSpec("gpt-6.1-sol", lambda: OpenAICompatLLM("gpt-6.1-sol", extra={"reasoning_effort": "low"}), 2.00, 0.10, 10.00, "params unverified"),
    ModelSpec("gpt-4.1", lambda: OpenAICompatLLM("gpt-4.1", temperature=0.0), 2.00, 0.50, 8.00, "DEPRECATED: API shutdown 2027-01-14 -> never use for final runs"),
    ModelSpec("gpt-6.1-sol-healthcare", lambda: OpenAICompatLLM("gpt-6.1-sol-healthcare", extra={"reasoning_effort": "low"}), 4.00, 0.20, 20.00, "healthcare variant; official page $4/$20 (3rd parties say $2/$10 promo); no Batch price listed"),
    ModelSpec("gpt-5.4", lambda: OpenAICompatLLM("gpt-5.4", extra={"reasoning_effort": "low"}), 2.50, 0.25, 15.00, "previous-gen mid tier; no shutdown announced"),
    ModelSpec("gpt-5.4-mini", lambda: OpenAICompatLLM("gpt-5.4-mini", extra={"reasoning_effort": "low"}), 0.75, 0.075, 4.50, "previous-gen small tier; no shutdown announced"),
    ModelSpec("gpt-6-luna", lambda: OpenAICompatLLM("gpt-6-luna", extra={"reasoning_effort": "low"}), 0.10, 0.01, 0.50, "latest small tier (OpenAI's replacement for gpt-4.1)"),
    # DeepSeek v4 thinks by default (300-2400 output tokens/call). Main config: thinking on at LOW effort (~300-400 tokens/call,
    # comparable to "effort low" elsewhere). Thinking OFF is cheap but unreliable: with k=20 it copied the few-shot
    # example answers in 46/100 cases (see worklog). "-think": provider default effort (expensive).
    ModelSpec("deepseek-v4-pro", lambda: OpenAICompatLLM("deepseek-v4-pro", temperature=0.0, extra={"reasoning_effort": "low"}, **DEEPSEEK), 1.32, 0.044, 3.96, "peak-hour prices; thinking on, effort low"),
    ModelSpec("deepseek-v4-pro-nothink", lambda: OpenAICompatLLM("deepseek-v4-pro", temperature=0.0, extra={"extra_body": {"thinking": {"type": "disabled"}}}, **DEEPSEEK), 1.32, 0.044, 3.96, "thinking disabled; copies few-shot answers"),
    ModelSpec("deepseek-v4-pro-think", lambda: OpenAICompatLLM("deepseek-v4-pro", temperature=0.0, **DEEPSEEK), 1.32, 0.044, 3.96, "provider-default thinking (expensive)"),
    ModelSpec("deepseek-flash", lambda: OpenAICompatLLM("deepseek-flash", temperature=0.0, **DEEPSEEK), 0.30, 0.006, 1.20, "peak-hour prices"),
    # Claude through `claude -p` (subscription login, no API key). Prices = API list-price equivalents.
    ModelSpec("cli-claude-haiku-5-5", lambda: ClaudeCLILLM("claude-haiku-5-5", effort="low"), 0.10, 0.01, 0.50, "via claude CLI / subscription"),
    ModelSpec("cli-claude-haiku-4-5", lambda: ClaudeCLILLM("claude-haiku-4-5"), 1.00, 0.10, 5.00, "via claude CLI / subscription"),
    ModelSpec("cli-claude-sonnet-5-5", lambda: ClaudeCLILLM("claude-sonnet-5-5", effort="low"), 2.00, 0.10, 10.00, "via claude CLI / subscription"),
    ModelSpec("cli-claude-sonnet-4-6", lambda: ClaudeCLILLM("claude-sonnet-4-6"), 3.00, 0.30, 15.00, "via claude CLI / subscription"),
    # Claude through a THIRD-PARTY GATEWAY (not Anthropic): identity unverified until scripts/gateway_identity_check.py passes.
    ModelSpec("gw-claude-sonnet-5-5", lambda: AnthropicLLM("claude-sonnet-5-5", effort="low", api_key_env="ONEPROVIDER_API_KEY", base_url=os.environ.get("ONEPROVIDER_BASE_URL")), 2.00, 0.10, 10.00, "third-party gateway; list prices assumed"),
    ModelSpec("gw-claude-haiku-5-5", lambda: AnthropicLLM("claude-haiku-5-5", effort="low", api_key_env="ONEPROVIDER_API_KEY", base_url=os.environ.get("ONEPROVIDER_BASE_URL")), 0.10, 0.01, 0.50, "third-party gateway; list prices assumed"),
    ModelSpec("echo", lambda: EchoLLM(), 0, 0, 0, "offline stub"),
]}


def cost_usd(spec: ModelSpec, input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
    return ((input_tokens - cached_tokens) * spec.price_in + cached_tokens * spec.price_cached
            + output_tokens * spec.price_out) / 1e6

"""LLM access for the agent nodes: provider-agnostic, structured, logged.

Provider and model come from .env, so the model is swappable without code changes:
    LLM_PROVIDER = google | openai | anthropic | ollama
    LLM_MODEL    = e.g. gemini-flash-latest, gpt-4o-mini, claude-haiku-..., llama3.1
    LLM_TEMPERATURE (default 0.2), LLM_STRUCTURED_METHOD (optional override)

Two call styles:
* structured(): the model returns an object matching a Pydantic schema. Uses each
  provider's most reliable mode (Gemini: native JSON schema; OpenAI/Anthropic:
  function calling), then falls back to another mode, then to plain JSON parsing.
* tool_calls(): the model is given tool definitions (from MCP discovery) and
  answers with function calls. Used by the Planner.

Every call (prompt name, provider, model, full system + user messages, output,
latency, errors) is appended to logs/llm_calls.jsonl.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Type, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

# Structured-output methods to try, in order, per provider. Gemini's function-calling path
# mangles dict schemas ("Key 'parameters' is not supported"), so Gemini uses JSON schema only.
_METHODS = {"google": ["json_schema"], "openai": ["function_calling", "json_schema"],
            "anthropic": ["function_calling"], "ollama": ["json_schema"]}

# Errors that mean "the provider can't serve us right now": trying another method or
# parsing raw JSON would hit the same wall and burn quota, so stop and fall back at once.
_UNAVAILABLE = re.compile(r"\b(429|500|502|503|504)\b|RESOURCE_EXHAUSTED|UNAVAILABLE|overloaded|high demand|"
                          r"rate.?limit|quota|timed? ?out|DEADLINE_EXCEEDED", re.I)


def is_unavailable(err: BaseException | str) -> bool:
    return bool(_UNAVAILABLE.search(f"{type(err).__name__}: {err}" if isinstance(err, BaseException) else err))


class LLMError(RuntimeError):
    pass


def _status(msg: str) -> None:
    print(f"[llm] {msg}", file=sys.stderr, flush=True)


def _short(e: BaseException) -> str:
    """'GoogleAPIError: 503 UNAVAILABLE' rather than the provider's whole JSON body."""
    text = str(e).split("{", 1)[0].strip().rstrip(".") or str(e)[:80]
    return f"{type(e).__name__}: {text[:100]}"


def get_chat_model(provider: str | None = None, model: str | None = None, temperature: float | None = None):
    provider = (provider or os.getenv("LLM_PROVIDER", "google")).lower()
    model = model or os.getenv("LLM_MODEL")
    temperature = float(temperature if temperature is not None else os.getenv("LLM_TEMPERATURE", "0.2"))
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model or "gemini-flash-latest", temperature=temperature,
                                      max_retries=2, timeout=45)
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model or "gpt-4o-mini", temperature=temperature, max_retries=3, timeout=60)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model or "claude-haiku-4-5", temperature=temperature, max_retries=3, timeout=60)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model or "llama3.1", temperature=temperature,
                          base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    raise LLMError(f"LLM_PROVIDER={provider!r} is not supported (google, openai, anthropic, ollama)")


def _extract_json(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start:end + 1])


class LLMClient:
    def __init__(self, chat=None, provider: str | None = None, model: str | None = None,
                 log_path: str | Path | None = None):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "google")).lower()
        self.chat = chat if chat is not None else get_chat_model(self.provider, model)
        self.model = model or os.getenv("LLM_MODEL") or getattr(self.chat, "model", None) \
            or getattr(self.chat, "model_name", "unknown")
        override = os.getenv("LLM_STRUCTURED_METHOD")
        self.methods = [override] if override else _METHODS.get(self.provider, ["function_calling", "json_schema"])
        self.method = self.methods[0]
        self.log_path = Path(log_path) if log_path else Path(os.getenv("LOG_DIR", "logs")) / "llm_calls.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.log_prompts = os.getenv("LOG_PROMPTS", "true").lower() != "false"

    # ---- logging -------------------------------------------------------

    def _log(self, prompt: str, system: str, user: str, *, method: str, started: float,
             output: Any = None, error: str | None = None) -> None:
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "prompt": prompt, "provider": self.provider, "model": str(self.model), "method": method,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "output": output, "error": error,
        }
        if self.log_prompts:
            rec["system"], rec["user"] = system, user
        with self._lock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def _messages(self, system: str, user: str):
        from langchain_core.messages import HumanMessage, SystemMessage
        return [SystemMessage(content=system), HumanMessage(content=user)]

    # ---- structured output ---------------------------------------------

    def structured(self, prompt: str, system: str, user: str, schema: Type[T]) -> T:
        """Return a validated `schema` instance or raise LLMError after all fallbacks."""
        errors = []
        for method in self.methods:
            t0 = time.perf_counter()
            try:
                runnable = self.chat.with_structured_output(self._schema_for(schema), method=method)
                out = runnable.invoke(self._messages(system, user))
                obj = out if isinstance(out, schema) else schema.model_validate(out)
                self._log(prompt, system, user, method=method, started=t0, output=obj.model_dump())
                return obj
            except Exception as e:  # noqa: BLE001  (provider errors vary; try the next method)
                errors.append(f"{method}: {type(e).__name__}: {e}")
                self._log(prompt, system, user, method=method, started=t0, error=errors[-1])
                if is_unavailable(e):
                    _status(f"{prompt}: {self.provider} is unavailable or rate-limited "
                            f"({_short(e)}) after {time.perf_counter() - t0:.0f}s; using the rule-based fallback")
                    raise LLMError(f"unavailable: {errors[-1]}") from e
                _status(f"{prompt}: {method} failed after {time.perf_counter() - t0:.0f}s ({_short(e)}); trying the next method")

        # Last resort: ask for raw JSON and parse it ourselves.
        t0 = time.perf_counter()
        hint = ("\n\nReturn ONLY a JSON object (no prose, no code fence) that matches this JSON schema:\n"
                + json.dumps(schema.model_json_schema()))
        try:
            msg = self.chat.invoke(self._messages(system + hint, user))
            content = msg.content if isinstance(msg.content, str) else "".join(
                p.get("text", "") if isinstance(p, dict) else str(p) for p in msg.content)
            obj = schema.model_validate(_extract_json(content))
            self._log(prompt, system + hint, user, method="raw_json", started=t0, output=obj.model_dump())
            return obj
        except (Exception, ValidationError) as e:  # noqa: BLE001
            errors.append(f"raw_json: {type(e).__name__}: {e}")
            self._log(prompt, system + hint, user, method="raw_json", started=t0, error=errors[-1])
            _status(f"{prompt}: all structured-output methods failed; the agent will use its rule-based fallback")
        raise LLMError("; ".join(errors))

    def _schema_for(self, schema: Type[BaseModel]):
        """Gemini's converter drops '$defs', silently losing nested objects (the Router's
        constraints, the Answerer's picks). Give it a self-contained schema instead;
        the output is validated against the Pydantic model either way."""
        if self.provider != "google":
            return schema
        from .tools import simplify_schema
        inlined = simplify_schema(schema.model_json_schema())
        return {"title": schema.__name__, "description": (schema.__doc__ or schema.__name__).strip(), **inlined}

    # ---- tool calling ----------------------------------------------------

    def tool_calls(self, prompt: str, system: str, user: str, tools: list[dict]) -> tuple[list[dict], str]:
        """Bind `tools` (OpenAI-style function dicts) and return (tool_calls, text)."""
        t0 = time.perf_counter()
        try:
            msg = self.chat.bind_tools(tools).invoke(self._messages(system, user))
            calls = [{"name": c["name"], "args": c.get("args") or {}} for c in (getattr(msg, "tool_calls", None) or [])]
            text = msg.content if isinstance(msg.content, str) else ""
            self._log(prompt, system, user, method="tool_calls", started=t0, output={"tool_calls": calls, "text": text})
            return calls, text
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
            self._log(prompt, system, user, method="tool_calls", started=t0, error=err)
            _status(f"{prompt}: tool calling failed after {time.perf_counter() - t0:.0f}s ({_short(e)}); using the rule-based plan")
            raise LLMError(err) from e


# ---------------------------------------------------------------- test double

class FakeChatModel:
    """Scripted stand-in for a chat model (tests and offline demos).

    `script(kind, schema_or_tools, messages)` returns a dict for structured calls
    (kind="structured") or a list of {"name", "args"} for tool calls (kind="tools").
    Raising inside the script simulates a provider failure.
    """

    model = "fake"

    def __init__(self, script):
        self.script = script

    def with_structured_output(self, schema, method=None):
        """Like real models: a Pydantic class in -> instance out; a dict schema in -> dict out."""
        import types
        parent = self
        is_dict = isinstance(schema, dict)
        ident = types.SimpleNamespace(__name__=schema.get("title")) if is_dict else schema

        class _R:
            def invoke(self, messages):
                out = parent.script("structured", ident, messages)
                return out if is_dict else schema.model_validate(out)
        return _R()

    def bind_tools(self, tools):
        parent = self

        class _R:
            def invoke(self, messages):
                from langchain_core.messages import AIMessage
                calls = parent.script("tools", tools, messages)
                return AIMessage(content="", tool_calls=[{"name": c["name"], "args": c["args"], "id": f"call_{i}"}
                                                        for i, c in enumerate(calls)])
        return _R()

    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        return AIMessage(content=json.dumps(self.script("raw", None, messages)))

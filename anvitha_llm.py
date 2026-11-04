"""LLM and embedding providers for ANVITHA.

One small interface over three wire protocols:
  * Ollama (local)                 -> `ollama` Python client
  * OpenAI-compatible endpoints    -> `openai` Python client with a base_url
  * Anthropic (Claude)             -> official `anthropic` SDK (optional install)
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional

import numpy as np


class LLMError(RuntimeError):
    """Raised with a message that is safe to show in the UI."""


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    label: str
    kind: str  # "ollama" | "openai" | "anthropic"
    base_url: str
    key_env: Optional[str]
    embeddings: bool
    local: bool
    chat_model: str
    embed_model: str = ""
    json_mode: bool = True  # supports response_format={"type": "json_object"}


PROVIDERS: Dict[str, ProviderSpec] = {
    p.id: p
    for p in [
        ProviderSpec("ollama", "Ollama", "ollama", "http://localhost:11434", None, True, True,
                     "qwen3.5:0.8b", "nomic-embed-text"),
        ProviderSpec("lmstudio", "LM Studio", "openai", "http://localhost:1234/v1", None, True, True,
                     "", "", json_mode=False),
        ProviderSpec("openai", "OpenAI", "openai", "https://api.openai.com/v1", "OPENAI_API_KEY", True, False,
                     "gpt-5-mini", "text-embedding-3-small"),
        ProviderSpec("anthropic", "Anthropic (Claude)", "anthropic", "https://api.anthropic.com",
                     "ANTHROPIC_API_KEY", False, False, "claude-opus-5-5"),
        ProviderSpec("gemini", "Google Gemini", "openai",
                     "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", True, False,
                     "gemini-2.5-flash", "text-embedding-004"),
        ProviderSpec("openrouter", "OpenRouter", "openai", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
                     False, False, "openai/gpt-5-mini"),
        ProviderSpec("groq", "Groq", "openai", "https://api.groq.com/openai/v1", "GROQ_API_KEY", False, False,
                     "llama-3.1-8b-instant"),
        ProviderSpec("deepseek", "DeepSeek", "openai", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", False,
                     False, "deepseek-chat"),
        ProviderSpec("mistral", "Mistral", "openai", "https://api.mistral.ai/v1", "MISTRAL_API_KEY", True, False,
                     "mistral-small-latest", "mistral-embed"),
        ProviderSpec("together", "Together AI", "openai", "https://api.together.xyz/v1", "TOGETHER_API_KEY", True,
                     False, "meta-llama/Llama-3.3-70B-Instruct-Turbo", "BAAI/bge-base-en-v1.5"),
        ProviderSpec("xai", "xAI (Grok)", "openai", "https://api.x.ai/v1", "XAI_API_KEY", False, False,
                     "grok-3-mini"),
        ProviderSpec("custom", "Custom (OpenAI-compatible)", "openai", "", "CUSTOM_API_KEY", True, False, "",
                     "", json_mode=False),
    ]
}


def provider_spec(provider_id: str) -> ProviderSpec:
    spec = PROVIDERS.get(provider_id)
    if spec is None:
        raise LLMError(f"Unknown provider '{provider_id}'.")
    return spec


def api_key_for(spec: ProviderSpec) -> Optional[str]:
    if not spec.key_env:
        return None
    value = os.environ.get(spec.key_env, "").strip()
    return value or None


# ---------------------------------------------------------------------------
# JSON helpers (small models wrap JSON in prose or code fences)
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def parse_json(text: str) -> Optional[Any]:
    if not text:
        return None
    cleaned = _FENCE.sub("", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = re.sub(r",\s*([}\]])", r"\1", cleaned[start : i + 1])
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    return None
    return None


# ---------------------------------------------------------------------------
# Chat model
# ---------------------------------------------------------------------------


class ChatModel:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.provider = str(cfg.get("provider", "ollama"))
        self.spec = provider_spec(self.provider)
        self.model = str(cfg.get("model") or self.spec.chat_model)
        self.base_url = str(cfg.get("base_url") or self.spec.base_url).rstrip("/")
        self.num_ctx = int(cfg.get("num_ctx", 8192))
        self.timeout = float(cfg.get("timeout_seconds", 300))
        self.temperature = float(cfg.get("temperature", 0.1))
        self._sem = asyncio.Semaphore(max(1, int(cfg.get("concurrency", 1))))
        self._client: Any = None
        if not self.model:
            raise LLMError(f"Choose a model for {self.spec.label} in Settings.")

    @property
    def label(self) -> str:
        return f"{self.model} ({self.spec.label})"

    # -- clients ----------------------------------------------------------
    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        kind = self.spec.kind
        if kind == "ollama":
            import ollama

            self._client = ollama.AsyncClient(host=self.base_url, timeout=self.timeout)
        elif kind == "openai":
            from openai import AsyncOpenAI

            if not self.base_url:
                raise LLMError("Set a base URL for the custom provider in Settings.")
            key = api_key_for(self.spec)
            if self.spec.key_env and not key and not self.spec.local and self.provider != "custom":
                raise LLMError(f"Add your {self.spec.label} API key in Settings ({self.spec.key_env}).")
            self._client = AsyncOpenAI(api_key=key or "not-needed", base_url=self.base_url,
                                       timeout=self.timeout, max_retries=2)
        elif kind == "anthropic":
            try:
                import anthropic
            except ModuleNotFoundError as exc:
                raise LLMError("The Anthropic SDK is not installed. Run: pip install anthropic") from exc
            key = api_key_for(self.spec)
            if not key:
                raise LLMError("Add your Anthropic API key in Settings (ANTHROPIC_API_KEY).")
            kwargs: Dict[str, Any] = {"api_key": key, "timeout": self.timeout}
            if self.base_url and self.base_url != self.spec.base_url:
                kwargs["base_url"] = self.base_url
            self._client = anthropic.AsyncAnthropic(**kwargs)
        else:  # pragma: no cover - specs are static
            raise LLMError(f"Unsupported provider kind {kind}")
        return self._client

    def _wrap_error(self, exc: Exception) -> LLMError:
        if isinstance(exc, LLMError):
            return exc
        text = str(exc)
        if self.spec.kind == "ollama":
            if "not found" in text.lower():
                return LLMError(f"Model '{self.model}' is not installed. Run: ollama pull {self.model}")
            if "connect" in text.lower() or isinstance(exc, (ConnectionError, OSError)):
                return LLMError("Cannot reach Ollama. Start it with: ollama serve")
        return LLMError(f"{self.spec.label} error: {text[:300]}")

    # -- calls ------------------------------------------------------------
    async def complete(
        self,
        system: str,
        prompt: str,
        *,
        json_schema: Optional[Dict[str, Any]] = None,
        max_tokens: int = 1200,
    ) -> str:
        """Single non-streaming completion. With json_schema the reply is JSON text."""
        async with self._sem:
            try:
                return await asyncio.wait_for(
                    self._complete(system, prompt, json_schema, max_tokens), timeout=self.timeout
                )
            except asyncio.TimeoutError as exc:
                raise LLMError(
                    f"{self.label} did not answer within {int(self.timeout)}s. "
                    "Raise llm.timeout_seconds in config.json or pick a faster model."
                ) from exc
            except Exception as exc:  # noqa: BLE001
                raise self._wrap_error(exc) from exc

    async def _complete(self, system: str, prompt: str, schema: Optional[Dict[str, Any]], max_tokens: int) -> str:
        client = self._get_client()
        kind = self.spec.kind
        if kind == "ollama":
            resp = await client.chat(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                format=schema if schema else None,
                think=False if self._supports_think_flag() else None,
                options={"temperature": self.temperature, "num_ctx": self.num_ctx, "num_predict": max_tokens},
                keep_alive="30m",
            )
            return (resp.message.content or "").strip()
        if kind == "openai":
            messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
            kwargs: Dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                                      "temperature": self.temperature}
            if schema and self.spec.json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                resp = await client.chat.completions.create(**kwargs)
            except Exception as exc:  # some models reject response_format / temperature
                if "response_format" in str(exc) or "temperature" in str(exc):
                    kwargs.pop("response_format", None)
                    kwargs.pop("temperature", None)
                    resp = await client.chat.completions.create(**kwargs)
                else:
                    raise
            return (resp.choices[0].message.content or "").strip()
        # anthropic
        sys_text = system + ("\nReply with a single JSON object and nothing else." if schema else "")
        resp = await client.messages.create(
            model=self.model,
            max_tokens=max(max_tokens, 1024),
            system=sys_text,
            messages=[{"role": "user", "content": prompt}],
        )
        if resp.stop_reason == "refusal":
            raise LLMError("Claude declined this request.")
        return "".join(b.text for b in resp.content if b.type == "text").strip()

    def _supports_think_flag(self) -> bool:
        # Thinking models (qwen3/qwen3.5, deepseek-r1, gpt-oss...) are much faster with think=False.
        name = self.model.lower()
        return any(tag in name for tag in ("qwen3", "deepseek-r1", "magistral", "gpt-oss", "phi4-reasoning"))

    async def stream(self, system: str, messages: List[Dict[str, str]], max_tokens: int = 1500) -> AsyncIterator[str]:
        """Stream text deltas for a chat conversation."""
        async with self._sem:
            try:
                client = self._get_client()
                kind = self.spec.kind
                if kind == "ollama":
                    stream = await client.chat(
                        model=self.model,
                        messages=[{"role": "system", "content": system}, *messages],
                        stream=True,
                        think=False if self._supports_think_flag() else None,
                        options={"temperature": self.temperature, "num_ctx": self.num_ctx,
                                 "num_predict": max_tokens},
                        keep_alive="30m",
                    )
                    async for part in stream:
                        text = part.message.content or ""
                        if text:
                            yield text
                elif kind == "openai":
                    stream = await client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "system", "content": system}, *messages],
                        max_tokens=max_tokens,
                        stream=True,
                    )
                    async for chunk in stream:
                        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                            yield chunk.choices[0].delta.content
                else:
                    async with client.messages.stream(
                        model=self.model,
                        max_tokens=max(max_tokens, 1024),
                        system=system,
                        messages=messages,
                    ) as stream:
                        async for text in stream.text_stream:
                            yield text
                        final = await stream.get_final_message()
                        if final.stop_reason == "refusal":
                            raise LLMError("Claude declined this request.")
            except Exception as exc:  # noqa: BLE001
                raise self._wrap_error(exc) from exc

    async def warmup(self) -> None:
        """Load a local model into memory so the first real call is fast."""
        if self.spec.kind != "ollama":
            return
        try:
            await self._get_client().generate(model=self.model, prompt="", keep_alive="30m")
        except Exception:  # noqa: BLE001 - best effort
            pass


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


class Embedder:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.provider = str(cfg.get("provider", "ollama"))
        self.spec = provider_spec(self.provider)
        if not self.spec.embeddings:
            raise LLMError(f"{self.spec.label} does not offer embeddings. Pick another embedding provider.")
        self.model = str(cfg.get("model") or self.spec.embed_model)
        self.base_url = str(cfg.get("base_url") or self.spec.base_url).rstrip("/")
        self.timeout = float(cfg.get("timeout_seconds", 120))
        self.batch = int(cfg.get("batch_size", 32))
        self._client: Any = None
        if not self.model:
            raise LLMError(f"Choose an embedding model for {self.spec.label} in Settings.")

    @property
    def label(self) -> str:
        return f"{self.model} ({self.spec.label})"

    def _prefix(self, kind: str) -> str:
        # nomic-embed-text is trained with task prefixes; using them improves retrieval.
        if "nomic" in self.model.lower():
            return "search_query: " if kind == "query" else "search_document: "
        return ""

    async def embed(self, texts: List[str], kind: str = "document") -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        prefix = self._prefix(kind)
        items = [prefix + t[:6000] for t in texts]
        out: List[List[float]] = []
        try:
            for i in range(0, len(items), self.batch):
                chunk = items[i : i + self.batch]
                out.extend(await asyncio.wait_for(self._embed(chunk), timeout=self.timeout))
        except asyncio.TimeoutError as exc:
            raise LLMError(f"Embedding model {self.label} timed out.") from exc
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            text = str(exc)
            if self.spec.kind == "ollama" and "not found" in text.lower():
                raise LLMError(f"Embedding model '{self.model}' is not installed. Run: ollama pull {self.model}") from exc
            raise LLMError(f"Embedding error ({self.spec.label}): {text[:300]}") from exc
        mat = np.asarray(out, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    async def _embed(self, chunk: List[str]) -> List[List[float]]:
        if self._client is None:
            if self.spec.kind == "ollama":
                import ollama

                self._client = ollama.AsyncClient(host=self.base_url, timeout=self.timeout)
            else:
                from openai import AsyncOpenAI

                key = api_key_for(self.spec)
                if self.spec.key_env and not key and not self.spec.local and self.provider != "custom":
                    raise LLMError(f"Add your {self.spec.label} API key in Settings ({self.spec.key_env}).")
                self._client = AsyncOpenAI(api_key=key or "not-needed", base_url=self.base_url,
                                           timeout=self.timeout)
        if self.spec.kind == "ollama":
            resp = await self._client.embed(model=self.model, input=chunk, keep_alive="30m")
            return [list(v) for v in resp.embeddings]
        resp = await self._client.embeddings.create(model=self.model, input=chunk)
        return [d.embedding for d in resp.data]


# ---------------------------------------------------------------------------
# Model listing / connection tests
# ---------------------------------------------------------------------------


async def list_models(provider_id: str, base_url: str = "") -> List[str]:
    spec = provider_spec(provider_id)
    url = (base_url or spec.base_url).rstrip("/")
    try:
        if spec.kind == "ollama":
            import ollama

            resp = await ollama.AsyncClient(host=url, timeout=10).list()
            return sorted(m.model for m in resp.models)
        if spec.kind == "openai":
            from openai import AsyncOpenAI

            if not url:
                return []
            client = AsyncOpenAI(api_key=api_key_for(spec) or "not-needed", base_url=url, timeout=15)
            page = await client.models.list()
            return sorted(m.id for m in page.data)
        import anthropic

        key = api_key_for(spec)
        if not key:
            return []
        client = anthropic.AsyncAnthropic(api_key=key, timeout=15)
        page = await client.models.list()
        return [m.id for m in page.data]
    except ModuleNotFoundError as exc:
        raise LLMError("The Anthropic SDK is not installed. Run: pip install anthropic") from exc
    except Exception as exc:  # noqa: BLE001
        raise LLMError(f"Could not list {spec.label} models: {str(exc)[:200]}") from exc

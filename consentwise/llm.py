"""LLM client. Providers: anthropic (your key) or free OpenAI-compatible ones.
Every provider exposes: chat_json(system, user) -> dict."""

from __future__ import annotations

import hashlib
import json 
import logging 
import os 
import re 
import threading 
from pathlib import Path

log = logging.getLogger(__name__)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover
    pass

PROVIDERS: dict[str, dict] = {
    "anthropic": dict(kind="anthropic", key_env="ANTHROPIC_API_KEY", model="claude-haiku-5-5"),
    "ollama": dict(kind="openai", base_url="http://localhost:11434/v1", key_env=None, model="qwen2.5:7b-instruct")
}


class LLMError(RuntimeError):
    pass


def extract_json(text: str) -> dict:
    """Models sometimes wrap JSON in prose or ``` fences; cut out the {...} part."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"no JSON object in model output: {text[:120]!r}")
    return json.loads(text[start : end + 1])


class LLMClient:
    MAX_CONSECUTIVE_FAILURES = 3

    def __init__(self, provider: str, model: str | None = None):
        if provider not in PROVIDERS:
            raise LLMError(f"unknown provider {provider!r}; choose from {sorted(PROVIDERS)}")
        cfg = PROVIDERS[provider]
        key = os.getenv(cfg["key_env"]) if cfg["key_env"] else "ollama"
        if not key:
            raise LLMError(f"{cfg['key_env']} is not set (put it in .env)")
        self.provider = provider
        self.kind = cfg["kind"]
        self.model = model or os.getenv("LLM_MODEL") or cfg["model"]
        self._json_mode = True
        self._failures = 0
        self._cache = _Cache()

        if self.kind == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic(api_key=key, timeout=90, max_retries=0)
        else:
            return ("api is not working")

    @property
    def disabled(self) -> bool:
        """Circuit breaker: stop calling after repeated failures (bad key, no credit, server down)."""
        return self._failures >= self.MAX_CONSECUTIVE_FAILURES

    def _complete(self, system: str, user: str, max_tokens: int) -> str:
        if self.kind == "anthropic":
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                # No temperature argument: anthropic SDK 2.x does not accept one.
                system=system + "\n\nReply with a single JSON object and nothing else.",
                messages=[{"role": "user", "content": user}],
            )
            return resp.content[0].text # type: ignore
        kwargs = dict(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
            max_tokens=max_tokens,
        )
        if self._json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self._client.chat.completions.create(**kwargs) # type: ignore 
        return resp.choices[0].message.content or ""

    def chat_json(self, system: str, user: str, retries: int = 2, max_tokens: int = 1200) -> dict:
        key = hashlib.sha256(f"{self.provider}|{self.model}|{max_tokens}|{system}|{user}".encode()).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            return json.loads(json.dumps(cached))  # copy, so callers can't mutate the cache
        if self.disabled:
            raise LLMError("LLM disabled after repeated failures")
        last: Exception | None = None
        for _ in range(retries):
            try:
                data = extract_json(self._complete(system, user, max_tokens))
                self._failures = 0
                self._cache.put(key, data)
                return data
            except Exception as e:  # network, rate limit, malformed JSON, auth, credit
                last = e
                if self.kind == "openai":
                    self._json_mode = False  # some providers reject response_format
        self._failures += 1
        raise LLMError(f"{self.provider} call failed: {last}")


class _Cache:
    def __init__(self) -> None:
        self.enabled = os.getenv("CW_CACHE", "1") != "0"
        self.path = Path(os.getenv("CW_CACHE_PATH", '.cache')) / "llm_cache.json"
        self._data: dict[str, dict] = {} 
        self._lock = threading.Lock()
        if self.enabled and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self._data[row["k"]] = row["v"]
                except (ValueError, KeyError):
                    continue

    def get(self, key: str) -> dict | None:
        return self._data.get(key) if self.enabled else None 

    def put(self, key: str, value: dict) -> None: 
        if not self.enabled:
            return 
        with self._lock:
            self._data[key] = value 
            try: 
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")
            except OSError as e:
                log.warning(f"LLM cache not written: %s", e)
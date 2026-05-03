"""Anthropic Claude client wrapper.

Centralizes:
- env-based key loading (never hardcoded)
- transient error retries
- response caching to disk by (model, system, messages) hash so reruns
  are deterministic and free
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import List, Optional

from anthropic import Anthropic, APIStatusError, APIConnectionError, RateLimitError


class LLMClient:
    """Minimal wrapper. Reads API key from env. Caches responses to disk."""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        max_retries: int = 4,
    ):
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key or api_key.startswith("PASTE_"):
            raise RuntimeError(
                "ANTHROPIC_API_KEY missing. Set it in `.env` (root of repo)."
            )
        self.client = Anthropic(api_key=api_key)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries

    def _cache_key(self, model: str, system: str, messages: list, **kw) -> str:
        payload = json.dumps(
            {"model": model, "system": system, "messages": messages, "kw": kw},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> Optional[str]:
        if not self.cache_dir:
            return None
        p = self.cache_dir / f"{key}.json"
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text())
            return data.get("text")
        except Exception:
            return None

    def _cache_put(self, key: str, text: str, meta: dict) -> None:
        if not self.cache_dir:
            return
        p = self.cache_dir / f"{key}.json"
        p.write_text(json.dumps({"text": text, "meta": meta}, ensure_ascii=False))

    def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int = 1500,
        temperature: float = 0.0,
        use_cache: bool = True,
    ) -> str:
        messages = [{"role": "user", "content": user}]
        key = self._cache_key(
            model, system, messages, max_tokens=max_tokens, temperature=temperature
        )
        if use_cache:
            hit = self._cache_get(key)
            if hit is not None:
                return hit

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.messages.create(
                    model=model,
                    system=system,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                # Concatenate text blocks (we ignore tool_use blocks here).
                text = "".join(
                    block.text for block in resp.content if getattr(block, "type", None) == "text"
                )
                if use_cache:
                    self._cache_put(
                        key,
                        text,
                        meta={
                            "model": resp.model,
                            "input_tokens": getattr(resp.usage, "input_tokens", None),
                            "output_tokens": getattr(resp.usage, "output_tokens", None),
                        },
                    )
                return text
            except (RateLimitError, APIConnectionError) as e:
                last_err = e
                time.sleep(2 ** attempt)
            except APIStatusError as e:
                # 5xx -> retry, 4xx -> raise
                if 500 <= e.status_code < 600:
                    last_err = e
                    time.sleep(2 ** attempt)
                else:
                    raise
        raise RuntimeError(f"LLM call failed after {self.max_retries} retries: {last_err}")


__all__ = ["LLMClient"]

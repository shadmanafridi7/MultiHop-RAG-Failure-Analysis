"""LLM answer generation through the DeepSeek API (OpenAI-compatible, temperature 0).

Every response is cached on disk, keyed by the exact request. Re-running the
experiments therefore reproduces the same answers without new API calls, even if
the hosted model changes later. The API key is read from the DEEPSEEK_API_KEY
environment variable or from a local ``.env`` file, and is never written to disk
by this code.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from .config import CFG, ROOT, Config

ABSTAIN = "Insufficient information."
CACHE_PATH = ROOT / "results" / "llm_cache.jsonl"

SYSTEM_PROMPT = "You answer questions strictly from the news excerpts you are given."

USER_TEMPLATE = """News excerpts:

{context}

Question: {question}

Rules:
- Use only the excerpts above.
- Reply with the final answer only, with no explanation: a name or short phrase, or "Yes" / "No" for a yes-or-no question.
- If the excerpts do not contain enough information to answer, reply exactly: {abstain}

Answer:"""


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{n}] {c['text']}" for n, c in enumerate(chunks, start=1))


def build_user_prompt(question: str, chunks: list[dict]) -> str:
    return USER_TEMPLATE.format(context=format_context(chunks), question=question, abstain=ABSTAIN)


def load_api_key(env_file: Path = ROOT / ".env") -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and name.strip() == "DEEPSEEK_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not set. Export it or add it to the .env file (see .env.example)."
        )
    return key


class DeepSeekGenerator:
    def __init__(self, cfg: Config = CFG, cache_path: Path = CACHE_PATH):
        self.cfg = cfg
        self.cache_path = Path(cache_path)
        self._key: str | None = None  # only needed on a cache miss
        self._lock = threading.Lock()
        self.new_calls = 0
        self.spent = {"prompt_tokens": 0, "cached_prompt_tokens": 0, "output_tokens": 0}
        self._cache: dict[str, dict] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._cache[row["key"]] = row["response"]

    def payload(self, system: str, user: str, max_tokens: int) -> dict:
        return {
            "model": self.cfg.llm_model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "thinking": {"type": "disabled"},
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
        }

    def complete(self, system: str, user: str, max_tokens: int) -> dict:
        body = self.payload(system, user, max_tokens)
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        with self._lock:
            if self.new_calls >= self.cfg.llm_max_new_calls:
                raise RuntimeError(
                    f"stopped: reached the cap of {self.cfg.llm_max_new_calls} new API calls "
                    "(Config.llm_max_new_calls). Cached answers are kept."
                )
            self.new_calls += 1
        data = self._post(body)
        choice = data["choices"][0]
        usage = data.get("usage", {})
        response = {
            "text": (choice["message"].get("content") or "").strip(),
            "finish_reason": choice.get("finish_reason"),
            "model": data.get("model"),
            "system_fingerprint": data.get("system_fingerprint"),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "cached_prompt_tokens": usage.get("prompt_cache_hit_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "created": data.get("created"),
        }
        with self._lock:
            for name in self.spent:
                self.spent[name] += response[name]
            self._cache[key] = response
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "response": response}, ensure_ascii=False) + "\n")
        return response

    def _post(self, body: dict, attempts: int = 6) -> dict:
        if self._key is None:
            self._key = load_api_key()
        request = urllib.request.Request(
            self.cfg.llm_base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"},
        )
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(request, timeout=120) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                # 4xx errors other than rate limiting will not fix themselves.
                if e.code not in (408, 429) and e.code < 500:
                    raise RuntimeError(f"DeepSeek API error {e.code}: {detail}") from None
                error: Exception = RuntimeError(f"DeepSeek API error {e.code}: {detail}")
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                error = e
            if attempt == attempts - 1:
                raise error
            time.sleep(2 ** attempt)
        raise AssertionError("unreachable")

    def cost_summary(self) -> str:
        """Tokens and estimated off-peak cost of the new calls made by this process."""
        s, c = self.spent, self.cfg
        miss = s["prompt_tokens"] - s["cached_prompt_tokens"]
        usd = (miss * c.price_input_miss + s["cached_prompt_tokens"] * c.price_input_hit
               + s["output_tokens"] * c.price_output) / 1e6
        return (f"new API calls: {self.new_calls}, input tokens: {s['prompt_tokens']} "
                f"({s['cached_prompt_tokens']} cached), output tokens: {s['output_tokens']}, "
                f"estimated cost: ${usd:.4f} off-peak / ${2 * usd:.4f} peak")

    def generate(self, question: str, chunks: list[dict]) -> dict:
        r = self.complete(SYSTEM_PROMPT, build_user_prompt(question, chunks), self.cfg.max_new_tokens)
        return {
            "answer": r["text"], "finish_reason": r["finish_reason"], "llm_model": r["model"],
            "prompt_tokens": r["prompt_tokens"], "output_tokens": r["output_tokens"],
        }

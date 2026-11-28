"""LLM clients: any OpenAI-compatible chat endpoint, and a scripted fake for tests."""

import json
import os
import re
import urllib.request

_CODE = re.compile(r"```python\s*\n(.*?)```", re.S)


def extract_code(text: str) -> str | None:
    blocks = _CODE.findall(text or "")
    return blocks[-1].strip() if blocks else None


class _Priced:
    price_in: float  # dollars per million input tokens
    price_out: float
    max_tokens: int

    def cost(self, in_tok: int, out_tok: int) -> float:
        return (in_tok * self.price_in + out_tok * self.price_out) / 1e6

    def worst_case(self, prompt: str) -> float:
        return self.cost(len(prompt) // 3 + 1, self.max_tokens)


class ChatClient(_Priced):
    """POST {base_url}/chat/completions. The key comes from KERNELREF_API_KEY and is never stored elsewhere."""

    def __init__(self, base_url: str, model: str, price_in: float, price_out: float, max_tokens: int = 8000,
                 timeout: float = 600):
        self.base_url, self.model, self.timeout = base_url.rstrip("/"), model, timeout
        self.price_in, self.price_out, self.max_tokens = price_in, price_out, max_tokens

    def complete(self, messages: list[dict]) -> tuple[str, int, int]:
        body = json.dumps({"model": self.model, "messages": messages, "max_tokens": self.max_tokens}).encode()
        headers = {"Content-Type": "application/json"}
        key = os.environ.get("KERNELREF_API_KEY")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions", body, headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.load(r)
        usage = out.get("usage") or {}
        return out["choices"][0]["message"]["content"], usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)


class FakeLLM(_Priced):
    """Replies from a script of (text, input_tokens, output_tokens); records the prompts it was given."""

    def __init__(self, replies, price_in: float = 0.0, price_out: float = 0.0, max_tokens: int = 1000):
        self.replies, self.prompts = list(replies), []
        self.price_in, self.price_out, self.max_tokens = price_in, price_out, max_tokens

    def worst_case(self, prompt: str) -> float:
        return self.cost(self.replies[0][1], self.max_tokens) if self.replies else 0.0

    def complete(self, messages):
        self.prompts.append(messages[-1]["content"])
        return self.replies.pop(0)

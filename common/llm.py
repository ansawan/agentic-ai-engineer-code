"""Shared LLM helpers for the companion code.

Every example works in three modes, chosen automatically:
  1. ANTHROPIC_API_KEY set           -> real Claude models (Anthropic SDK)
  2. OPENAI_API_KEY or LLM_BASE_URL  -> any OpenAI-compatible API (OpenAI, Ollama, ...)
  3. nothing set                     -> MOCK mode: deterministic fake answers, no internet, no cost

Mock mode lets you run and test every example while learning. Answers are simple
on purpose; switch to a real key to see real model behaviour.
"""
from __future__ import annotations
import json, os, re
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")   # check docs.claude.com for current model names
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def mode() -> str:
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("OPENAI_API_KEY") or os.getenv("LLM_BASE_URL"):
        return "openai"
    return "mock"


# ---------------------------------------------------------------- mock objects
# They copy the shape of Anthropic SDK responses, so the same loop code works.
@dataclass
class Block:
    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict = field(default_factory=dict)


@dataclass
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass
class Response:
    content: list
    stop_reason: str
    usage: Usage


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)          # rough rule: 1 token is about 4 characters


def _flatten(messages) -> str:
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append(c)
        else:
            for b in c:
                if isinstance(b, dict):
                    out.append(str(b.get("content", b.get("text", ""))))
                else:
                    out.append(getattr(b, "text", ""))
    return "\n".join(out)


class MockMessages:
    """Very small rule-based stand-in for client.messages."""

    def create(self, model=None, max_tokens=512, messages=None, system=None, tools=None, temperature=None, **kw):
        messages = messages or []
        last = messages[-1]["content"] if messages else ""
        prompt = _flatten(messages)
        # 1) tool use: if tools are offered and no tool result came back yet, call the first matching tool
        has_result = isinstance(last, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in last)
        if tools and not has_result:
            tool = _pick_tool(tools, prompt)
            if tool:
                args = _guess_args(tool, prompt)
                blk = Block(type="tool_use", id=f"toolu_mock_{len(messages)}", name=tool["name"], input=args)
                return Response([blk], "tool_use", Usage(_tokens(prompt), 20))
        if has_result:
            data = [b.get("content") for b in last if isinstance(b, dict)]
            text = f"Here is what I found: {data[0]}"
            return Response([Block(type="text", text=text)], "end_turn", Usage(_tokens(prompt), _tokens(text)))
        text = mock_text(prompt, system or "")
        return Response([Block(type="text", text=text)], "end_turn", Usage(_tokens(prompt + (system or "")), _tokens(text)))

    def stream(self, **kw):
        return _MockStream(text_of(self.create(**kw)))


class _MockStream:
    def __init__(self, text): self.text = text
    def __enter__(self): return self
    def __exit__(self, *a): return False
    @property
    def text_stream(self):
        for w in self.text.split(" "):
            yield w + " "


class MockClient:
    messages = MockMessages()


def _pick_tool(tools, prompt):
    p = prompt.lower()
    for t in tools:
        words = re.findall(r"[a-z]+", (t["name"] + " " + t.get("description", "")).lower())
        if any(w in p for w in words if len(w) > 4):
            return t
    return tools[0]


def _guess_args(tool, prompt):
    args = {}
    for name, spec in tool.get("input_schema", {}).get("properties", {}).items():
        if "id" in name:
            m = re.search(r"\b[A-Z]-?\d{3,}\b", prompt)
            args[name] = m.group(0) if m else "UNKNOWN"
        elif spec.get("type") == "number":
            m = re.search(r"\d+(\.\d+)?", prompt)
            args[name] = float(m.group(0)) if m else 0
        else:
            args[name] = prompt.strip().split("\n")[-1][:80]
    return args


def mock_text(prompt: str, system: str = "") -> str:
    """Deterministic fake answers that keep the examples meaningful."""
    p = prompt.lower()
    if "json" in p and "category" in p:
        cat = "billing" if any(w in p for w in ("refund", "invoice", "charge", "payment")) else (
              "technical" if any(w in p for w in ("error", "bug", "crash", "login")) else "other")
        return json.dumps({"category": cat, "urgency": 4 if "urgent" in p else 2, "reason": "keyword match (mock)"})
    if "json" in p and "vendor" in p:
        inv = re.search(r"<invoice>(.*?)</invoice>", prompt, re.S)
        prompt = inv.group(1) if inv else prompt
        vendor = re.search(r"(?:[Ff]rom|[Vv]endor)[:\s]+([A-Z][\w& ]+?)(?:\n|,|\.|$)", prompt)
        total = re.search(r"total[:\s]*\$?([\d,]+\.?\d*)", prompt, re.I)
        due = re.search(r"due[:\s]*(\d{4}-\d{2}-\d{2})", prompt, re.I)
        return json.dumps({"vendor": vendor.group(1).strip() if vendor else "Unknown",
                           "total": float(total.group(1).replace(",", "")) if total else 0.0,
                           "currency": "USD", "due_date": due.group(1) if due else None})
    if "score each criterion" in p or "grading" in p:
        return json.dumps({"correctness": 4, "completeness": 4, "tone": 5, "reason": "mock judge"})
    if "<documents>" in p:
        docs = re.findall(r"<doc[^>]*source='([^']+)'[^>]*>(.*?)</doc>", prompt, re.S)
        q = re.search(r"<question>(.*?)</question>", prompt, re.S)
        qwords = set(re.findall(r"[a-z]{4,}", (q.group(1) if q else "").lower()))
        best = max(docs, key=lambda d: len(qwords & set(re.findall(r"[a-z]{4,}", d[1].lower()))), default=None)
        if not best or not (qwords & set(re.findall(r"[a-z]{4,}", best[1].lower()))):
            return "I don't know based on the handbook."
        return f"{best[1].strip()} [{best[0]}]"
    if "summarise these findings" in p:
        m = re.search(r'"url": "([^"]+)", "text": "([^"]+)"', prompt)
        return f"{m.group(2)} ({m.group(1)})" if m else "No findings."
    if "classify" in p:
        return "simple" if len(prompt) < 400 and "refund" not in p else "complex"
    if "draft" in p and "reply" in p:
        return "Hello! Thanks for reaching out. We are looking into this and will update you within 24 hours."
    return "(mock answer) " + " ".join(prompt.split()[-25:])


# ---------------------------------------------------------------- public helpers
def text_of(resp) -> str:
    """Join every text block in a reply (a reply can also hold thinking or tool_use blocks)."""
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


def get_client():
    """Returns an Anthropic-style client: the real SDK, or the mock."""
    if mode() == "anthropic":
        import anthropic
        return anthropic.Anthropic()
    return MockClient()


def chat(prompt: str, system: str | None = None, max_tokens: int = 600, temperature: float = 0.2) -> str:
    """One simple call that works in all three modes."""
    m = mode()
    if m == "anthropic":
        r = get_client().messages.create(model=ANTHROPIC_MODEL, max_tokens=max_tokens, temperature=temperature,
                                         system=system or "", messages=[{"role": "user", "content": prompt}])
        return text_of(r)
    if m == "openai":
        from openai import OpenAI
        client = OpenAI(base_url=os.getenv("LLM_BASE_URL") or None, api_key=os.getenv("OPENAI_API_KEY", "ollama"))
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        r = client.chat.completions.create(model=OPENAI_MODEL, messages=msgs, max_tokens=max_tokens, temperature=temperature)
        return r.choices[0].message.content
    return mock_text(prompt, system or "")


def chat_json(prompt: str, **kw) -> dict:
    """Ask for JSON and parse it, tolerating ```json fences."""
    text = chat(prompt, **kw).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    return json.loads(text)

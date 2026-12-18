"""Shared LLM helpers for the companion code.

Choose a backend with LLM_MODE (anthropic | openai | local | mock). If LLM_MODE is not set:
  1. ANTHROPIC_API_KEY set  -> real Claude models (Anthropic SDK)
  2. OPENAI_API_KEY set     -> the official OpenAI API (OPENAI_BASE_URL only if you set it on purpose)
  3. LOCAL_BASE_URL set     -> a local OpenAI-compatible server such as Ollama (dummy key, never your real key)
  4. nothing set            -> MOCK mode: fixed fake answers, no internet, no cost

Mock mode tests parsing and control flow only. It cannot show retrieval quality, judge
calibration, real usage or latency. Every script prints the backend it really used.

Sampling: some current models (for example claude-sonnet-5-5) reject temperature, top_p
and top_k with an HTTP 400 error. So the helpers send a temperature only when you pass one
AND the backend accepts it. Check the model's docs page on release day.
"""
from __future__ import annotations
import json, os, re
from dataclasses import dataclass, field

# Tests set COMPANION_TEST_MODE=1 before import: no .env is read and only mock mode is allowed.
TEST_MODE = os.getenv("COMPANION_TEST_MODE") == "1"
if not TEST_MODE:
    from dotenv import load_dotenv
    load_dotenv()

ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")   # check docs.claude.com for current model names
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LOCAL_MODEL = os.getenv("LOCAL_MODEL", "llama3.2")
LOCAL_BASE_URL = os.getenv("LOCAL_BASE_URL", "http://localhost:11434/v1")
# Anthropic models that accept sampling controls: opt in with ANTHROPIC_SAMPLING=1 after checking the docs.
ANTHROPIC_SAMPLING = os.getenv("ANTHROPIC_SAMPLING") == "1"
MODES = ("anthropic", "openai", "local", "mock")


def mode() -> str:
    """The backend that will actually be used."""
    if TEST_MODE:
        return "mock"
    chosen = os.getenv("LLM_MODE", "").strip().lower()
    if chosen:
        if chosen not in MODES:
            raise ValueError(f"LLM_MODE must be one of {MODES}, got {chosen!r}")
        return chosen
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("LOCAL_BASE_URL"):
        return "local"
    return "mock"


def model_name() -> str:
    return {"anthropic": ANTHROPIC_MODEL, "openai": OPENAI_MODEL, "local": LOCAL_MODEL}.get(mode(), "mock")


def sampling(temperature: float | None) -> dict:
    """Return {'temperature': t} only when the caller asked for it and the backend accepts it."""
    if temperature is None:
        return {}
    if mode() == "anthropic" and not ANTHROPIC_SAMPLING:
        return {}                      # current Claude models may reject it with HTTP 400
    return {"temperature": temperature}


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



# ---------------------------------------------------------------- OpenAI-compatible adapter
# Gives OpenAI and local servers the same client.messages.create(...) shape as the Anthropic SDK,
# including simple tool use, so every example runs unchanged on any backend.
class OpenAIMessages:
    def __init__(self, local: bool):
        from openai import OpenAI
        if local:
            # a local server: dummy key, so a real key is never sent to an arbitrary URL
            self.client = OpenAI(base_url=LOCAL_BASE_URL, api_key=os.getenv("LOCAL_API_KEY", "local-dummy-key"))
            self.model = LOCAL_MODEL
        else:
            self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.getenv("OPENAI_BASE_URL") or None)
            self.model = OPENAI_MODEL

    @staticmethod
    def _convert(messages, system):
        out = [{"role": "system", "content": system}] if system else []
        for m in messages:
            c = m["content"]
            if isinstance(c, str):
                out.append({"role": m["role"], "content": c}); continue
            texts, calls = [], []
            for b in c:
                t = b.get("type") if isinstance(b, dict) else getattr(b, "type", "")
                if t == "tool_result":
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": str(b.get("content", ""))})
                elif t == "tool_use":
                    calls.append({"id": b.id, "type": "function",
                                  "function": {"name": b.name, "arguments": json.dumps(b.input)}})
                elif t == "text":
                    texts.append(b["text"] if isinstance(b, dict) else b.text)
            if texts or calls:
                msg = {"role": m["role"], "content": "".join(texts) or None}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
        return out

    def create(self, model=None, max_tokens=512, messages=None, system=None, tools=None, temperature=None, **kw):
        args = dict(model=self.model, max_tokens=max_tokens, messages=self._convert(messages or [], system))
        if temperature is not None:
            args["temperature"] = temperature
        if tools:
            args["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                              "parameters": t.get("input_schema", {"type": "object"})}} for t in tools]
        r = self.client.chat.completions.create(**args)
        ch = r.choices[0]
        blocks = [Block(type="text", text=ch.message.content)] if ch.message.content else []
        for tc in ch.message.tool_calls or []:
            blocks.append(Block(type="tool_use", id=tc.id, name=tc.function.name,
                                input=json.loads(tc.function.arguments or "{}")))
        stop = {"tool_calls": "tool_use", "length": "max_tokens"}.get(ch.finish_reason, "end_turn")
        u = r.usage
        return Response(blocks, stop, Usage(getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0)))

    def stream(self, **kw):
        return _MockStream(text_of(self.create(**kw)))      # simple: one request, then yield words


class OpenAIClient:
    def __init__(self, local: bool):
        self.messages = OpenAIMessages(local)


# ---------------------------------------------------------------- public helpers
def text_of(resp) -> str:
    """Join every text block in a reply (a reply can also hold thinking or tool_use blocks)."""
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


def get_client():
    """Returns a client with the Anthropic SDK's messages.create shape, for the backend mode() picked."""
    m = mode()
    if m == "anthropic":
        import anthropic
        return anthropic.Anthropic()
    if m in ("openai", "local"):
        return OpenAIClient(local=(m == "local"))
    return MockClient()


def chat(prompt: str, system: str | None = None, max_tokens: int = 600, temperature: float | None = None) -> str:
    """One simple call that works on every backend. Pass temperature only if your model supports it."""
    r = get_client().messages.create(model=model_name(), max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}],
                                     **({"system": system} if system else {}), **sampling(temperature))
    if getattr(r, "stop_reason", "") == "max_tokens":
        raise RuntimeError("Reply was cut off at max_tokens: raise the limit or shorten the task.")
    return text_of(r)


def chat_json(prompt: str, **kw):
    """Ask for JSON and parse it, tolerating ```json fences. Validate the result with Pydantic after this."""
    text = chat(prompt, **kw).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    return json.loads(text)

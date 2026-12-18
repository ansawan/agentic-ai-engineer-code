"""Chapter 42: tracing every step. This tiny tracer shows the idea with no setup.
Child spans appear only for functions you instrument (here all three are decorated).
For real projects use Langfuse or LangSmith, which add the same parent/child links.
Run: python ch42_tracing/tracing.py"""
import contextvars, functools, json, re, time, uuid

TRACE: list[dict] = []
_current = contextvars.ContextVar("current_span", default=None)   # safe with threads and async tasks
SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|\b\d{13,19}\b|[\w.+-]+@[\w-]+\.[\w.]+)")


def redact(text: str) -> str:
    """Remove keys, card-like numbers and emails BEFORE anything is stored."""
    return SECRET.sub("[REDACTED]", text)


def observe(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        span = {"id": uuid.uuid4().hex[:8], "parent": _current.get(), "name": fn.__name__,
                "input": redact(repr(args))[:80]}
        token = _current.set(span["id"]); start = time.perf_counter()
        try:
            out = fn(*args, **kwargs); span["output"] = redact(repr(out))[:80]; return out
        except Exception as e:
            span["error"] = redact(str(e)); raise
        finally:
            span["ms"] = round((time.perf_counter() - start) * 1000, 1); _current.reset(token); TRACE.append(span)
    return wrapper


@observe
def retrieve(q): time.sleep(0.05); return ["doc about refunds"]


@observe
def generate(q, docs): time.sleep(0.1); return "Refunds take 7 days [policy.pdf]"


@observe
def answer_question(q):
    return generate(q, retrieve(q))


if __name__ == "__main__":
    answer_question("How long do refunds take? My email is ana@example.com")
    print(json.dumps(TRACE, indent=1))

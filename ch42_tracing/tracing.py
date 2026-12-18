"""Chapter 42: tracing every step. This tiny tracer shows the idea with no setup;
for real projects use Langfuse (pip install langfuse, then @observe()) or LangSmith.
Run: python ch42_tracing/tracing.py"""
import functools, json, time, uuid

TRACE: list[dict] = []
_stack: list[str] = []


def observe(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        span = {"id": uuid.uuid4().hex[:8], "parent": _stack[-1] if _stack else None, "name": fn.__name__,
                "input": repr(args)[:80]}
        _stack.append(span["id"]); start = time.perf_counter()
        try:
            out = fn(*args, **kwargs); span["output"] = repr(out)[:80]; return out
        except Exception as e:
            span["error"] = str(e); raise
        finally:
            span["ms"] = round((time.perf_counter() - start) * 1000, 1); _stack.pop(); TRACE.append(span)
    return wrapper


@observe
def retrieve(q): time.sleep(0.05); return ["doc about refunds"]


@observe
def generate(q, docs): time.sleep(0.1); return "Refunds take 7 days [policy.pdf]"


@observe
def answer_question(q):
    return generate(q, retrieve(q))


if __name__ == "__main__":
    answer_question("How long do refunds take?")
    print(json.dumps(TRACE, indent=1))

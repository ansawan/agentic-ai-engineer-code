"""Capstone 4 starter: plan -> parallel workers -> verify -> write, with hard limits.
search() is a stub: replace it with a real web search API (and keep web text as untrusted data).

Promise an AUDITABLE replay: save the plan, the exact source excerpts and every model output,
so a reviewer can see why each line was written. Re-running live will not give identical text."""
import asyncio, hashlib, json, sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
from common.llm import chat

MAX_WORKERS = 4            # how many sub-questions at most
MAX_CONCURRENT = 2         # how many run at the same time
MAX_SECONDS = 60           # hard time limit for the whole run
MAX_MODEL_CALLS = 10       # hard cost limit


def plan(question: str) -> list[str]:
    return [f"{question}: market size", f"{question}: main competitors", f"{question}: pricing"][:MAX_WORKERS]


async def search(query: str) -> list[dict]:
    await asyncio.sleep(0.1)                         # stub: pretend to call a search API
    stable = int(hashlib.sha256(query.encode()).hexdigest(), 16) % 1000   # same query, same URL, every run
    return [{"url": f"https://example.com/{stable}", "text": f"Example finding about {query}."}]


class Budget:
    def __init__(self): self.calls = 0
    def spend(self):
        self.calls += 1
        if self.calls > MAX_MODEL_CALLS:
            raise RuntimeError("model-call budget used up")


async def worker(sub_question: str, sem: asyncio.Semaphore, budget: Budget) -> dict:
    async with sem:
        hits = await search(sub_question)
        budget.spend()
        # the LLM call blocks, so run it in a thread instead of freezing the event loop
        summary = await asyncio.to_thread(chat, f"Summarise these findings in one sentence, citing the URL:\n{json.dumps(hits)}")
        return {"sub_question": sub_question, "claim": summary, "sources": hits}


def supported(claim: str, source: dict) -> bool:
    """Starter check: the claim must cite the source URL and share real words with its text.
    Replace with a per-claim judge in the full version, and test it with a contradicting source."""
    words = {w for w in source["text"].lower().split() if len(w) > 4}
    return source["url"] in claim and len(words & set(claim.lower().split())) >= 2


def verify(findings: list[dict]) -> list[dict]:
    for f in findings:
        f["has_source"] = bool(f["sources"])
        f["verified"] = any(supported(f["claim"], s) for s in f["sources"])
    return findings


async def run(question: str) -> str:
    sub_qs = plan(question)                          # in the full version a human approves this plan
    sem, budget = asyncio.Semaphore(MAX_CONCURRENT), Budget()
    findings = await asyncio.wait_for(asyncio.gather(*[worker(q, sem, budget) for q in sub_qs]), MAX_SECONDS)
    findings = verify(findings)
    lines = [f"- {f['claim']}" + ("" if f["verified"] else " [UNVERIFIED]") for f in findings]
    return f"# Report: {question}\n" + "\n".join(lines)


if __name__ == "__main__":
    print(asyncio.run(run("European e-bike market")))

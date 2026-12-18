"""Capstone 4 starter: plan -> parallel workers -> verify -> write, with a budget.
search() is a stub: replace it with a real web search API (and keep web text as untrusted data)."""
import asyncio, json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
from common.llm import chat

MAX_WORKERS = 4


def plan(question: str) -> list[str]:
    return [f"{question}: market size", f"{question}: main competitors", f"{question}: pricing"][:MAX_WORKERS]


async def search(query: str) -> list[dict]:
    await asyncio.sleep(0.1)                         # stub: pretend to call a search API
    return [{"url": f"https://example.com/{abs(hash(query)) % 1000}", "text": f"Example finding about {query}."}]


async def worker(sub_question: str) -> dict:
    hits = await search(sub_question)
    summary = chat(f"Summarise these findings in one sentence, citing the URL:\n{json.dumps(hits)}")
    return {"sub_question": sub_question, "claim": summary, "sources": [h["url"] for h in hits]}


def verify(findings: list[dict]) -> list[dict]:
    for f in findings:     # starter rule: a claim with no source is flagged, never silently kept
        f["verified"] = bool(f["sources"])
    return findings


async def run(question: str) -> str:
    sub_qs = plan(question)                          # in the full version a human approves this plan
    findings = verify(await asyncio.gather(*[worker(q) for q in sub_qs]))
    lines = [f"- {f['claim']} ({', '.join(f['sources'])})" + ("" if f["verified"] else " [UNVERIFIED]") for f in findings]
    return f"# Report: {question}\n" + "\n".join(lines)


if __name__ == "__main__":
    print(asyncio.run(run("European e-bike market")))

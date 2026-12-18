"""Chapter 28: evaluate retrieval (hit@3, recall@3, MRR@3) and answers. Run: python ch28_rag_eval/eval_rag.py

Definitions used here:
  hit@k     1 if ANY relevant source is in the top k, else 0
  recall@k  relevant sources found in the top k / all relevant sources for that question
  MRR@k     1 / rank of the first relevant source, 0 if none is in the top k
Questions with no relevant source (the answer should be "I don't know") are left out of the
retrieval scores and measured separately as refusal accuracy."""
import json, re, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "ch25_rag"))
from rag import Index, load_chunks, build_prompt
from common.llm import chat

K = 3
TEST_SET = [
    {"q": "How many paid leave days do I get?", "relevant": ["handbook.pdf p4"], "expected": "20 days"},
    {"q": "Deadline for expense claims?", "relevant": ["handbook.pdf p9"], "expected": "30 days"},
    {"q": "How many remote days per week?", "relevant": ["handbook.pdf p12"], "expected": "3 days"},
    {"q": "What is the company's stock price?", "relevant": [], "expected": None},     # should refuse
]


def retrieval_scores(sources: list[str], relevant: list[str], k: int = K) -> dict:
    top = sources[:k]
    found = [s for s in relevant if s in top]
    first = next((i for i, s in enumerate(top) if s in relevant), None)
    return {"hit": int(bool(found)), "recall": len(found) / len(relevant), "rr": 0 if first is None else 1 / (first + 1)}


def quantities(text: str) -> set[tuple[str, str]]:
    """Number + unit pairs, so '120 days' never matches '20 days'."""
    return {(n, u.rstrip("s")) for n, u in re.findall(r"\b(\d+(?:\.\d+)?)\s*(day|days|week|weeks|%)\b", text.lower())}


def answer_score(answer: str, expected: str | None) -> int:
    """Code check: exact quantity match. An LLM judge with a rubric can replace this for fuzzy qualities."""
    if expected is None:
        return 5 if "don't know" in answer.lower() else 1
    return 5 if quantities(expected) <= quantities(answer) else 1


def run():
    index, rows = Index(load_chunks()), []
    for case in TEST_SET:
        chunks = index.search(case["q"], K)
        answer = chat(build_prompt(case["q"], chunks))
        row = {"q": case["q"], "answer_score": answer_score(answer, case["expected"])}
        if case["relevant"]:
            row.update(retrieval_scores([c["source"] for c in chunks], case["relevant"]))
        rows.append(row)
    ret = [r for r in rows if "hit" in r]
    refusals = [r for r, c in zip(rows, TEST_SET) if not c["relevant"]]
    report = {"hit@3": sum(r["hit"] for r in ret) / len(ret), "recall@3": sum(r["recall"] for r in ret) / len(ret),
              "MRR@3": sum(r["rr"] for r in ret) / len(ret),
              "refusal_accuracy": sum(r["answer_score"] == 5 for r in refusals) / max(1, len(refusals)),
              "avg_answer_score": sum(r["answer_score"] for r in rows) / len(rows)}
    print(json.dumps(rows, indent=1)); print(report)
    return report


if __name__ == "__main__":
    run()

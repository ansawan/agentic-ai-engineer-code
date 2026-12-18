"""Chapter 28: evaluate retrieval (hit@k, MRR) and answers (LLM judge). Run: python ch28_rag_eval/eval_rag.py"""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "ch25_rag"))
from rag import Index, load_chunks, build_prompt
from common.llm import chat

TEST_SET = [
    {"q": "How many paid leave days do I get?", "expected_source": "handbook.pdf p4", "expected": "20 days"},
    {"q": "Deadline for expense claims?", "expected_source": "handbook.pdf p9", "expected": "30 days"},
    {"q": "How many remote days per week?", "expected_source": "handbook.pdf p12", "expected": "3 days"},
    {"q": "What is the company's stock price?", "expected_source": None, "expected": "I don't know"},
]


def retrieve(index, q, k=3):
    return index.search(q, k)


def generate(q, chunks):
    return chat(build_prompt(q, chunks), temperature=0)


def judge(q, answer, expected, chunks) -> int:
    """Code check first (exact and cheap); an LLM judge with a rubric can replace this for fuzzy qualities."""
    return 5 if expected.lower() in answer.lower() else 1


def run():
    index, results = Index(load_chunks()), []
    for case in TEST_SET:
        chunks = retrieve(index, case["q"])
        sources = [c["source"] for c in chunks]
        hit = case["expected_source"] is None or case["expected_source"] in sources
        rr = 1 / (sources.index(case["expected_source"]) + 1) if case["expected_source"] in sources else 0
        answer = generate(case["q"], chunks)
        results.append({"q": case["q"], "hit": hit, "rr": rr, "score": judge(case["q"], answer, case["expected"], chunks)})
    with_src = [r for r, c in zip(results, TEST_SET) if c["expected_source"]]
    report = {"hit@3": sum(r["hit"] for r in results) / len(results),
              "MRR": sum(r["rr"] for r in with_src) / len(with_src),
              "avg_answer_score": sum(r["score"] for r in results) / len(results)}
    print(json.dumps(results, indent=1)); print(report)
    return report


if __name__ == "__main__":
    run()

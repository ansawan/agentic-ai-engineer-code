"""Chapter 41: an eval set with code checks and an LLM judge. Run: python ch41_evals/run_evals.py"""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from common.llm import chat, chat_json

CASES = [
    {"input": "My card was charged twice for order 5512, please refund", "must_contain": ["5512"], "max_words": 120},
    {"input": "The app crashes when I upload a photo", "must_contain": [], "max_words": 120},
]

JUDGE = """You are grading a customer-support answer.
<question>{q}</question>
<answer>{a}</answer>
Score each criterion 1 to 5: correctness, completeness, tone.
Return JSON: {{"correctness": n, "completeness": n, "tone": n, "reason": "..."}}"""


def code_checks(case, answer):
    return {"mentions_required": all(x in answer for x in case["must_contain"]),
            "short_enough": len(answer.split()) <= case["max_words"]}


def run():
    rows = []
    for case in CASES:
        answer = chat(f"Reply to this customer message, mention any order number they gave:\n{case['input']}")
        checks = code_checks(case, answer)
        scores = chat_json(JUDGE.format(q=case["input"], a=answer), temperature=0)
        rows.append({"input": case["input"], **checks, **{k: scores[k] for k in ("correctness", "completeness", "tone")}})
    print(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    run()

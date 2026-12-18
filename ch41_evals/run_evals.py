"""Chapter 41: an eval set with code checks and an LLM judge. Run: python ch41_evals/run_evals.py

The judge sees a REFERENCE answer, and its scores are validated (integers 1 to 5).
In mock mode the judge returns fixed scores: that only tests the plumbing, not judge quality.
To trust a real judge, include a deliberately wrong answer and check that it fails."""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from common.llm import chat, chat_json, mode

CASES = [
    {"input": "My card was charged twice for order 5512, please refund", "must_contain": ["5512"], "max_words": 120,
     "reference": "Apologise, confirm order 5512, say the duplicate charge will be refunded and give the timeline."},
    {"input": "The app crashes when I upload a photo", "must_contain": [], "max_words": 120,
     "reference": "Apologise, ask for device and app version, suggest updating the app, offer to escalate."},
]

JUDGE = """You are grading a customer-support answer against a reference.
<question>{q}</question>
<reference>{ref}</reference>
<answer>{a}</answer>
Score each criterion 1 to 5: correctness, completeness, tone.
Return JSON: {{"correctness": n, "completeness": n, "tone": n, "reason": "..."}}"""
CRITERIA = ("correctness", "completeness", "tone")


def code_checks(case, answer):
    return {"mentions_required": all(x in answer for x in case["must_contain"]),
            "short_enough": len(answer.split()) <= case["max_words"]}


def valid_scores(scores) -> dict:
    out = {}
    for k in CRITERIA:
        v = scores.get(k) if isinstance(scores, dict) else None
        if not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= 5:
            raise ValueError(f"judge gave an invalid {k} score: {v!r}")
        out[k] = v
    return out


def judge(case, answer) -> dict:
    return valid_scores(chat_json(JUDGE.format(q=case["input"], ref=case["reference"], a=answer)))


def run():
    rows = []
    for case in CASES:
        answer = chat(f"Reply to this customer message, mention any order number they gave:\n{case['input']}")
        rows.append({"input": case["input"], **code_checks(case, answer), **judge(case, answer)})
    print(json.dumps(rows, indent=1))
    if mode() == "mock":
        print("Note: mock judge scores are fixed; they test the plumbing only.")
    return rows


if __name__ == "__main__":
    run()

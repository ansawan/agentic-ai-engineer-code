"""Capstone 1 starter: permission-aware retrieval. The filter happens BEFORE ranking, in code/SQL, never in the prompt."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
import numpy as np
from common.embed import embed

CHUNKS = [
    {"tenant": "acme", "groups": ["all"], "text": "Acme staff get 25 days of leave.", "source": "acme-hr.pdf p2"},
    {"tenant": "acme", "groups": ["finance"], "text": "Acme Q3 budget is 2.1 million.", "source": "acme-fin.xlsx"},
    {"tenant": "globex", "groups": ["all"], "text": "Globex staff get 18 days of leave.", "source": "globex-hr.pdf p1"},
]


def search(query: str, tenant: str, user_groups: list[str], k: int = 5):
    allowed = [c for c in CHUNKS if c["tenant"] == tenant and set(c["groups"]) & set(user_groups + ["all"])]
    if not allowed:
        return []
    scores = embed([c["text"] for c in allowed]) @ embed([query])[0]
    return [allowed[i] for i in np.argsort(-scores)[:k]]


if __name__ == "__main__":
    print(search("how many leave days", "acme", ["staff"]))
    print(search("budget", "acme", ["staff"]))       # finance chunk is invisible to non-finance users

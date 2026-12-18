"""Chapter 37: a support agent in LangGraph with a human approval pause.
Run: python ch37_langgraph_agent/support_graph.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from typing import NotRequired, TypedDict
from langgraph.checkpoint.memory import InMemorySaver      # use a Postgres checkpointer in production
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from common.llm import chat

OUTBOX, TICKETS = [], []      # stand-ins for an email service and a ticket system


# ---------- helpers the book refers to ----------
def llm_classify(email: str) -> str:
    out = chat(f"Classify this customer email as 'simple' or 'complex'. Reply with one word.\n<email>{email}</email>")
    word = out.strip().strip(".").lower()
    return word if word in ("simple", "complex") else "complex"     # exact match; anything unexpected escalates


def llm_draft_reply(email: str) -> str:
    return chat(f"Draft a short, friendly reply to this customer email.\n<email>{email}</email>")


def send_email(text: str) -> None:
    OUTBOX.append(text)


def create_ticket(email: str) -> None:
    TICKETS.append(email)


# ---------- graph ----------
class State(TypedDict):
    email: str                       # the only field you pass in
    category: NotRequired[str]
    draft: NotRequired[str]
    approved: NotRequired[bool]


def classify(s: State): return {"category": llm_classify(s["email"])}
def draft(s: State): return {"draft": llm_draft_reply(s["email"])}
def approval(s: State):
    decision = interrupt({"draft": s["draft"]})      # pauses here; state is saved by the checkpointer
    return {"approved": decision == "approve"}
def send(s: State): send_email(s["draft"]); return {}
def escalate(s: State): create_ticket(s["email"]); return {}


def build():
    g = StateGraph(State)
    for name, fn in [("classify", classify), ("draft", draft), ("approval", approval), ("send", send), ("escalate", escalate)]:
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", lambda s: "draft" if s["category"] == "simple" else "escalate")
    g.add_edge("draft", "approval")
    g.add_conditional_edges("approval", lambda s: "send" if s["approved"] else "escalate")
    g.add_edge("send", END); g.add_edge("escalate", END)
    return g.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    app = build()
    cfg = {"configurable": {"thread_id": "ticket-881"}}
    first = app.invoke({"email": "Hi, where can I download my receipt?"}, cfg)
    pending = first.get("__interrupt__")
    if pending:                                              # only simple emails reach the approval pause
        print("Paused for approval, draft:", pending[0].value["draft"])
        app.invoke(Command(resume="approve"), cfg)           # a human approves later, in the same thread
    else:
        print("No approval needed: the email was escalated.")
    # InMemorySaver forgets everything when the process stops. To survive a restart, use a
    # persistent checkpointer (SQLite or Postgres) and resume with the same thread_id.
    print("Sent:", OUTBOX, "Tickets:", TICKETS)

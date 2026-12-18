"""Capstone 5 starter: a gateway that keeps requests on the local model unless they are positively cleared.
Run: GATEWAY_KEYS="your-key:engineering" uvicorn capstones.c5_private_ai_platform.gateway:app
     (GATEWAY_DEMO=1 adds a demo key for your own machine only)

Rules: the DEFAULT is local. A request may go to the cloud only if the caller labels it public,
the team is allowed, and no sensitive pattern matches. Pattern checks miss things, so the network
must also block cloud egress for everything else: the code check is one layer, not the only one."""
import os, re
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel


def load_keys() -> dict:
    keys = dict(pair.split(":", 1) for pair in os.getenv("GATEWAY_KEYS", "").split(",") if ":" in pair)
    if os.getenv("GATEWAY_DEMO") == "1":
        keys["team-dev-key"] = "engineering"
    return keys


API_KEYS = load_keys()
SENSITIVE = [r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b", r"\bcontract\b", r"\bpatient\b", r"\bsalary\b",
             r"\bclient\b", r"\b(asthma|diabetes|diagnos\w*|medical|prescription|blood)\b", r"[\w.+-]+@[\w-]+\.[\w.]+"]
CLOUD_ALLOWED_TEAMS = {"engineering"}
SENT: list[tuple[str, str]] = []           # what the transport sent where (tests check this)
app = FastAPI()


class Req(BaseModel):
    prompt: str
    hard_task: bool = False
    data_class: str = "unclassified"       # the caller must say "public" to allow the cloud


def is_sensitive(text: str) -> bool:
    return any(re.search(p, text, re.I) for p in SENSITIVE)


def route(prompt: str, team: str, hard_task: bool, data_class: str = "unclassified") -> str:
    if data_class != "public" or is_sensitive(prompt):
        return "local"                                 # unknown or sensitive: never leaves the private network
    if hard_task and team in CLOUD_ALLOWED_TEAMS:
        return "cloud"
    return "local"


def send(target: str, prompt: str) -> str:
    """Stand-in transport. Replace with calls to LOCAL_URL (vLLM/Ollama) or the cloud provider,
    and log only the decision and metadata, never the prompt text."""
    SENT.append((target, prompt))
    return f"answer from {target}"


@app.post("/v1/complete")
def complete(req: Req, x_api_key: str = Header(default="")):
    team = API_KEYS.get(x_api_key)
    if not team:
        raise HTTPException(401, "unknown key")
    target = route(req.prompt, team, req.hard_task, req.data_class)
    return {"route": target, "team": team, "answer": send(target, req.prompt)}

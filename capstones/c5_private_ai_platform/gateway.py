"""Capstone 5 starter: a gateway that keeps sensitive requests on the local model.
Run: uvicorn capstones.c5_private_ai_platform.gateway:app   (local model via Ollama/vLLM at LOCAL_URL)"""
import os, re
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

API_KEYS = {os.getenv("GATEWAY_KEY", "team-dev-key"): "engineering"}
SENSITIVE = [r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b", r"\bcontract\b", r"\bpatient\b", r"\bsalary\b", r"\bclient\b"]
CLOUD_ALLOWED_TEAMS = {"engineering"}
app = FastAPI()


class Req(BaseModel):
    prompt: str
    hard_task: bool = False


def is_sensitive(text: str) -> bool:
    return any(re.search(p, text, re.I) for p in SENSITIVE)


def route(prompt: str, team: str, hard_task: bool) -> str:
    if is_sensitive(prompt):
        return "local"                                 # sensitive data never leaves the private network
    if hard_task and team in CLOUD_ALLOWED_TEAMS:
        return "cloud"
    return "local"


@app.post("/v1/complete")
def complete(req: Req, x_api_key: str = Header(default="")):
    team = API_KEYS.get(x_api_key)
    if not team:
        raise HTTPException(401, "unknown key")
    target = route(req.prompt, team, req.hard_task)
    # forward to LOCAL_URL (vLLM/Ollama, OpenAI-compatible) or the cloud provider here, and log the decision
    return {"route": target, "team": team}

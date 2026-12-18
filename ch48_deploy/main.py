"""Chapter 48: a small AI API ready for Docker.
Run: uvicorn ch48_deploy.main:app --reload   then open http://127.0.0.1:8000/docs"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "ch25_rag"))
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag import ask as rag_ask

app = FastAPI(title="Handbook assistant")


class Ask(BaseModel):
    question: str


def rag_answer(question: str) -> dict:
    answer, hits = rag_ask(question)
    return {"answer": answer, "sources": [h["source"] for h in hits]}


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/ask")
def ask(body: Ask):
    if len(body.question) > 2000:
        raise HTTPException(400, "Question too long")
    return rag_answer(body.question)

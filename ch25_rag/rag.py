"""Chapter 25: minimal RAG with sources. Run: python ch25_rag/rag.py "How many days can I work from home?"

The vector store here is a small numpy index so it runs anywhere. The book shows Chroma;
swap in Chroma, pgvector or Qdrant later without changing the rest of the code."""
import re, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np
from common.embed import embed
from common.llm import chat

DATA = pathlib.Path(__file__).parent / "data" / "handbook.md"


def load_chunks(path=DATA):
    """Structure-aware chunking: one chunk per '## ' section, source kept as metadata."""
    chunks = []
    for sec in path.read_text().split("## ")[1:]:
        title, body = sec.split("\n", 1)
        src = re.search(r"\((.*?)\)", title)
        chunks.append({"text": body.strip(), "source": src.group(1) if src else title.strip()})
    return chunks


class Index:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vecs = embed([c["text"] for c in chunks])

    def search(self, query, k=3):
        scores = self.vecs @ embed([query])[0]
        return [self.chunks[i] | {"score": float(scores[i])} for i in np.argsort(-scores)[:k]]


def build_prompt(question, hits):
    context = "\n".join(f"<doc source='{h['source']}'>{h['text']}</doc>" for h in hits)
    return f"""Answer using ONLY the documents. Cite the source for each fact.
If the answer is not in the documents, say "I don't know based on the handbook."
<documents>{context}</documents>
<question>{question}</question>"""


def ask(question, index=None):
    index = index or Index(load_chunks())
    hits = index.search(question)
    return chat(build_prompt(question, hits), temperature=0), hits


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "How many days can I work from home?"
    answer, hits = ask(q)
    print(answer)
    print("sources:", [h["source"] for h in hits])

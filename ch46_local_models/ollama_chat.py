"""Chapter 46: use a local model through Ollama's OpenAI-compatible API.
1) install Ollama from ollama.com   2) ollama pull llama3.2   3) python ch46_local_models/ollama_chat.py
Settings (the same ones common/llm.py uses): LOCAL_BASE_URL and LOCAL_MODEL."""
import os
from openai import OpenAI, APIConnectionError, NotFoundError, APIStatusError

BASE_URL = os.getenv("LOCAL_BASE_URL", "http://localhost:11434/v1")
MODEL = os.getenv("LOCAL_MODEL", "llama3.2")
local = OpenAI(base_url=BASE_URL, api_key="local-dummy-key")   # a local server needs no real key

try:
    r = local.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "Explain RAG in two sentences."}])
    print(f"[local: {MODEL}]", r.choices[0].message.content)
except APIConnectionError:
    print(f"Cannot reach {BASE_URL}. Is Ollama running? Start it with `ollama serve`.")
except NotFoundError:
    print(f"The server is running but has no model {MODEL!r}. Run `ollama pull {MODEL}`.")
except APIStatusError as e:
    print("The local server returned an error:", e.status_code, e.message)

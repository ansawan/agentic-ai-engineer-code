"""Chapter 46: use a local model through Ollama's OpenAI-compatible API.
1) install Ollama from ollama.com   2) ollama pull llama3.2   3) python ch46_local_models/ollama_chat.py"""
import os
from openai import OpenAI

local = OpenAI(base_url=os.getenv("OLLAMA_URL", "http://localhost:11434/v1"), api_key="ollama")
try:
    r = local.chat.completions.create(model=os.getenv("OLLAMA_MODEL", "llama3.2"),
                                      messages=[{"role": "user", "content": "Explain RAG in two sentences."}])
    print(r.choices[0].message.content)
except Exception as e:
    print("Ollama is not running on this machine. Start it with `ollama serve`.", type(e).__name__)

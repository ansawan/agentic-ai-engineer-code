# The Agentic AI Engineer: companion code

Runnable code for the book **The Agentic AI Engineer: From Zero to Autonomous Agents (2027 Edition)** by Ans Awan · [ansawan.dev](https://ansawan.dev)

Every code sample in the book that says `# runnable version with all helpers: companion code /<folder>` has a complete version here, including the helper functions the book leaves out to keep pages short.

## Quick start

```bash
# needs Python 3.12+ (python3 --version) and Git; Windows users: run inside WSL (see the book's setup section)
git clone https://github.com/ansawan/agentic-ai-engineer-code.git
cd agentic-ai-engineer-code
uv venv -p 3.12 && source .venv/bin/activate   # or: python3 -m venv .venv
uv pip install -r requirements.txt             # core: small and quick
uv pip install -r requirements-ml.txt          # optional, Chapter 10 only (PyTorch, 1-2 GB)
cp .env.example .env                         # optional: add an API key
python -m pytest -q                          # 29 tests (the PyTorch test is skipped if you skip requirements-ml.txt)
python ch25_rag/rag.py "How many days can I work from home?"
```

Expected result: `29 passed` (or `28 passed, 1 skipped` without PyTorch).

## Optional extras used in the book
| Package | Used in | Install |
|---|---|---|
| sentence-transformers | real embeddings (Ch 16, 25) | `pip install sentence-transformers` |
| chromadb | the Chroma version of RAG shown in the book (Ch 25) | `pip install chromadb` |
| transformers | Hugging Face pipelines (Ch 11) | `pip install transformers` |
| playwright | browser automation (Ch 40) | `pip install playwright && playwright install` |
| langfuse | real tracing (Ch 42) | `pip install langfuse` |

## Three modes, chosen automatically

| You set in `.env` | What runs |
|---|---|
| nothing | **Mock mode**: deterministic fake model answers. Free, offline, perfect for learning the code paths. |
| `ANTHROPIC_API_KEY` | Real Claude models (set `ANTHROPIC_MODEL` to a current model name from docs.claude.com) |
| `OPENAI_API_KEY` or `LLM_BASE_URL` | Any OpenAI-compatible API, including local models through Ollama |

Mock answers are simple on purpose. Switch to a real key to see real model behaviour and quality.

Embeddings: with `pip install sentence-transformers` the examples use a real embedding model (downloaded once). Without it, a small hashing embedder keeps everything running offline; it matches shared words rather than meaning.

## Folder map

| Folder | Book chapter | What it shows |
|---|---|---|
| `ch04_python` | 4 | Functions, classes, async, project layout, pytest |
| `ch06_data_apis` | 6 | HTTP APIs with timeouts, pandas cleaning |
| `ch07_math` | 7 | Dot product and cosine similarity |
| `ch09_classic_ml` | 9 | TF-IDF + logistic regression spam filter |
| `ch10_pytorch` | 10 | A neural network learns y = 2x + 1 |
| `ch16_embeddings` | 16 | Semantic search |
| `ch24_llm_apis` | 24 | First call, chat loop, streaming, cost, Pydantic extraction |
| `ch25_rag` | 25 | RAG with chunking, sources and "I don't know" |
| `ch26_advanced_rag` | 26 | BM25 + vectors + reciprocal rank fusion + rerank step |
| `ch28_rag_eval` | 28 | hit@k, MRR and answer scoring |
| `ch29_tool_calling` | 29 | The tool-calling loop with a step limit |
| `ch30_mcp_server` | 30 | An MCP server (MCP Python SDK 2.x) |
| `ch31_skill` | 31 | A complete skill folder with SKILL.md, template and script |
| `ch33_reliable_automation` | 33 | Signed webhooks, idempotency, retries with backoff and jitter |
| `ch37_langgraph_agent` | 37 | LangGraph agent with interrupt-based human approval |
| `ch41_evals` | 41 | Code checks + rubric-based LLM judge |
| `ch42_tracing` | 42 | A tiny tracer that shows what Langfuse/LangSmith record |
| `ch46_local_models` | 46 | Local model through Ollama |
| `ch48_deploy` | 48 | FastAPI service, Dockerfile, docker-compose with pgvector |
| `capstones/c1` to `c5` | Capstones 1 to 5 | Starters for the five capstone projects |

## Connect the MCP server to Claude Code

```bash
claude mcp add notes -- python /full/path/to/ch30_mcp_server/server.py
mcp dev ch30_mcp_server/server.py        # open it in the MCP Inspector
```

## Troubleshooting

- **`ModuleNotFoundError`**: activate the virtual environment, then reinstall requirements.
- **`No module named 'mcp.server.fastmcp'`**: you have MCP SDK 2.x; use `from mcp.server import MCPServer` (this repo already does).
- **401 / authentication error**: the API key in `.env` is wrong or expired.
- **429 rate limit**: wait and retry; production code uses backoff (see `ch33_reliable_automation`).
- **Model not found**: set `ANTHROPIC_MODEL` or `OPENAI_MODEL` to a model name that exists today.
- **Ollama connection refused**: run `ollama serve` and `ollama pull llama3.2` first.
- **torch install is very large**: install the CPU build from pytorch.org if you have no GPU.

## Testing status

Tests run automatically on GitHub Actions on every push. All 29 tests and all example scripts pass in mock mode with the pinned versions in `requirements.txt` (Python 3.12, December 2026). Real-API runs depend on your key, your model choice and provider changes, so check the provider documentation if a call fails.

## Versions

`v1.0` matches the book's Version 1.0 (January 2027). Changes are listed in CHANGELOG.md.

## License and feedback

Code: MIT licence, use it in your own projects. Corrections and questions: info@ansawan.dev

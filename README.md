# The Agentic AI Engineer: companion code

Runnable code for the book **The Agentic AI Engineer: From Zero to Autonomous Agents (2027 Edition)** by Ans Awan · [ansawan.dev](https://ansawan.dev)

Every code sample in the book that starts with `# runnable version with all helpers: companion code /<folder>` has a complete, tested version here. Sometimes the repo version differs from the short printed one (for example it adds input checks); the file in the repo is the one to run. Short snippets without that comment illustrate one idea and are not in the repo.

## Quick start

```bash
# needs Python 3.12+ (python3 --version) and Git; Windows users: run inside WSL (see the book's setup section)
git clone https://github.com/ansawan/agentic-ai-engineer-code.git
cd agentic-ai-engineer-code
uv venv -p 3.12 && source .venv/bin/activate   # or: python3 -m venv .venv
uv pip install -r requirements.txt             # core: small and quick
uv pip install -r requirements-ml.txt          # optional, Chapter 10 only (PyTorch, 1-2 GB)
cp .env.example .env                         # optional: add an API key
python -m pytest -q                          # run from the repository root
python ch25_rag/rag.py "How many days can I work from home?"
```

Expected result with the core install: every test passes and 2 are skipped. The skipped ones need optional extras (PyTorch from `requirements-ml.txt`, and `chromadb`); install those and they run too.

No `uv`? Use plain Python instead: `python3.12 -m venv .venv`, `source .venv/bin/activate` (Windows PowerShell: `.venv\Scripts\Activate.ps1`), then `python -m pip install -r requirements.txt`.

## Optional extras used in the book
Install them inside the activated environment with `uv pip install ...` (or `python -m pip install ...`).

| Package | Used in | Install |
|---|---|---|
| sentence-transformers | real embeddings (Ch 16, 25) | `uv pip install sentence-transformers` |
| chromadb | the Chroma version of RAG shown in the book (Ch 25) | `uv pip install chromadb` |
| transformers | Hugging Face pipelines (Ch 11) | `uv pip install transformers` |
| playwright | browser automation (Ch 40) | `uv pip install playwright && playwright install` |
| langfuse | real tracing (Ch 42) | `uv pip install langfuse` |
| fastapi CLI | `fastapi dev` (Ch 48) | `uv pip install "fastapi[standard]"`, or just use `python -m uvicorn` |

## Backends

Set `LLM_MODE` in `.env` to choose, or leave it empty for automatic choice:

| You set in `.env` | What runs |
|---|---|
| nothing | **Mock mode**: fixed fake answers. Free and offline. |
| `ANTHROPIC_API_KEY` | Real Claude models (`ANTHROPIC_MODEL`, default `claude-sonnet-5-5`) |
| `OPENAI_API_KEY` | The official OpenAI API (`OPENAI_MODEL`) |
| `LOCAL_BASE_URL` | A local OpenAI-compatible server such as Ollama (`LOCAL_MODEL`); a dummy key is used, so your real keys are never sent to it |

Every script prints the backend and model it really used. Some current models, including `claude-sonnet-5-5`, reject `temperature`, `top_p` and `top_k` with an HTTP 400 error, so the helpers only send a temperature when the backend accepts it. If your model's docs say sampling is allowed, set `ANTHROPIC_SAMPLING=1`.

**What mock mode can and cannot show.** It tests that the code runs, parses replies and follows the right path. It cannot show retrieval quality, judge calibration, real token usage, cost or speed. Costs printed in mock mode are labelled simulated. Switch to a real key to see real behaviour, and check the model name and its limits again before you rely on it.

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
| `ch33_reliable_automation` | 33 | Signed webhooks, a durable inbox, idempotency, retries with backoff and jitter |
| `ch37_langgraph_agent` | 37 | LangGraph agent with interrupt-based human approval |
| `ch41_evals` | 41 | Code checks + rubric-based LLM judge |
| `ch42_tracing` | 42 | A tiny tracer that shows what Langfuse/LangSmith record |
| `ch46_local_models` | 46 | Local model through Ollama |
| `ch48_deploy` | 48 | FastAPI service, Dockerfile, docker-compose (pgvector optional, off by default) |
| `capstones/c1` to `c5` | Capstones 1 to 5 | Starters for the five capstone projects |

## Connect the MCP server to Claude Code

Use absolute paths, so it works from any folder:

```bash
claude mcp add notes -- /full/path/to/.venv/bin/python /full/path/to/ch30_mcp_server/server.py
mcp dev ch30_mcp_server/server.py        # MCP Inspector: needs Node.js 18+ (it runs through npx)
```

The notes live in memory, so they disappear when the server restarts. A stdio server runs as a local process with your user's permissions: only connect servers you trust.

## Run the Chapter 48 API

```bash
python -m uvicorn ch48_deploy.main:app --reload              # from the repository root
cp .env.example .env                                          # needed once for Docker Compose
docker compose -f ch48_deploy/docker-compose.yml up --build    # .env is never copied into the image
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

Tests run automatically on GitHub Actions on every push, in two jobs: core only, and core plus PyTorch. They run in a forced test mode that reads no `.env` file and can only use the mock backend, so they never call a paid API. Besides the examples, they check edge cases the book discusses: boundary values, duplicate webhook deliveries and crash recovery, refund limits with retries and concurrency, data leakage in the spam demo, metric definitions, and that no rejected sampling parameter is sent to Claude.

Not tested here: live paid APIs, Docker builds, and model quality. Run one real call yourself before relying on an example, and check the provider documentation if it fails.

## Versions

Use the latest release: `v1.1` is the code that matches the book's Version 1.0 (January 2027). Changes are listed in CHANGELOG.md.

## License and feedback

Code: MIT licence, use it in your own projects. Corrections and questions: info@ansawan.dev

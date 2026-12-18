# Changelog

## v1.1 (January 2027)
Fixes from a full technical review. Highlights:
- Backends: `LLM_MODE` (anthropic, openai, local, mock). OpenAI and local modes now really call the model (they used to fall back to mock answers). A real key is never sent to a local URL.
- Sampling: no `temperature` is sent to Claude by default, because current models such as claude-sonnet-5-5 reject it with HTTP 400. Opt in with `ANTHROPIC_SAMPLING=1`.
- Tests: a forced test mode ignores `.env`; new request-shape, boundary, crash-recovery, refund, leakage and metric tests (35 tests in all).
- Webhook: durable inbox; failed events are retried on redelivery; a real secret is required outside demo mode.
- Refunds: whole cents, remaining-balance and cumulative limits, server-issued operation ids, atomic checks.
- Spam demo: unique messages, no train/test overlap. RAG eval: hit, recall and MRR@3 defined separately; quantity-aware answer check; refusals scored apart.
- Invoice extraction: Pydantic `model_validate_json`, value checks, bounded retry; Capstone 2 keeps the model call outside the database transaction.
- LangGraph agent: exact classification, `NotRequired` state fields, rejection and escalation paths.
- Tracing: context-local spans and redaction. Research starter: stable URLs, concurrency, time and cost limits. Gateway: local by default, no built-in key.
- Ch 4 example no longer overwrites or deletes a real `config.json`. Ch 6 checks the response first, pages through results and labels offline sample data.
- Docker Compose: database optional; `.dockerignore` keeps `.env` out of the image.

## v1.0.1 (January 2027)
- New `text_of()` helper in common/llm.py joins every text block of a reply, so code no longer breaks when a reply also holds thinking or tool blocks. Used in Chapters 24 and 29.

## v1.0 (January 2027)
- First release, matching the book's Version 1.0.
- Core requirements split from the optional PyTorch install (requirements-ml.txt).
- MCP server uses MCP Python SDK 2.x (`from mcp.server import MCPServer`).

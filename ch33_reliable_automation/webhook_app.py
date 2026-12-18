"""Chapter 33: verified, idempotent webhook receiver with a durable inbox and retries.
Run:  WEBHOOK_SECRET=change-me uvicorn ch33_reliable_automation.webhook_app:app --reload
      (or WEBHOOK_DEMO=1 to use the demo secret on your own machine only)
Test: python -m pytest tests -k webhook

The pattern (an "inbox"):
  1. verify the signature, then validate the event
  2. store the event in the inbox in one committed write (status 'pending')
  3. process it; mark it 'done' only after the work succeeded
  4. if processing fails, mark it 'failed' and return 500, so the sender redelivers
  5. a redelivery of a 'done' event is skipped; a redelivery of a 'failed' or stale event is retried
External side effects use the event id as their idempotency key, so a retry never acts twice.
"""
import hashlib, hmac, json, os, sqlite3, time
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

DEMO_SECRET = "dev-secret"
LEASE_SECONDS = 60          # a 'processing' row older than this is treated as crashed and may be retried
app = FastAPI()
SIDE_EFFECTS: dict[str, dict] = {}       # stand-in for the external system, keyed by idempotency key


def secret() -> str:
    s = os.getenv("WEBHOOK_SECRET")
    if s:
        return s
    if os.getenv("WEBHOOK_DEMO") == "1":
        return DEMO_SECRET
    raise RuntimeError("Set WEBHOOK_SECRET (or WEBHOOK_DEMO=1 for a local demo only).")


def db():
    con = sqlite3.connect(os.getenv("WEBHOOK_DB", "events.db"))
    con.execute("""CREATE TABLE IF NOT EXISTS inbox (id TEXT PRIMARY KEY, body TEXT, status TEXT,
                   attempts INTEGER DEFAULT 0, updated REAL)""")
    return con


def verify(body: bytes, header_sig: str, key: str | None = None) -> bool:
    expected = hmac.new((key or secret()).encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header_sig or "")


class TemporaryError(Exception):
    pass


@retry(wait=wait_random_exponential(min=0.1, max=2), stop=stop_after_attempt(5), reraise=True,
       retry=retry_if_exception_type((TemporaryError, TimeoutError, ConnectionError)))
def call_api(payload: dict, idempotency_key: str) -> dict:
    """Stand-in for a flaky external API. Real clients: map their own transient errors and 429/5xx
    statuses to TemporaryError and honour Retry-After. The key makes a repeated call harmless."""
    if idempotency_key in SIDE_EFFECTS:
        return SIDE_EFFECTS[idempotency_key]
    result = {"ok": True, "echo": payload.get("type")}
    SIDE_EFFECTS[idempotency_key] = result
    return result


def claim(con, event_id: str, body: str) -> str:
    """Store the event and claim it for processing. Returns 'claimed', 'done' or 'busy'."""
    now = time.time()
    with con:                                   # one atomic transaction
        con.execute("INSERT OR IGNORE INTO inbox (id, body, status, updated) VALUES (?, ?, 'pending', ?)",
                    (event_id, body, now))
        status, updated = con.execute("SELECT status, updated FROM inbox WHERE id=?", (event_id,)).fetchone()
        if status == "done":
            return "done"
        if status == "processing" and now - updated < LEASE_SECONDS:
            return "busy"                       # another worker holds a fresh lease
        con.execute("UPDATE inbox SET status='processing', attempts=attempts+1, updated=? WHERE id=?", (now, event_id))
    return "claimed"


def process(event: dict) -> dict:
    return call_api(event, idempotency_key=event["id"])


def handle(raw: bytes, x_signature: str) -> dict:
    """All blocking work lives here (database, external API)."""
    if not verify(raw, x_signature):
        raise HTTPException(401, "bad signature")
    try:
        event = json.loads(raw)
        assert isinstance(event, dict) and isinstance(event.get("id"), str) and event["id"]
    except (ValueError, AssertionError):
        raise HTTPException(400, "event must be a JSON object with a string id")
    con = db()
    state = claim(con, event["id"], raw.decode())
    if state == "done":
        return {"status": "duplicate-skip"}
    if state == "busy":
        raise HTTPException(409, "already being processed")
    try:
        result = process(event)
    except Exception:
        with con:
            con.execute("UPDATE inbox SET status='failed', updated=? WHERE id=?", (time.time(), event["id"]))
        raise HTTPException(500, "processing failed; please redeliver")
    with con:
        con.execute("UPDATE inbox SET status='done', updated=? WHERE id=?", (time.time(), event["id"]))
    return {"status": "processed", "result": result}


@app.post("/webhook")
async def webhook(request: Request, x_signature: str = Header(default="")):
    raw = await request.body()
    # run the blocking part in a worker thread so the async server is not stalled
    return await run_in_threadpool(handle, raw, x_signature)

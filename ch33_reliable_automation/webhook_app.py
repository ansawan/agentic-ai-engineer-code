"""Chapter 33: verified, idempotent webhook receiver with retries.
Run:  uvicorn ch33_reliable_automation.webhook_app:app --reload
Test: python -m pytest tests -k webhook"""
import hashlib, hmac, json, os, sqlite3
from fastapi import FastAPI, Header, HTTPException, Request
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

SECRET = os.getenv("WEBHOOK_SECRET", "dev-secret")
DB = os.getenv("WEBHOOK_DB", "events.db")
app = FastAPI()


def db():
    con = sqlite3.connect(DB)
    con.execute("CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, body TEXT, status TEXT)")
    return con


def verify(body: bytes, header_sig: str, secret: str = SECRET) -> bool:
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header_sig or "")


class TemporaryError(Exception):
    pass


@retry(wait=wait_random_exponential(min=0.1, max=2), stop=stop_after_attempt(5),
       retry=retry_if_exception_type((TemporaryError, TimeoutError, ConnectionError)))
def call_api(payload: dict) -> dict:
    """Stand-in for a flaky external API. Retries temporary errors with backoff + jitter."""
    return {"ok": True, "echo": payload.get("type")}


@app.post("/webhook")
async def webhook(request: Request, x_signature: str = Header(default="")):
    body = await request.body()
    if not verify(body, x_signature):
        raise HTTPException(401, "bad signature")
    event = json.loads(body)
    con = db()
    try:   # idempotency: the event id is the primary key, so a repeat delivery is skipped
        con.execute("INSERT INTO events VALUES (?, ?, 'received')", (event["id"], body.decode()))
        con.commit()
    except sqlite3.IntegrityError:
        return {"status": "duplicate-skip"}
    result = call_api(event)
    con.execute("UPDATE events SET status='done' WHERE id=?", (event["id"],)); con.commit()
    return {"status": "processed", "result": result}

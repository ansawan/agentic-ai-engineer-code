"""Capstone 2 starter: idempotent invoice pipeline. The model extracts; rules in code decide.

Starter scope: no queue and no worker pool yet (add them in the capstone). It already shows the
three core rules: claim each event atomically, keep the model call OUTSIDE the database
transaction, and decide review flags from checks in code, not from the model's confidence."""
import sqlite3, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "ch24_llm_apis"))
from extract_invoice import extract, Invoice      # one shared schema for the whole pipeline

KNOWN_SUPPLIERS = {"Bright Office Supplies", "Northwind Traders"}
REVIEW_ABOVE = 5000.0          # large invoices always get a person, however clean the extraction


def db(path=":memory:"):
    con = sqlite3.connect(path)
    con.executescript("""CREATE TABLE IF NOT EXISTS processed_events (id TEXT PRIMARY KEY, status TEXT);
    CREATE TABLE IF NOT EXISTS invoices (supplier TEXT, invoice_no TEXT, total REAL, currency TEXT, status TEXT,
                                         PRIMARY KEY (supplier, invoice_no));""")
    return con


def review_flags(inv: Invoice | None) -> list[str]:
    if inv is None:
        return ["extraction failed"]
    flags = []
    if inv.vendor not in KNOWN_SUPPLIERS:
        flags.append("unknown supplier")
    if inv.total > REVIEW_ABOVE:
        flags.append("large amount")
    return flags


def handle_event(con, event_id: str, invoice_no: str, text: str) -> str:
    with con:                                         # claim atomically: only one delivery wins
        claimed = con.execute("INSERT OR IGNORE INTO processed_events VALUES (?, 'processing')", (event_id,)).rowcount
    if not claimed:
        return "duplicate-skip"                       # webhook delivered twice: do nothing
    inv = extract(text)                               # slow AI step, outside any transaction
    flags = review_flags(inv)
    status = "needs_review" if flags else "approved"
    with con:                                         # short transaction for the results
        if inv:
            con.execute("INSERT OR REPLACE INTO invoices VALUES (?,?,?,?,?)",
                        (inv.vendor, invoice_no, inv.total, inv.currency, status))
        con.execute("UPDATE processed_events SET status=? WHERE id=?", (status, event_id))
    return status


if __name__ == "__main__":
    con = db()
    text = "From: Bright Office Supplies,\nTotal: $1,240.50\nDue: 2027-02-15"
    print(handle_event(con, "evt_1", "4411", text))
    print(handle_event(con, "evt_1", "4411", text))   # duplicate delivery
    print([dict(zip(["supplier", "invoice_no", "total", "currency", "status"], r)) for r in con.execute("SELECT * FROM invoices")])

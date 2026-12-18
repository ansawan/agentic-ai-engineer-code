"""Capstone 2 starter: idempotent invoice pipeline. The model extracts; rules in code decide."""
import json, sqlite3, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "ch24_llm_apis"))
from extract_invoice import extract

KNOWN_SUPPLIERS = {"Bright Office Supplies", "Northwind Traders"}


def db(path=":memory:"):
    con = sqlite3.connect(path)
    con.executescript("""CREATE TABLE IF NOT EXISTS processed_events (id TEXT PRIMARY KEY, status TEXT);
    CREATE TABLE IF NOT EXISTS invoices (supplier TEXT, invoice_no TEXT, total REAL, status TEXT,
                                         PRIMARY KEY (supplier, invoice_no));""")
    return con


def validate(inv) -> list[str]:
    problems = []
    if inv is None:
        return ["extraction failed"]
    if inv.vendor not in KNOWN_SUPPLIERS:
        problems.append("unknown supplier")
    if inv.total <= 0:
        problems.append("total must be positive")
    return problems


def handle_event(con, event_id: str, invoice_no: str, text: str) -> str:
    if con.execute("SELECT 1 FROM processed_events WHERE id=?", (event_id,)).fetchone():
        return "duplicate-skip"                       # webhook delivered twice: do nothing
    with con:                                         # one transaction
        con.execute("INSERT INTO processed_events VALUES (?, 'processing')", (event_id,))
        inv = extract(text)                           # AI step (retry inside in production)
        problems = validate(inv)                      # code rules, not the model
        status = "needs_review" if problems else "approved"
        if inv:
            con.execute("INSERT OR REPLACE INTO invoices VALUES (?,?,?,?)", (inv.vendor, invoice_no, inv.total, status))
        con.execute("UPDATE processed_events SET status=? WHERE id=?", (status, event_id))
    return status


if __name__ == "__main__":
    con = db()
    text = "From: Bright Office Supplies,\nTotal: $1,240.50\nDue: 2027-02-15"
    print(handle_event(con, "evt_1", "4411", text))
    print(handle_event(con, "evt_1", "4411", text))   # duplicate delivery
    print(con.execute("SELECT * FROM invoices").fetchall())

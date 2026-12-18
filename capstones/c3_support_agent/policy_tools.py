"""Capstone 3 starter: policies live in code around each tool. Identity comes from the session, not the model.

Money rules: amounts are whole cents (integers), every refund is checked against what is still
refundable, and repeated retries of ONE request share a server-issued operation id, so they refund once.
Two separate requests for the same amount are two operations."""
import threading, uuid
from dataclasses import dataclass

AUTO_REFUND_LIMIT_CENTS = 50_00          # above this (per refund or in total per order) a staff member approves
ORDERS = {"A-1001": {"customer_id": "c1", "total_cents": 120_00, "currency": "USD"},
          "A-1002": {"customer_id": "c2", "total_cents": 30_00, "currency": "USD"}}
REFUNDS: list[dict] = []
_LOCK = threading.Lock()                 # in production: a database transaction with row locks


@dataclass
class Session:
    customer_id: str          # set by your login system, never by the model
    is_staff: bool = False


def new_operation_id() -> str:
    """Issued by the server when a refund request starts; the client reuses it on every retry."""
    return f"op_{uuid.uuid4().hex}"


def refunded_cents(order_id: str) -> int:
    return sum(r["amount_cents"] for r in REFUNDS if r["order"] == order_id)


def issue_refund(order_id: str, amount_cents: int, reason: str, *, session: Session, operation_id: str,
                 approve=None) -> dict:
    """`approve` asks a staff member (in LangGraph: interrupt()) and returns True or False."""
    if not isinstance(amount_cents, int) or isinstance(amount_cents, bool) or amount_cents <= 0:
        return {"error": "Amount must be a positive whole number of cents."}
    with _LOCK:                                                   # check and write as one atomic step
        done = next((r for r in REFUNDS if r["operation_id"] == operation_id), None)
        if done:
            return {"status": "refunded", "amount_cents": done["amount_cents"], "repeat": True}
        order = ORDERS.get(order_id)
        if not order:
            return {"error": "Order not found."}
        if order["customer_id"] != session.customer_id:
            return {"error": "This order does not belong to the signed-in customer."}
        remaining = order["total_cents"] - refunded_cents(order_id)
        if amount_cents > remaining:
            return {"error": f"Only {remaining} cents are still refundable on this order."}
        total_after = refunded_cents(order_id) + amount_cents
        if amount_cents > AUTO_REFUND_LIMIT_CENTS or total_after > AUTO_REFUND_LIMIT_CENTS:
            if not approve:
                return {"status": "needs_approval"}
            if not approve({"order": order_id, "amount_cents": amount_cents, "reason": reason}):
                return {"status": "declined_by_staff"}
        REFUNDS.append({"operation_id": operation_id, "order": order_id, "amount_cents": amount_cents,
                        "currency": order["currency"]})
    return {"status": "refunded", "amount_cents": amount_cents}


if __name__ == "__main__":
    s = Session("c1")
    print(issue_refund("A-1002", 10_00, "late", session=s, operation_id=new_operation_id()))   # someone else's order
    op = new_operation_id()
    print(issue_refund("A-1001", 80_00, "damaged", session=s, operation_id=op))                 # needs approval
    print(issue_refund("A-1001", 80_00, "damaged", session=s, operation_id=op, approve=lambda r: True))
    print(issue_refund("A-1001", 80_00, "damaged", session=s, operation_id=op, approve=lambda r: True))  # retry: no 2nd refund

"""Capstone 3 starter: policies live in code around each tool. Identity comes from the session, not the model."""
from dataclasses import dataclass

AUTO_REFUND_LIMIT = 50.0
ORDERS = {"A-1001": {"customer_id": "c1", "total": 120.0}, "A-1002": {"customer_id": "c2", "total": 30.0}}
REFUNDS: list[dict] = []


@dataclass
class Session:
    customer_id: str          # set by your login system, never by the model


def issue_refund(order_id: str, amount: float, reason: str, *, session: Session, approve=None) -> dict:
    """`approve` is a callable that asks a human (in LangGraph: interrupt()). It returns True or False."""
    order = ORDERS.get(order_id)
    if not order:
        return {"error": "Order not found."}
    if order["customer_id"] != session.customer_id:
        return {"error": "This order does not belong to the signed-in customer."}
    if amount > order["total"]:
        return {"error": f"Refund cannot exceed the order total of {order['total']}."}
    if amount > AUTO_REFUND_LIMIT and not (approve and approve({"order": order_id, "amount": amount, "reason": reason})):
        return {"status": "declined_by_staff" if approve else "needs_approval"}
    key = f"refund-{order_id}-{amount}"               # idempotency key
    if not any(r["key"] == key for r in REFUNDS):
        REFUNDS.append({"key": key, "order": order_id, "amount": amount})
    return {"status": "refunded", "amount": amount}


if __name__ == "__main__":
    s = Session("c1")
    print(issue_refund("A-1002", 10, "late", session=s))                       # someone else's order
    print(issue_refund("A-1001", 80, "damaged", session=s))                    # needs approval
    print(issue_refund("A-1001", 80, "damaged", session=s, approve=lambda req: True))

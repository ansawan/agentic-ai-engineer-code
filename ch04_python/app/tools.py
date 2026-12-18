"""Chapter 4: functions with type hints and docstrings."""


def shipping_cost(total: float, country: str = "PK") -> float:
    """Return the shipping cost for an order total and country. Orders of 50 or more ship free."""
    if total >= 50:
        return 0.0
    return 5.0 if country == "PK" else 12.0


def average(nums: list[float]) -> float:
    """Exercise 1: average of a list, 0.0 for an empty list."""
    return sum(nums) / len(nums) if nums else 0.0


def word_count(text: str) -> dict[str, int]:
    """How many times each word appears."""
    counts: dict[str, int] = {}
    for w in text.lower().split():
        counts[w] = counts.get(w, 0) + 1
    return counts


class ChatMemory:
    """Keeps only the last `limit` messages."""

    def __init__(self, limit: int = 10):
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive whole number")   # [-0:] would keep everything
        self.messages: list[dict] = []
        self.limit = limit

    def add(self, role: str, text: str) -> None:
        self.messages.append({"role": role, "content": text})
        self.messages = self.messages[-self.limit:]

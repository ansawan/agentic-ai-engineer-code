"""Chapter 24: structured output validated with Pydantic. Run: python ch24_llm_apis/extract_invoice.py

Even when a provider promises a JSON shape, a reply can be a refusal or be cut off at max_tokens,
so check those first, then validate the text with Pydantic, then apply business checks in code."""
import datetime as dt, math, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from pydantic import BaseModel, ValidationError, field_validator
from common.llm import chat

CURRENCIES = {"USD", "EUR", "GBP", "PKR", "CNY"}


class Invoice(BaseModel):
    vendor: str
    total: float
    currency: str
    due_date: dt.date | None = None

    @field_validator("total")
    @classmethod
    def positive_finite(cls, v):
        if not math.isfinite(v) or v <= 0:
            raise ValueError("total must be a positive, finite number")
        return v

    @field_validator("currency")
    @classmethod
    def known_currency(cls, v):
        if v.upper() not in CURRENCIES:
            raise ValueError(f"unsupported currency {v!r}")
        return v.upper()


def parse(raw: str) -> Invoice | None:
    """Valid JSON that is the wrong shape (a list, null, missing keys) is rejected, not crashed on."""
    try:
        return Invoice.model_validate_json(raw.strip().removeprefix("```json").removesuffix("```").strip())
    except ValidationError as e:
        print("Bad output, flag for review:", e.errors()[0]["msg"])
        return None


def extract(invoice_text: str, max_attempts: int = 2) -> Invoice | None:
    prompt = f"""Extract the invoice fields as JSON with keys vendor, total, currency, due_date (YYYY-MM-DD or null).
Return only JSON.
<invoice>{invoice_text}</invoice>"""
    for _ in range(max_attempts):            # a small, bounded retry; after that a person reviews it
        try:
            raw = chat(prompt)                   # raises if the reply was cut off at max_tokens
        except RuntimeError as e:
            print(e); continue
        inv = parse(raw)
        if inv:
            return inv
    return None


SAMPLE = """INVOICE #4411
From: Bright Office Supplies,
Total: $1,240.50
Due: 2027-02-15"""

if __name__ == "__main__":
    print(extract(SAMPLE))

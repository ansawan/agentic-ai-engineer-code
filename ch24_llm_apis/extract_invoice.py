"""Chapter 24: structured output validated with Pydantic. Run: python ch24_llm_apis/extract_invoice.py"""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from pydantic import BaseModel, ValidationError
from common.llm import chat


class Invoice(BaseModel):
    vendor: str
    total: float
    currency: str
    due_date: str | None


def extract(invoice_text: str) -> Invoice | None:
    prompt = f"""Extract the invoice fields as JSON with keys vendor, total, currency, due_date.
Return only JSON.
<invoice>{invoice_text}</invoice>"""
    raw = chat(prompt, temperature=0)
    try:
        return Invoice(**json.loads(raw))
    except (json.JSONDecodeError, ValidationError) as e:
        print("Bad output, retry or flag for review:", e)
        return None


SAMPLE = """INVOICE #4411
From: Bright Office Supplies,
Total: $1,240.50
Due: 2027-02-15"""

if __name__ == "__main__":
    print(extract(SAMPLE))

"""Chapter 24: first call, multi-turn chat, streaming and cost.
Run: python ch24_llm_apis/first_call.py          (mock mode without a key)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from common.llm import get_client, model_name, mode, text_of

PRICES = {"in": 3.00, "out": 15.00}    # example dollars per million tokens: check the real pricing page


def cost(usage) -> float:
    return usage.input_tokens / 1e6 * PRICES["in"] + usage.output_tokens / 1e6 * PRICES["out"]


client = get_client()
MODEL = model_name()
resp = client.messages.create(model=MODEL, max_tokens=300, system="You are a concise teacher for beginners.",
                              messages=[{"role": "user", "content": "Explain an API in two sentences."}])
print(f"[backend: {mode()} · model: {MODEL}]", text_of(resp))
label = "SIMULATED (mock tokens, no money spent)" if mode() == "mock" else "estimate at the example prices"
print("tokens:", resp.usage.input_tokens, resp.usage.output_tokens, f"cost ${cost(resp.usage):.6f} ({label})")

# streaming: text appears piece by piece
with client.messages.stream(model=MODEL, max_tokens=200,
                            messages=[{"role": "user", "content": "Write a haiku about servers."}]) as s:
    for text in s.text_stream:
        print(text, end="", flush=True)
print()

"""Run: python ch04_python/main.py"""
import asyncio, json, sys, pathlib, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from app.tools import shipping_cost, ChatMemory, word_count

orders = [{"id": 1, "item": "headphones", "total": 49}, {"id": 2, "item": "keyboard", "total": 89}]
for o in orders:
    print("Order", o["id"], "shipping:", shipping_cost(o["total"]))
print("Big items:", [o["item"] for o in orders if o["total"] > 50])     # exercise 2 (a filter, not the shipping rule) -> ['keyboard']

mem = ChatMemory(limit=2)
for t in ["hi", "how are you", "tell me about RAG"]:
    mem.add("user", t)
print("Memory keeps:", mem.messages)
print(word_count("the cat and the hat"))

# write and read a file inside a temporary folder, so no real config.json is ever overwritten or deleted
with tempfile.TemporaryDirectory() as tmp:
    cfg = pathlib.Path(tmp) / "config.json"
    cfg.write_text(json.dumps({"model": "claude", "max_tokens": 500}, indent=2))
    print("Loaded:", json.loads(cfg.read_text())["model"])


async def fake_llm_call(i):
    await asyncio.sleep(0.2)
    return f"answer {i}"


async def main():
    print(await asyncio.gather(*[fake_llm_call(i) for i in range(10)]))   # ~0.2 s, not 2 s

asyncio.run(main())

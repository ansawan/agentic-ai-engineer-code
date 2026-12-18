"""Chapter 24: a conversation is just a growing list. Run: python ch24_llm_apis/chat_loop.py  (type 'quit' to stop)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from common.llm import get_client, model_name, text_of
MODEL = model_name()

client, history = get_client(), []
while True:
    user = input("You: ")
    if user.strip().lower() in {"quit", "exit"}:
        break
    history.append({"role": "user", "content": user})
    resp = client.messages.create(model=MODEL, max_tokens=800, messages=history)
    answer = text_of(resp)
    history.append({"role": "assistant", "content": answer})
    print("AI:", answer)

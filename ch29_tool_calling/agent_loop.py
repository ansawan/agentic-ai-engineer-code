"""Chapter 29: the tool-calling loop. Run: python ch29_tool_calling/agent_loop.py "Where is my order A-10293?" """
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from common.llm import get_client, ANTHROPIC_MODEL as MODEL, text_of

ORDERS = {"A-10293": {"status": "shipped", "eta": "2 days"}}

tools = [{
    "name": "get_order_status",
    "description": "Look up the shipping status of a customer's order. Use when the customer asks where "
                   "their order is. Requires the order ID.",
    "input_schema": {"type": "object",
                     "properties": {"order_id": {"type": "string", "description": "Order ID, e.g. 'A-10293'"}},
                     "required": ["order_id"]},
}]


def get_order_status(order_id: str) -> dict:
    order = ORDERS.get(order_id)
    if not order:   # helpful error the model can act on
        return {"error": f"Order {order_id} not found. Ask the customer to check the ID format A-12345."}
    return {"order_id": order_id, **order}


TOOLS_IMPL = {"get_order_status": get_order_status}


def run(question: str, max_steps: int = 5) -> str:
    client, messages = get_client(), [{"role": "user", "content": question}]
    for _ in range(max_steps):                       # a stopping rule: never loop forever
        resp = client.messages.create(model=MODEL, max_tokens=800, tools=tools, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            return text_of(resp)
        results = []
        for block in resp.content:
            if block.type == "tool_use":
                out = TOOLS_IMPL[block.name](**block.input)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(out)})
        messages.append({"role": "user", "content": results})
    return "Stopped: step limit reached."


if __name__ == "__main__":
    print(run(" ".join(sys.argv[1:]) or "Where is my order A-10293?"))

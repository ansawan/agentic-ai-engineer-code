"""Chapter 29: the tool-calling loop. Run: python ch29_tool_calling/agent_loop.py "Where is my order A-10293?" """
import json, logging, re, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from common.llm import get_client, model_name, text_of

MODEL = model_name()
log = logging.getLogger("tools")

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
ORDER_ID = re.compile(r"^[A-Z]-\d{3,10}$")


def call_tool(name: str, args) -> dict:
    """Never trust a tool call: check the name and the arguments, and return safe errors."""
    if name not in TOOLS_IMPL:
        return {"error": f"Unknown tool {name!r}."}
    if not isinstance(args, dict) or set(args) != {"order_id"} or not isinstance(args["order_id"], str):
        return {"error": "get_order_status needs exactly one string argument: order_id."}
    if not ORDER_ID.match(args["order_id"].strip().upper()):
        return {"error": "Order IDs look like A-12345. Ask the customer to check it."}
    log.info("tool=%s ok", name)                 # log metadata only, not customer data
    return TOOLS_IMPL[name](args["order_id"].strip().upper())


def run(question: str, max_steps: int = 5) -> str:
    client, messages = get_client(), [{"role": "user", "content": question}]
    for _ in range(max_steps):                       # a stopping rule: never loop forever
        resp = client.messages.create(model=MODEL, max_tokens=800, tools=tools, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "max_tokens":
            return "Stopped: the reply was cut off. Raise max_tokens or simplify the task."
        if resp.stop_reason != "tool_use":
            return text_of(resp)
        results = []
        for block in resp.content:
            if block.type == "tool_use":
                out = call_tool(block.name, block.input)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(out)})
        messages.append({"role": "user", "content": results})
    return "Stopped: step limit reached."


if __name__ == "__main__":
    print(run(" ".join(sys.argv[1:]) or "Where is my order A-10293?"))

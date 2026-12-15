"""Example setting for the Send-into-ToolNode gap.

Run it with:   .venv\\Scripts\\python.exe example_send_gap.py

Story: a payments agent.  The rule says one batch of tool calls may move at
most $10,000.  The agent asks to check the balance and to make two transfers,
$6,000 and $5,000.  Each transfer is fine alone; together they break the rule.
"""
import logging
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolInvocationError
from langgraph.types import Send

from langgraph_shield import (
    G, Guardrail, LTLfViolation, Monitor, ToolCallRefused, atom,
    sum_tool_calls)

# LangChain logs every callback exception before re-raising it.  We print our
# own summary below, so hide that duplicate line.
logging.getLogger("langchain_core.callbacks.manager").setLevel(logging.ERROR)


# ---- 1. Mock tools: they only record that their body ran -----------------
ran = []  # (tool name, dollars moved) for every tool body that executed


@tool
def get_balance() -> str:
    """Look up the account balance."""
    ran.append(("get_balance", 0))
    return "balance: $50,000"


@tool
def transfer(amount: int) -> str:
    """Move money out of the account."""
    ran.append(("transfer", amount))
    return f"moved ${amount:,}"


# ---- 2. The agent: a stand-in for the LLM --------------------------------
class State(TypedDict):
    messages: Annotated[list, add_messages]


def agent(state):
    """Always asks for the same three tool calls.

    Nothing runs here.  These are only requests, written into the message.
    """
    return {"messages": [AIMessage(content="", tool_calls=[
        {"id": "c1", "name": "get_balance", "args": {}},
        {"id": "c2", "name": "transfer", "args": {"amount": 6000}},
        {"id": "c3", "name": "transfer", "args": {"amount": 5000}},
    ])]}


# ---- 3. The router: hands the agent's message to the ToolNode by Send ----
def route(state):
    return [Send("tools", {"messages": [state["messages"][-1]]})]


# ---- 4. The rule ---------------------------------------------------------
def make_rule():
    """G(within_budget): at every step, the transfers in the current batch of
    tool calls add up to at most $10,000."""
    within_budget = sum_tool_calls(
        lambda call: call["args"]["amount"],  # value of one transfer request
        tools={"transfer"},                   # only look at transfer requests
        at_most=10_000)
    return Monitor.from_formula(
        G(atom("within_budget")), {"within_budget": within_budget})


# ---- 5. One graph, three ways to get from the agent to the ToolNode ------
def build(route_kind, mode):
    guardrail = Guardrail([make_rule()], tool_enforcement=mode)
    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(
        [get_balance, transfer],
        # A refused call becomes an error message instead of crashing the run.
        handle_tool_errors=(ToolInvocationError, ToolCallRefused)))
    g.add_edge(START, "agent")
    if route_kind == "plain edge":
        g.add_edge("agent", "tools")
    elif route_kind == "Send, router not wrapped":
        g.add_conditional_edges("agent", route, ["tools"])
    else:  # "Send, router wrapped"
        g.add_conditional_edges(
            "agent", guardrail.send_router("agent", route), ["tools"])
    g.add_edge("tools", END)
    app = g.compile()
    guardrail.bind_graph(app)  # lets the guardrail find the ToolNode
    return app, guardrail


# ---- 6. Run every combination and print what happened --------------------
def run(route_kind, mode):
    ran.clear()
    app, guardrail = build(route_kind, mode)
    try:
        result = app.invoke(
            {"messages": []}, config={"callbacks": [guardrail]})
        refused = sum(1 for message in result["messages"]
                      if getattr(message, "status", None) == "error")
        reaction = f"refused {refused} call" if refused else "no reaction"
    except LTLfViolation:
        reaction = "HALTED the run"
    moved = sum(amount for _, amount in ran)
    money = f"${moved:,}"
    saw = ", ".join(guardrail.monitors[0].node_path())
    flag = "   <-- the gap" if moved > 10_000 else ""
    print(f"  {route_kind:25} {reaction:15} moved {money:>7}   "
          f"guardrail saw: {saw}{flag}")


if __name__ == "__main__":
    print("Rule:  one batch of tool calls may move at most $10,000.")
    print("Agent: asks for get_balance, transfer $6,000, transfer $5,000.")
    for mode, meaning in [
            ("halt", "an unsafe batch stops the whole run"),
            ("suppress", "keep the largest safe subset, refuse the rest")]:
        print(f"\nmode = {mode}  ({meaning})")
        for route_kind in ("plain edge", "Send, router not wrapped",
                           "Send, router wrapped"):
            run(route_kind, mode)

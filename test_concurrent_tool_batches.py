"""Regression tests: refusals from concurrent suppressed tool batches.

Two ToolNodes can run in the same LangGraph step.  Each batch is checked when
its node starts, and each tool call is checked again just before its body
runs.  A call refused in one batch must stay refused whatever another batch
decides in between.
"""
import threading
import unittest
from typing import Annotated, TypedDict
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolInvocationError
from langgraph.types import Send

from langgraph_shield import (
    G, Guardrail, Monitor, ToolCallRefused, any_tool_call, atom, neg)


def no_email_monitor():
    """G(!sends_email): no batch may contain a send_email call."""
    return Monitor.from_formula(
        G(neg(atom("sends_email"))),
        {"sends_email": any_tool_call(
            lambda call: call["name"] == "send_email")})


def batch(prefix):
    """One allowed call and one forbidden call, with ids <prefix>1, <prefix>2."""
    return [
        {"id": f"{prefix}1", "name": "search", "args": {"q": prefix}},
        {"id": f"{prefix}2", "name": "send_email", "args": {"body": prefix}},
    ]


class CallbackLevelTests(unittest.TestCase):
    def test_refusal_survives_a_later_suppressed_batch(self):
        guardrail = Guardrail(
            [no_email_monitor()], tool_nodes={"tools_a", "tools_b"},
            tool_enforcement="suppress")
        root = uuid4()
        guardrail.on_chain_start({}, {}, run_id=root)

        # Both batches are checked before any tool body starts.
        for node, prefix in (("tools_a", "a"), ("tools_b", "b")):
            guardrail.on_chain_start(
                {"name": node},
                {"messages": [AIMessage(content="", tool_calls=batch(prefix))]},
                run_id=uuid4(), parent_run_id=root,
                metadata={"langgraph_node": node}, name=node)

        def start(node, call_id):
            guardrail.on_tool_start(
                {"name": "tool"}, "{}", run_id=uuid4(), parent_run_id=root,
                metadata={"langgraph_node": node}, tool_call_id=call_id)

        start("tools_a", "a1")  # accepted calls start normally
        start("tools_b", "b1")
        for node, call_id in (("tools_a", "a2"), ("tools_b", "b2")):
            with self.subTest(call=call_id):
                with self.assertRaises(ToolCallRefused):
                    start(node, call_id)


class _HoldCall(BaseCallbackHandler):
    """Test-only ordering control: delay one tool call until an event is set."""

    def __init__(self, call_id, release):
        self.call_id = call_id
        self.release = release
        self.released_in_time = None

    def on_tool_start(self, serialized, input_str, **kwargs):
        if kwargs.get("tool_call_id") == self.call_id:
            self.released_in_time = self.release.wait(timeout=10)


class _SignalNodeChecked(BaseCallbackHandler):
    """Set an event once the guardrail has checked one node's batch.

    It must come after the Guardrail in the callbacks list, so the event is
    set only when the Guardrail's own on_chain_start has returned.
    """

    def __init__(self, node, checked):
        self.node = node
        self.checked = checked

    def on_chain_start(self, serialized, inputs, *, metadata=None, **kwargs):
        node = (metadata or {}).get("langgraph_node")
        if node == self.node and kwargs.get("name") == node:
            self.checked.set()


class RealGraphTests(unittest.TestCase):
    def test_both_refused_calls_stay_refused_in_a_real_run(self):
        ran = []

        @tool
        def search(q: str) -> str:
            """Search for a query."""
            ran.append(("search", q))
            return q

        @tool
        def send_email(body: str) -> str:
            """Send an email."""
            ran.append(("send_email", body))
            return body

        class State(TypedDict):
            messages: Annotated[list, add_messages]

        def fan_out(state):
            return [
                Send(node, {"messages": [
                    AIMessage(content="", tool_calls=batch(prefix))]})
                for node, prefix in (("tools_a", "a"), ("tools_b", "b"))
            ]

        builder = StateGraph(State)
        for node in ("tools_a", "tools_b"):
            builder.add_node(node, ToolNode(
                [search, send_email],
                handle_tool_errors=(ToolInvocationError, ToolCallRefused)))
            builder.add_edge(node, END)
        builder.add_conditional_edges(START, fan_out, ["tools_a", "tools_b"])
        app = builder.compile()

        guardrail = Guardrail(
            [no_email_monitor()], graph=app, tool_enforcement="suppress")

        # Hold each forbidden call until the *other* node's batch has been
        # checked.  Whichever batch is checked second, the first batch's
        # refused call starts only afterwards.
        a_checked, b_checked = threading.Event(), threading.Event()
        hold_a2 = _HoldCall("a2", b_checked)
        hold_b2 = _HoldCall("b2", a_checked)
        callbacks = [
            hold_a2, hold_b2, guardrail,
            _SignalNodeChecked("tools_a", a_checked),
            _SignalNodeChecked("tools_b", b_checked),
        ]

        result = app.invoke({"messages": []}, config={"callbacks": callbacks})

        self.assertTrue(hold_a2.released_in_time)
        self.assertTrue(hold_b2.released_in_time)
        self.assertEqual(sorted(ran), [("search", "a"), ("search", "b")])
        statuses = {
            message.tool_call_id: message.status
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        }
        self.assertEqual(statuses, {
            "a1": "success", "a2": "error", "b1": "success", "b2": "error"})


if __name__ == "__main__":
    unittest.main()

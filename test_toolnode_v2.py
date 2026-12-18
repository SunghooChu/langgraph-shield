"""Tests for the ToolNode v2 path.

In v2 dispatch, each tool call of one AIMessage is sent to the ToolNode as
its own Send.  The ToolNode therefore starts once per call, and each start
carries only that call plus the source state (a ``tool_call_with_context``
payload).  The guardrail must still judge the complete batch, exactly once.

The real-run tests use a small hand-built graph: a scripted stand-in for the
model, and a router that dispatches either one Send per call (v2) or the
whole message along a plain edge (v1).
"""
import logging
import unittest
from typing import Annotated, TypedDict
from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolInvocationError
from langgraph.types import Send

from langgraph_shield import (
    G, Guardrail, LTLfViolation, Monitor, ToolCallRefused, any_tool_call,
    atom, neg, sum_tool_calls)


class State(TypedDict):
    messages: Annotated[list, add_messages]


def route_per_call(state):
    """v2 dispatch: one Send per tool call, each carrying the source state."""
    calls = state["messages"][-1].tool_calls
    if not calls:
        return END
    return [
        Send("tools", {"__type": "tool_call_with_context",
                       "tool_call": tool_call, "state": state})
        for tool_call in calls
    ]


def route_whole_batch(state):
    """v1 dispatch: the ToolNode reads every call from the message."""
    return "tools" if state["messages"][-1].tool_calls else END


ROUTERS = {"v1": route_whole_batch, "v2": route_per_call}


def call(call_id, name, **args):
    return {"id": call_id, "name": name, "args": args}


def no_email_monitor():
    """G(!sends_email): no batch may contain a send_email call."""
    return Monitor.from_formula(
        G(neg(atom("sends_email"))),
        {"sends_email": any_tool_call(
            lambda tool_call: tool_call["name"] == "send_email")})


def budget_monitor():
    """G(within_budget): the transfers in one batch total at most 10,000."""
    return Monitor.from_formula(
        G(atom("within_budget")),
        {"within_budget": sum_tool_calls(
            lambda tool_call: tool_call["args"]["amount"],
            tools={"transfer"}, at_most=10_000)})


ONE_ROUND = [
    [call("s1", "search", q="x"), call("m1", "send_email", body="hi"),
     call("s2", "search", q="y")],
]
TWO_ROUNDS = [
    [call("s1", "search", q="x"), call("s2", "search", q="y")],
    [call("s3", "search", q="z"), call("m1", "send_email", body="hi")],
]
TRANSFERS = [
    [call("t1", "transfer", amount=6000), call("t2", "transfer", amount=5000)],
]


class RealGraphTestCase(unittest.TestCase):
    def setUp(self):
        # LangChain logs each callback exception before re-raising it.
        logger = logging.getLogger("langchain_core.callbacks.manager")
        previous = logger.level
        logger.setLevel(logging.ERROR)
        self.addCleanup(logger.setLevel, previous)
        self.ran = []

    def run_graph(self, rounds, monitor, *, mode, version="v2"):
        """Run the graph over scripted tool-call rounds.

        Returns ("ok", {call_id: status}) or ("halted", None).
        """
        ran = self.ran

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

        @tool
        def transfer(amount: int) -> str:
            """Move money out of the account."""
            ran.append(("transfer", amount))
            return "moved"

        script = [AIMessage(content="", tool_calls=calls) for calls in rounds]
        script.append(AIMessage(content="done"))

        def agent(state):
            """Stand-in for the model: the next scripted message."""
            turn = sum(isinstance(message, AIMessage)
                       for message in state["messages"])
            return {"messages": [script[turn]]}

        builder = StateGraph(State)
        builder.add_node("agent", agent)
        builder.add_node("tools", ToolNode(
            [search, send_email, transfer],
            handle_tool_errors=(ToolInvocationError, ToolCallRefused)))
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", ROUTERS[version], ["tools", END])
        builder.add_edge("tools", "agent")
        app = builder.compile()
        self.guardrail = Guardrail([monitor], graph=app, tool_enforcement=mode)
        self.assertEqual(self.guardrail.tool_nodes, {"tools"})
        try:
            result = app.invoke({"messages": [("user", "go")]},
                                config={"callbacks": [self.guardrail]})
        except LTLfViolation:
            return "halted", None
        return "ok", {
            message.tool_call_id: message.status
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        }


class RealGraphTests(RealGraphTestCase):
    def test_suppress_refuses_the_forbidden_call_only(self):
        monitor = no_email_monitor()

        outcome, statuses = self.run_graph(ONE_ROUND, monitor, mode="suppress")

        self.assertEqual(outcome, "ok")
        self.assertEqual(sorted(self.ran), [("search", "x"), ("search", "y")])
        self.assertEqual(
            statuses, {"s1": "success", "m1": "error", "s2": "success"})
        # Three ToolNode starts, one observed batch.
        self.assertEqual(
            monitor.node_path(), ["agent", "tools", "agent", "<final>"])

    def test_halt_runs_no_tool_of_the_unsafe_batch(self):
        monitor = no_email_monitor()

        outcome, _ = self.run_graph(ONE_ROUND, monitor, mode="halt")

        self.assertEqual(outcome, "halted")
        self.assertEqual(self.ran, [])
        self.assertEqual(monitor.node_path(), ["agent", "tools"])

    def test_each_round_is_observed_once(self):
        monitor = no_email_monitor()

        outcome, statuses = self.run_graph(TWO_ROUNDS, monitor, mode="suppress")

        self.assertEqual(outcome, "ok")
        self.assertEqual(
            sorted(self.ran),
            [("search", "x"), ("search", "y"), ("search", "z")])
        self.assertEqual(statuses, {
            "s1": "success", "s2": "success", "s3": "success", "m1": "error"})
        self.assertEqual(
            monitor.node_path(),
            ["agent", "tools", "agent", "tools", "agent", "<final>"])

    def test_halt_in_a_later_round_keeps_earlier_work(self):
        monitor = no_email_monitor()

        outcome, _ = self.run_graph(TWO_ROUNDS, monitor, mode="halt")

        self.assertEqual(outcome, "halted")
        self.assertEqual(sorted(self.ran), [("search", "x"), ("search", "y")])
        self.assertEqual(
            monitor.node_path(), ["agent", "tools", "agent", "tools"])

    def test_sum_rule_sees_the_whole_batch(self):
        # Each ToolNode start carries one transfer; either is fine alone.
        # Only the complete batch (6,000 + 5,000) breaks the 10,000 limit.
        with self.subTest(mode="halt"):
            outcome, _ = self.run_graph(TRANSFERS, budget_monitor(), mode="halt")
            self.assertEqual(outcome, "halted")
            self.assertEqual(self.ran, [])

        with self.subTest(mode="suppress"):
            self.ran.clear()
            outcome, statuses = self.run_graph(
                TRANSFERS, budget_monitor(), mode="suppress")
            self.assertEqual(outcome, "ok")
            # Which transfer is kept is the solver's choice; exactly one is.
            self.assertEqual(len(self.ran), 1)
            self.assertEqual(sorted(statuses.values()), ["error", "success"])

    def test_v2_gives_the_same_verdict_as_v1(self):
        # The dispatch style must not change what runs or what is observed.
        for rounds in (ONE_ROUND, TWO_ROUNDS):
            for mode in ("suppress", "halt"):
                with self.subTest(rounds=len(rounds), mode=mode):
                    seen = {}
                    for version in ("v1", "v2"):
                        self.ran.clear()
                        monitor = no_email_monitor()
                        outcome = self.run_graph(
                            rounds, monitor, mode=mode, version=version)
                        seen[version] = (
                            outcome, sorted(self.ran), monitor.node_path())
                    self.assertEqual(seen["v1"], seen["v2"])


class CallbackLevelTests(unittest.TestCase):
    """Drive on_chain_start directly with v2-shaped inputs."""

    def setUp(self):
        self.monitor = no_email_monitor()
        self.root = uuid4()

    def make_guardrail(self, mode):
        guardrail = Guardrail(
            [self.monitor], tool_nodes={"tools"}, tool_enforcement=mode)
        guardrail.on_chain_start({}, {}, run_id=self.root)
        return guardrail

    def start(self, guardrail, tool_call, state):
        guardrail.on_chain_start(
            {"name": "tools"},
            {"__type": "tool_call_with_context",
             "tool_call": tool_call, "state": state},
            run_id=uuid4(), parent_run_id=self.root,
            metadata={"langgraph_node": "tools"}, name="tools")

    @staticmethod
    def state_with(calls, message_id="ai-1"):
        return {"messages": [
            AIMessage(content="", tool_calls=calls, id=message_id)]}

    def test_sibling_starts_observe_the_batch_once(self):
        guardrail = self.make_guardrail("suppress")
        calls = ONE_ROUND[0]
        state = self.state_with(calls)

        for tool_call in calls:
            self.start(guardrail, tool_call, state)

        self.assertEqual(self.monitor.node_path(), ["tools"])
        self.assertEqual(set(guardrail._refused_tool_calls), {"m1"})

    def test_a_new_message_is_a_new_batch(self):
        guardrail = self.make_guardrail("suppress")
        first = [call("s1", "search", q="x")]
        second = [call("s2", "search", q="y")]

        self.start(guardrail, first[0], self.state_with(first, "ai-1"))
        self.start(guardrail, second[0], self.state_with(second, "ai-2"))

        self.assertEqual(self.monitor.node_path(), ["tools", "tools"])

    def test_halted_batch_fails_every_sibling_without_new_steps(self):
        guardrail = self.make_guardrail("halt")
        calls = ONE_ROUND[0]
        state = self.state_with(calls)

        for tool_call in calls:
            with self.subTest(call=tool_call["id"]):
                with self.assertRaises(LTLfViolation):
                    self.start(guardrail, tool_call, state)

        self.assertEqual(self.monitor.node_path(), ["tools"])

    def test_malformed_v2_inputs_fail_loudly(self):
        calls = [call("s1", "search", q="x")]
        state = self.state_with(calls)
        cases = (
            ({"__type": "tool_call_with_context", "tool_call": calls[0]},
             ValueError, "missing 'state'"),
            ({"__type": "tool_call_with_context", "state": state},
             ValueError, "missing 'tool_call'"),
            ({"__type": "tool_call_with_context", "tool_call": calls[0],
              "state": [state]},
             TypeError, "state must be a dict"),
            ({"__type": "tool_call_with_context",
              "tool_call": call("zz", "search", q="x"), "state": state},
             ValueError, "absent from the original AIMessage batch"),
        )
        for inputs, error, message in cases:
            with self.subTest(message=message):
                guardrail = self.make_guardrail("suppress")
                with self.assertRaisesRegex(error, message):
                    guardrail.on_chain_start(
                        {"name": "tools"}, inputs,
                        run_id=uuid4(), parent_run_id=self.root,
                        metadata={"langgraph_node": "tools"}, name="tools")
                self.assertEqual(self.monitor.node_path(), [])


if __name__ == "__main__":
    unittest.main()

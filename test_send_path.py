"""Tests for the Send path: routers wrapped with ``Guardrail.send_router``.

Every test runs a real compiled LangGraph.  The graph is
``plan -> (router) -> worker``; the router fans out one Send per job, and
each worker records the job it ran.
"""
import asyncio
import logging
import operator
import unittest
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from langgraph_shield import (
    G, WX, Guardrail, LTLfViolation, Monitor, any_send, atom, implies, neg,
    sum_sends)


class State(TypedDict, total=False):
    rounds: list   # one list of jobs per pass through ``plan``
    turn: int
    done: Annotated[list, operator.add]


def job_sent(job):
    """Proposition: this batch contains a Send carrying ``job``."""
    return any_send(lambda send: send.arg["job"] == job)


def no_delete_monitor():
    """G(!delete): a "delete" job may never be dispatched."""
    return Monitor.from_formula(
        G(neg(atom("delete"))), {"delete": job_sent("delete")})


def fan_out(state):
    """One Send per job planned for the current turn."""
    return [Send("worker", {"job": job})
            for job in state["rounds"][state["turn"] - 1]]


class SendPathTestCase(unittest.TestCase):
    def setUp(self):
        # LangChain logs each callback exception before re-raising it.
        logger = logging.getLogger("langchain_core.callbacks.manager")
        previous = logger.level
        logger.setLevel(logging.ERROR)
        self.addCleanup(logger.setLevel, previous)
        self.worked = []

    def build(self, guardrail, route=fan_out, wrap=True):
        def plan(state):
            return {"turn": state.get("turn", 0) + 1}

        def worker(state):
            self.worked.append(state["job"])
            return {"done": [state["job"]]}

        def other(state):
            self.worked.append("other")
            return {"done": ["other"]}

        def after_worker(state):
            return "plan" if state["turn"] < len(state["rounds"]) else END

        builder = StateGraph(State)
        builder.add_node("plan", plan)
        builder.add_node("worker", worker)
        builder.add_node("other", other)
        builder.add_edge(START, "plan")
        builder.add_conditional_edges(
            "plan",
            guardrail.send_router("plan", route) if wrap else route,
            ["worker", "other"])
        builder.add_conditional_edges("worker", after_worker, ["plan", END])
        builder.add_edge("other", END)
        return builder.compile()

    def run_graph(self, guardrail, rounds, *, route=fan_out, use_async=False):
        app = self.build(guardrail, route)
        config = {"callbacks": [guardrail]}
        state = {"rounds": rounds}
        if use_async:
            return asyncio.run(app.ainvoke(state, config=config))
        return app.invoke(state, config=config)

    def assert_no_pending_children(self, guardrail):
        # Every accepted Send child must have been matched to its batch.
        self.assertEqual(dict(guardrail._expected_send_children), {})


class SuppressModeTests(SendPathTestCase):
    def test_only_the_forbidden_send_is_dropped(self):
        monitor = no_delete_monitor()
        guardrail = Guardrail(
            [monitor], send_sources={"plan"}, tool_enforcement="suppress")

        result = self.run_graph(guardrail, [["read", "delete", "write"]])

        self.assertEqual(sorted(self.worked), ["read", "write"])
        self.assertEqual(sorted(result["done"]), ["read", "write"])
        # The whole fan-out is one step; accepted workers are not seen again.
        self.assertEqual(
            monitor.node_path(), ["plan", "<send:plan>", "<final>"])
        self.assertEqual(len(guardrail._suppressed_sends), 1)
        record = guardrail._suppressed_sends[0]
        self.assertEqual(
            (record["source"], record["index"], record["destination"],
             record["argument"]),
            ("plan", 1, "worker", {"job": "delete"}))
        self.assertIn("G(!delete)", record["reason"])
        self.assert_no_pending_children(guardrail)

    def test_async_run_behaves_the_same(self):
        monitor = no_delete_monitor()
        guardrail = Guardrail(
            [monitor], send_sources={"plan"}, tool_enforcement="suppress")

        result = self.run_graph(
            guardrail, [["read", "delete", "write"]], use_async=True)

        self.assertEqual(sorted(self.worked), ["read", "write"])
        self.assertEqual(sorted(result["done"]), ["read", "write"])
        self.assertEqual(
            monitor.node_path(), ["plan", "<send:plan>", "<final>"])
        self.assert_no_pending_children(guardrail)

    def test_sum_rule_keeps_the_largest_safe_subset(self):
        # Costs 8, 5, 4 with a limit of 9: {5, 4} is the only safe pair.
        within_budget = sum_sends(lambda send: send.arg["job"], at_most=9)
        monitor = Monitor.from_formula(
            G(atom("within_budget")), {"within_budget": within_budget})
        guardrail = Guardrail(
            [monitor], send_sources={"plan"}, tool_enforcement="suppress")

        self.run_graph(guardrail, [[8, 5, 4]])

        self.assertEqual(sorted(self.worked), [4, 5])
        self.assertEqual(
            [record["argument"] for record in guardrail._suppressed_sends],
            [{"job": 8}])

    def test_single_send_object_is_accepted_or_dropped(self):
        for job, expected in (("read", ["read"]), ("delete", [])):
            with self.subTest(job=job):
                self.worked.clear()
                monitor = no_delete_monitor()
                guardrail = Guardrail(
                    [monitor], send_sources={"plan"},
                    tool_enforcement="suppress")

                self.run_graph(
                    guardrail, [[job]],
                    route=lambda state: Send(
                        "worker", {"job": state["rounds"][0][0]}))

                self.assertEqual(self.worked, expected)
                self.assertEqual(
                    monitor.node_path(), ["plan", "<send:plan>", "<final>"])
                self.assert_no_pending_children(guardrail)

    def test_mixed_result_keeps_plain_destinations(self):
        monitor = no_delete_monitor()
        guardrail = Guardrail(
            [monitor], send_sources={"plan"}, tool_enforcement="suppress")

        self.run_graph(
            guardrail, [[]],
            route=lambda state: [
                "other",
                Send("worker", {"job": "read"}),
                Send("worker", {"job": "delete"}),
            ])

        self.assertEqual(sorted(self.worked), ["other", "read"])
        # The plain destination is an ordinary node step.
        self.assertEqual(
            monitor.node_path(), ["plan", "<send:plan>", "other", "<final>"])
        self.assert_no_pending_children(guardrail)

    def test_rule_spans_two_router_calls(self):
        # Once "publish" has been dispatched, "delete" may not be.
        rule = G(implies(atom("publish"), WX(G(neg(atom("delete"))))))
        bindings = {"publish": job_sent("publish"),
                    "delete": job_sent("delete")}
        for rounds, expected in (
                ([["publish"], ["delete", "read"]], ["publish", "read"]),
                ([["read"], ["delete", "read"]], ["delete", "read", "read"])):
            with self.subTest(rounds=rounds):
                self.worked.clear()
                monitor = Monitor.from_formula(rule, bindings)
                guardrail = Guardrail(
                    [monitor], send_sources={"plan"},
                    tool_enforcement="suppress")

                self.run_graph(guardrail, rounds)

                self.assertEqual(sorted(self.worked), expected)
                self.assertEqual(
                    monitor.node_path(),
                    ["plan", "<send:plan>", "plan", "<send:plan>", "<final>"])
                self.assert_no_pending_children(guardrail)


class HaltModeTests(SendPathTestCase):
    def test_unsafe_batch_halts_before_any_worker_runs(self):
        monitor = no_delete_monitor()
        guardrail = Guardrail([monitor], send_sources={"plan"})  # default: halt

        with self.assertRaises(LTLfViolation):
            self.run_graph(guardrail, [["read", "delete", "write"]])

        self.assertEqual(self.worked, [])
        self.assertEqual(monitor.node_path(), ["plan", "<send:plan>"])
        self.assertEqual(guardrail._suppressed_sends, [])

    def test_safe_batch_runs_every_worker(self):
        monitor = no_delete_monitor()
        guardrail = Guardrail([monitor], send_sources={"plan"})

        self.run_graph(guardrail, [["read", "write"]])

        self.assertEqual(sorted(self.worked), ["read", "write"])
        self.assertEqual(
            monitor.node_path(), ["plan", "<send:plan>", "<final>"])
        self.assert_no_pending_children(guardrail)


class RouterWiringTests(SendPathTestCase):
    def test_plain_string_route_adds_no_send_step(self):
        monitor = no_delete_monitor()
        guardrail = Guardrail(
            [monitor], send_sources={"plan"}, tool_enforcement="suppress")

        self.run_graph(guardrail, [[]], route=lambda state: "other")

        self.assertEqual(self.worked, ["other"])
        self.assertEqual(monitor.node_path(), ["plan", "other", "<final>"])

    def test_declared_source_without_wrapper_fails_before_any_node(self):
        guardrail = Guardrail([no_delete_monitor()], send_sources={"plan"})
        app = self.build(guardrail, wrap=False)

        with self.assertRaisesRegex(ValueError, "no send_router wrapper"):
            app.invoke({"rounds": [["read"]]},
                       config={"callbacks": [guardrail]})

        self.assertEqual(self.worked, [])

    def test_send_router_validates_its_arguments(self):
        guardrail = Guardrail([no_delete_monitor()])
        with self.assertRaisesRegex(ValueError, "non-empty node name"):
            guardrail.send_router("", fan_out)
        with self.assertRaisesRegex(TypeError, "callable or a Runnable"):
            guardrail.send_router("plan", "not a router")


if __name__ == "__main__":
    unittest.main()

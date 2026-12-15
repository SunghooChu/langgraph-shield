import unittest
from decimal import Decimal
from fractions import Fraction
from typing import Annotated, TypedDict
from unittest.mock import patch
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolInvocationError
from langgraph.types import Send
from z3 import BoolVal, IntVal, is_true, sat, simplify

from langgraph_shield import (
    G,
    F,
    TRUE,
    Guardrail,
    LTLfViolation,
    Monitor,
    ToolBatchPredicate,
    ToolCallRefused,
    _latest_ai_tool_calls,
    all_tool_calls,
    any_tool_call,
    any_send,
    atom,
    build_table,
    count_sends,
    count_tool_calls,
    implies,
    neg,
    no_tool_call,
    registry_props,
    sum_sends,
    sum_tool_calls,
)


def tool_call(call_id, name="search"):
    return {"id": call_id, "name": name, "args": {}}


def graph_state(calls, **extra):
    return {
        **extra,
        "messages": [AIMessage(content="", tool_calls=list(calls))],
    }


def send_state(sends, **extra):
    return Guardrail._with_sends(extra, sends)


def latest_calls(state):
    for message in reversed(state["messages"]):
        if isinstance(message, AIMessage):
            return list(message.tool_calls)
    raise AssertionError("test state has no AIMessage")


def make_monitor(formula, propositions):
    return Monitor(build_table(formula, propositions), propositions)


class Z3ToolBatchTests(unittest.TestCase):
    def test_default_tool_enforcement_is_halt(self):
        guardrail = Guardrail([make_monitor(TRUE, {})])
        self.assertEqual(guardrail.tool_enforcement, "halt")

    def test_invalid_enforcement_mode_is_rejected(self):
        monitor = make_monitor(TRUE, {})
        with self.assertRaisesRegex(ValueError, "suppress.*halt"):
            Guardrail([monitor], tool_enforcement="greedy")

    def test_missing_required_normalized_call_fields_fail_loudly(self):
        monitor = make_monitor(TRUE, {})
        guardrail = Guardrail([monitor], tool_nodes={"tools"})
        state = graph_state([tool_call("valid")])

        with self.assertRaisesRegex(
                ValueError, "missing required fields: 'id', 'name'"):
            guardrail._observe_tool_batch(
                "tools", state, [{"args": {}}])
        with self.assertRaisesRegex(ValueError, "missing required field: 'id'"):
            guardrail._observe_tool_batch(
                "tools", state, [{"name": "search", "args": {}}])
        with self.assertRaisesRegex(ValueError, "missing required field: 'name'"):
            guardrail._observe_tool_batch(
                "tools", state, [{"id": "c1", "args": {}}])

    def test_required_call_fields_must_be_nonempty_strings(self):
        guardrail = Guardrail(
            [make_monitor(TRUE, {})], tool_nodes={"tools"})
        state = graph_state([tool_call("valid")])
        cases = (
            ({"id": "", "name": "search"}, "invalid id"),
            ({"id": 1, "name": "search"}, "invalid id"),
            ({"id": "c1", "name": ""}, "invalid name"),
            ({"id": "c1", "name": None}, "invalid name"),
        )
        for call, message in cases:
            with self.subTest(call=call):
                with self.assertRaisesRegex(ValueError, message):
                    guardrail._observe_tool_batch("tools", state, [call])

    def test_duplicate_call_ids_are_rejected_before_z3(self):
        monitor = make_monitor(TRUE, {})
        guardrail = Guardrail([monitor], tool_nodes={"tools"})
        state = graph_state([tool_call("valid")])
        calls = [tool_call("same"), tool_call("same", "send_email")]

        with self.assertRaisesRegex(ValueError, "duplicate tool call id"):
            guardrail._observe_tool_batch("tools", state, calls)

    def test_tool_batch_evaluate_requires_an_actual_python_bool(self):
        predicate = ToolBatchPredicate(
            lambda name, state: 1,
            lambda calls, keep: BoolVal(True),
        )

        with self.assertRaisesRegex(TypeError, "actual Python bool.*int"):
            predicate("tools", graph_state([]))

    def test_symbolic_encoder_requires_a_boolean_expression(self):
        python_bool = ToolBatchPredicate(
            lambda name, state: True,
            lambda calls, keep: True,
        )
        expression = Guardrail._symbolic_predicate(
            python_bool, "tools", graph_state([]), [], [], {})
        self.assertTrue(is_true(expression))

        integer_expression = ToolBatchPredicate(
            lambda name, state: True,
            lambda calls, keep: IntVal(1),
        )
        with self.assertRaisesRegex(TypeError, "Z3 Boolean expression.*IntNumRef"):
            Guardrail._symbolic_predicate(
                integer_expression, "tools", graph_state([]), [], [], {})

    def test_z3_expr_requires_aligned_calls_and_keep_variables(self):
        predicate = any_tool_call(lambda call: True)
        with self.assertRaisesRegex(ValueError, "same length"):
            predicate.z3_expr([tool_call("a")], [])

    def test_any_all_and_no_tool_call_empty_semantics(self):
        is_search = lambda call: call["name"] == "search"
        empty = graph_state([])

        self.assertFalse(any_tool_call(is_search)("tools", empty))
        self.assertTrue(all_tool_calls(is_search)("tools", empty))
        self.assertTrue(no_tool_call(is_search)("tools", empty))

        calls = [tool_call("search", "search"),
                 tool_call("mail", "send_email")]
        selected_search_only = [BoolVal(True), BoolVal(False)]
        selected_empty = [BoolVal(False), BoolVal(False)]
        self.assertFalse(is_true(simplify(
            any_tool_call(is_search).z3_expr(calls, selected_empty))))
        self.assertTrue(is_true(simplify(
            all_tool_calls(is_search).z3_expr(calls, selected_empty))))
        self.assertTrue(is_true(simplify(
            all_tool_calls(is_search).z3_expr(calls, selected_search_only))))
        self.assertTrue(is_true(simplify(
            no_tool_call(lambda call: call["name"] == "send_email").z3_expr(
                calls, selected_search_only))))
        self.assertFalse(all_tool_calls(is_search)("tools", graph_state(calls)))

    def test_tool_where_requires_actual_bool_in_concrete_and_symbolic_paths(self):
        calls = [tool_call("a")]
        predicates = {
            "quantifier": any_tool_call(lambda call: 1),
            "count": count_tool_calls(lambda call: 1, at_least=1),
            "sum": sum_tool_calls(1, where=lambda call: 1, at_least=1),
        }

        for path, predicate in predicates.items():
            with self.subTest(path=path, evaluation="concrete"):
                with self.assertRaisesRegex(
                        TypeError, "where must return an actual Python bool.*int"):
                    predicate("tools", graph_state(calls))
            with self.subTest(path=path, evaluation="symbolic"):
                with self.assertRaisesRegex(
                        TypeError, "where must return an actual Python bool.*int"):
                    predicate.z3_expr(calls, [BoolVal(True)])

    def test_send_where_requires_actual_bool_in_concrete_and_symbolic_paths(self):
        sends = [Send("worker", {"cost": 1})]
        predicates = {
            "quantifier": any_send(lambda send: []),
            "count": count_sends(lambda send: [], at_least=1),
            "sum": sum_sends(1, where=lambda send: [], at_least=1),
        }

        for path, predicate in predicates.items():
            with self.subTest(path=path, evaluation="concrete"):
                with self.assertRaisesRegex(
                        TypeError, "where must return an actual Python bool.*list"):
                    predicate("<send:router>", send_state(sends))
            with self.subTest(path=path, evaluation="symbolic"):
                with self.assertRaisesRegex(
                        TypeError, "where must return an actual Python bool.*list"):
                    predicate.z3_expr(sends, [BoolVal(True)])

    def test_optional_missing_where_still_selects_every_scoped_item(self):
        calls = [tool_call("a"), tool_call("b")]
        sends = [Send("worker", {}), Send("worker", {})]

        self.assertTrue(count_tool_calls(exactly=2)("tools", graph_state(calls)))
        self.assertTrue(sum_tool_calls(1, exactly=2)("tools", graph_state(calls)))
        self.assertTrue(count_sends(exactly=2)(
            "<send:router>", send_state(sends)))
        self.assertTrue(sum_sends(1, exactly=2)(
            "<send:router>", send_state(sends)))

    def test_tool_sum_accepts_exact_constants_mappings_and_callables(self):
        calls = [tool_call("search", "search"),
                 tool_call("mail", "send_email")]
        cases = {
            "float constant": sum_tool_calls(0.1, exactly=0.2),
            "Decimal constant": sum_tool_calls(
                Decimal("0.1"), exactly=Decimal("0.2")),
            "mapping": sum_tool_calls(
                {"search": Decimal("0.1"),
                 "send_email": Fraction(1, 3)},
                exactly=Fraction(13, 30)),
            "callable": sum_tool_calls(
                lambda call: Fraction(1, 2), exactly=1),
        }

        for form, predicate in cases.items():
            with self.subTest(form=form, evaluation="concrete"):
                self.assertTrue(predicate("tools", graph_state(calls)))
            with self.subTest(form=form, evaluation="symbolic"):
                self.assertTrue(is_true(simplify(predicate.z3_expr(
                    calls, [BoolVal(True), BoolVal(True)]))))

    def test_send_sum_accepts_exact_constants_mappings_and_callables(self):
        sends = [Send("worker", {"cost": 1}),
                 Send("auditor", {"cost": 2})]
        cases = {
            "constant": sum_sends(
                Fraction(1, 10), exactly=Decimal("0.2")),
            "mapping": sum_sends(
                {"worker": Decimal("0.1"),
                 "auditor": Fraction(1, 3)},
                exactly=Fraction(13, 30)),
            "callable": sum_sends(
                lambda send: send.arg["cost"], exactly=3),
        }

        for form, predicate in cases.items():
            with self.subTest(form=form, evaluation="concrete"):
                self.assertTrue(predicate(
                    "<send:router>", send_state(sends)))
            with self.subTest(form=form, evaluation="symbolic"):
                self.assertTrue(is_true(simplify(predicate.z3_expr(
                    sends, [BoolVal(True), BoolVal(True)]))))

    def test_tool_sum_mapping_missing_key_fails_only_for_qualified_items(self):
        calls = [tool_call("search", "search"),
                 tool_call("mail", "send_email")]
        by_scope = sum_tool_calls(
            {"search": 2}, tools={"search"}, exactly=2)
        by_where = sum_tool_calls(
            {"search": 2},
            where=lambda call: call["name"] == "search", exactly=2)
        missing = sum_tool_calls({"search": 2}, exactly=2)

        for predicate in (by_scope, by_where):
            self.assertTrue(predicate("tools", graph_state(calls)))
            self.assertTrue(is_true(simplify(predicate.z3_expr(
                calls, [BoolVal(True), BoolVal(True)]))))
        with self.assertRaisesRegex(
                KeyError, "tool-call value mapping.*send_email"):
            missing("tools", graph_state(calls))
        with self.assertRaisesRegex(
                KeyError, "tool-call value mapping.*send_email"):
            missing.z3_expr(calls, [BoolVal(True), BoolVal(True)])

    def test_send_sum_mapping_missing_key_fails_only_for_qualified_items(self):
        sends = [Send("worker", {}), Send("auditor", {})]
        by_scope = sum_sends(
            {"worker": 2}, nodes={"worker"}, exactly=2)
        by_where = sum_sends(
            {"worker": 2},
            where=lambda send: send.node == "worker", exactly=2)
        missing = sum_sends({"worker": 2}, exactly=2)

        for predicate in (by_scope, by_where):
            self.assertTrue(predicate(
                "<send:router>", send_state(sends)))
            self.assertTrue(is_true(simplify(predicate.z3_expr(
                sends, [BoolVal(True), BoolVal(True)]))))
        with self.assertRaisesRegex(KeyError, "Send value mapping.*auditor"):
            missing("<send:router>", send_state(sends))
        with self.assertRaisesRegex(KeyError, "Send value mapping.*auditor"):
            missing.z3_expr(sends, [BoolVal(True), BoolVal(True)])

    def test_sum_value_rejects_non_numeric_constants_and_qualified_values(self):
        with self.assertRaisesRegex(TypeError, "tool-call value.*bool"):
            sum_tool_calls(True, exactly=1)

        calls = [tool_call("a")]
        invalid_mapping = sum_tool_calls({"search": "one"}, exactly=1)
        with self.assertRaisesRegex(TypeError, "tool-call value.*str"):
            invalid_mapping("tools", graph_state(calls))
        with self.assertRaisesRegex(TypeError, "tool-call value.*str"):
            invalid_mapping.z3_expr(calls, [BoolVal(True)])

    def test_predicates_search_backward_for_the_latest_ai_message(self):
        state = {
            "messages": [
                AIMessage(content="", tool_calls=[tool_call("a")]),
                HumanMessage(content="later non-AI message"),
            ]
        }
        self.assertTrue(any_tool_call(lambda call: True)("tools", state))

    def test_latest_ai_tool_calls_does_not_treat_none_as_empty(self):
        message = AIMessage(content="")
        message.tool_calls = None
        with self.assertRaises(TypeError):
            _latest_ai_tool_calls({"messages": [message]})

    def test_count_tool_calls_supports_inclusive_at_most(self):
        predicate = count_tool_calls(lambda call: True, at_most=2)
        self.assertTrue(predicate(
            "tools", graph_state([tool_call("a"), tool_call("b")])))
        self.assertFalse(predicate("tools", graph_state([
            tool_call("a"), tool_call("b"), tool_call("c")
        ])))
        self.assertTrue(is_true(simplify(predicate.z3_expr(
            [tool_call("a"), tool_call("b"), tool_call("c")],
            [BoolVal(True), BoolVal(True), BoolVal(False)],
        ))))

    def test_count_tool_calls_requires_exactly_one_valid_selector(self):
        matcher = lambda call: True
        cases = (
            {},
            {"at_least": 1, "at_most": 2},
            {"at_least": 1, "exactly": 1},
            {"at_most": 1, "exactly": 1},
        )
        for selectors in cases:
            with self.subTest(selectors=selectors):
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    count_tool_calls(matcher, **selectors)
        for invalid in (True, -1, 1.5):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "non-negative integer"):
                    count_tool_calls(matcher, at_most=invalid)

    def test_suppress_selects_a_maximum_cardinality_safe_subset(self):
        # Three selected calls is forbidden; every two-call subset is safe.
        three_calls = count_tool_calls(lambda call: True, exactly=3)
        monitor = make_monitor(
            G(neg(atom("three_calls"))), {"three_calls": three_calls})
        guardrail = Guardrail(
            [monitor], tool_nodes={"tools"}, tool_enforcement="suppress")
        calls = [tool_call("a"), tool_call("b"), tool_call("c")]

        guardrail._observe_tool_batch("tools", graph_state(calls), calls)

        selected = latest_calls(monitor.raw_trace[0][1])
        self.assertEqual(len(selected), 2)
        self.assertEqual(len(guardrail._refused_tool_calls), 1)
        self.assertEqual(
            {call["id"] for call in selected}
            | set(guardrail._refused_tool_calls),
            {"a", "b", "c"})
        self.assertEqual(len(monitor.raw_trace), 1)

    def test_non_monotone_predicate_can_reject_empty_but_accept_one(self):
        exactly_one = count_tool_calls(lambda call: True, exactly=1)
        monitor = make_monitor(
            G(atom("exactly_one")), {"exactly_one": exactly_one})
        guardrail = Guardrail(
            [monitor], tool_nodes={"tools"}, tool_enforcement="suppress")
        calls = [tool_call("a"), tool_call("b")]
        state = graph_state(calls)

        empty_state = guardrail._with_tool_calls(state, [])
        self.assertEqual(guardrail._bad_monitors("tools", empty_state),
                         [monitor])

        guardrail._observe_tool_batch("tools", state, calls)

        selected = latest_calls(monitor.raw_trace[0][1])
        self.assertEqual(len(selected), 1)
        self.assertEqual(len(guardrail._refused_tool_calls), 1)
        self.assertNotIn(monitor.monitor_state, monitor.bad)

    def test_halt_mode_commits_full_batch_and_never_calls_solver(self):
        sends_email = any_tool_call(
            lambda call: call["name"] == "send_email")
        monitor = make_monitor(
            G(neg(atom("sends_email"))), {"sends_email": sends_email})
        guardrail = Guardrail([monitor], tool_nodes={"tools"})
        calls = [tool_call("mail", "send_email")]
        guardrail._maximum_safe_subset = lambda *args: self.fail(
            "halt mode invoked Z3")

        with self.assertRaises(LTLfViolation):
            guardrail._observe_tool_batch("tools", graph_state(calls), calls)

        self.assertEqual(
            [call["id"] for call in latest_calls(monitor.raw_trace[0][1])],
            ["mail"])
        self.assertEqual(guardrail._refused_tool_calls, {})

    def test_incomplete_keep_assignment_is_an_invariant_failure(self):
        class IncompleteOptimizer:
            def add(self, *constraints):
                pass

            def maximize(self, objective):
                pass

            def check(self):
                return sat

            def model(self):
                return self

            def eval(self, variable):
                return variable

        guardrail = Guardrail(
            [make_monitor(TRUE, {})],
            tool_nodes={"tools"},
            tool_enforcement="suppress",
        )
        calls = [tool_call("a")]
        with patch("langgraph_shield.Optimize", IncompleteOptimizer):
            with self.assertRaisesRegex(
                    RuntimeError, "concrete Boolean value.*'a'"):
                guardrail._maximum_safe_subset(
                    "tools", graph_state(calls), calls)

    def test_suppress_safe_fast_path_never_calls_solver(self):
        sends_email = any_tool_call(
            lambda call: call["name"] == "send_email")
        monitor = make_monitor(
            G(neg(atom("sends_email"))), {"sends_email": sends_email})
        guardrail = Guardrail(
            [monitor], tool_nodes={"tools"}, tool_enforcement="suppress")
        calls = [tool_call("search")]
        guardrail._maximum_safe_subset = lambda *args: self.fail(
            "safe fast path invoked Z3")

        guardrail._observe_tool_batch("tools", graph_state(calls), calls)

        self.assertEqual(len(latest_calls(monitor.raw_trace[0][1])), 1)
        self.assertEqual(guardrail._refused_tool_calls, {})

    def test_unsat_suppression_commits_original_full_batch(self):
        # This fixed graph-state proposition is false for every call subset.
        monitor = make_monitor(
            G(atom("approved")),
            {"approved": lambda name, state: False})
        guardrail = Guardrail(
            [monitor], tool_nodes={"tools"}, tool_enforcement="suppress")
        calls = [tool_call("a"), tool_call("b")]

        with self.assertRaises(LTLfViolation):
            guardrail._observe_tool_batch("tools", graph_state(calls), calls)

        self.assertEqual(
            [call["id"] for call in latest_calls(monitor.raw_trace[0][1])],
            ["a", "b"])
        self.assertEqual(guardrail._refused_tool_calls, {})

    def test_bad_prefix_reporting_is_aggregated_for_committed_batch(self):
        sends_email = any_tool_call(
            lambda call: call["name"] == "send_email")
        approved = lambda name, state: state.get("approved") is True
        first = make_monitor(
            G(neg(atom("sends_email"))), {"sends_email": sends_email})
        second = make_monitor(
            G(implies(atom("sends_email"), atom("approved"))),
            {"sends_email": sends_email, "approved": approved})
        guardrail = Guardrail(
            [first, second], tool_nodes={"tools"}, tool_enforcement="halt")
        calls = [tool_call("mail", "send_email")]

        with self.assertRaises(LTLfViolation) as caught:
            guardrail._observe_tool_batch(
                "tools", graph_state(calls, approved=False), calls)

        message = str(caught.exception)
        self.assertIn(first.formula, message)
        self.assertIn(second.formula, message)
        self.assertEqual(len(first.raw_trace), 1)
        self.assertEqual(len(second.raw_trace), 1)

    def test_refusal_explains_rules_for_the_chosen_subset_without_resolving(self):
        sends_email = any_tool_call(
            lambda call: call["name"] == "send_email")
        approved = lambda name, state: state.get("approved") is True
        first = make_monitor(
            G(neg(atom("sends_email"))), {"sends_email": sends_email})
        second = make_monitor(
            G(implies(atom("sends_email"), atom("approved"))),
            {"sends_email": sends_email, "approved": approved})
        guardrail = Guardrail(
            [first, second], tool_nodes={"tools"},
            tool_enforcement="suppress")
        calls = [tool_call("search"), tool_call("mail", "send_email")]
        solve_calls = []

        def choose_once(*args):
            solve_calls.append(args)
            return [calls[0]]

        guardrail._maximum_safe_subset = choose_once
        guardrail._observe_tool_batch(
            "tools", graph_state(calls, approved=False), calls)

        self.assertEqual(len(solve_calls), 1)
        reason = guardrail._refused_tool_calls["mail"]
        self.assertIn("chosen maximum-cardinality safe subset", reason)
        self.assertIn("Adding it back to that chosen subset", reason)
        self.assertIn(first.formula, reason)
        self.assertIn(second.formula, reason)

    def test_root_end_reporting_includes_all_non_accepting_monitors(self):
        first = make_monitor(
            F(atom("first")), {"first": lambda name, state: False})
        second = make_monitor(
            F(atom("second")), {"second": lambda name, state: False})
        guardrail = Guardrail([first, second])
        guardrail._root_run_id = uuid4()

        with self.assertRaises(LTLfViolation) as caught:
            guardrail.on_chain_end({}, run_id=guardrail._root_run_id)

        message = str(caught.exception)
        self.assertIn(first.formula, message)
        self.assertIn(second.formula, message)

    def test_monitor_requires_current_bad_good_table_schema(self):
        current = build_table(TRUE, [])

        for missing_key in ("bad", "good"):
            with self.subTest(missing_key=missing_key):
                incomplete = dict(current)
                del incomplete[missing_key]
                with self.assertRaisesRegex(KeyError, missing_key):
                    Monitor(incomplete, {})

        legacy = dict(current)
        legacy["doomed"] = legacy.pop("bad")
        legacy["settled_true"] = legacy.pop("good")
        with self.assertRaisesRegex(KeyError, "bad"):
            Monitor(legacy, {})

    def test_langgraph_toolnode_handles_refusal_and_invocation_errors(self):
        ran = []

        @tool
        def search(q: str) -> str:
            """Search for a query."""
            ran.append("search")
            return q

        @tool
        def send_email(body: str) -> str:
            """Send an email."""
            ran.append("send_email")
            return body

        class State(TypedDict):
            messages: Annotated[list, add_messages]

        builder = StateGraph(State)
        builder.add_node(
            "tools",
            ToolNode([search, send_email],
                     handle_tool_errors=(
                         ToolInvocationError, ToolCallRefused)))
        builder.add_edge(START, "tools")
        builder.add_edge("tools", END)
        app = builder.compile()

        propositions = {
            **registry_props({"tools": {"at_tools"}}),
            "sends_email": any_tool_call(
                lambda call: call["name"] == "send_email"),
        }
        rule = G(implies(atom("at_tools"), neg(atom("sends_email"))))
        monitor = make_monitor(rule, propositions)
        guardrail = Guardrail(
            [monitor], tool_nodes={"tools"}, tool_enforcement="suppress")
        request = AIMessage(content="", tool_calls=[
            {"id": "search-1", "name": "search", "args": {"q": "ltlf"}},
            {"id": "search-bad", "name": "search", "args": {}},
            {"id": "mail-1", "name": "send_email", "args": {"body": "hi"}},
        ])

        result = app.invoke(
            {"messages": [request]}, config={"callbacks": [guardrail]})

        self.assertEqual(ran, ["search"])
        tool_messages = result["messages"][1:]
        statuses = {
            message.tool_call_id: message.status for message in tool_messages
        }
        self.assertEqual(statuses,
                         {"search-1": "success",
                          "search-bad": "error",
                          "mail-1": "error"})
        contents = {
            message.tool_call_id: str(message.content)
            for message in tool_messages
        }
        self.assertIn("chosen maximum-cardinality", contents["mail-1"])
        self.assertIn("ToolInvocationError", contents["search-bad"])
        self.assertEqual(monitor.node_path(), ["tools", "<final>"])


if __name__ == "__main__":
    unittest.main()

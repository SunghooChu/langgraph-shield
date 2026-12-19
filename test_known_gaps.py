"""Known gaps, kept as expected-failure tests.

Each test states the behaviour the guardrail should have.  Every test has a
control case that passes today, which shows that the scenario and its
assertions are sound, and a gap case marked ``xfail(strict=True)``.  When a
gap is fixed, its case starts passing, strict mode reports that as a
failure, and the marker has to be removed.

Not covered here: when several safe subsets are equally large, the solver's
pick is arbitrary.  The intended tie-breaking is an open design question, so
there is no behaviour to assert yet.
"""
import operator
from typing import Annotated, TypedDict
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolInvocationError
from langgraph.types import Command, RetryPolicy, Send, interrupt

from langgraph_shield import (
    F, G, WX, Guardrail, LTLfViolation, Monitor, ToolCallRefused, any_send,
    any_tool_call, atom, count_tool_calls, implies, neg, registry_props,
    sum_tool_calls)


def gap(reason, raises=AssertionError):
    """Mark one case as a known gap that must fail in exactly this way."""
    return pytest.mark.xfail(strict=True, raises=raises, reason=reason)


def halted(invoke):
    """Call ``invoke()``; report whether the guardrail stopped the run."""
    try:
        invoke()
    except LTLfViolation:
        return True
    return False


class LogState(TypedDict, total=False):
    log: Annotated[list, operator.add]


class MessagesState(TypedDict):
    messages: Annotated[list, add_messages]


class JobsState(TypedDict, total=False):
    jobs: list
    done: Annotated[list, operator.add]


def once_then_never(first, later):
    """G(first -> WX G(!later)): after ``first``, ``later`` may not happen."""
    return G(implies(atom(first), WX(G(neg(atom(later))))))


def no_email_monitor():
    return Monitor.from_formula(
        G(neg(atom("sends_email"))),
        {"sends_email": any_tool_call(
            lambda call: call["name"] == "send_email")})


# ---------------------------------------------------------------------------
# Interrupt and resume
# ---------------------------------------------------------------------------
def approval_graph(pause, ran):
    """read -> approve -> email, optionally pausing inside ``approve``."""
    def read(state):
        ran.append("read")
        return {"log": ["read"]}

    def approve(state):
        if pause:
            interrupt("approve?")
        ran.append("approve")
        return {"log": ["approve"]}

    def email(state):
        ran.append("email")
        return {"log": ["email"]}

    builder = StateGraph(LogState)
    builder.add_node("read", read)
    builder.add_node("approve", approve)
    builder.add_node("email", email)
    builder.add_edge(START, "read")
    builder.add_edge("read", "approve")
    builder.add_edge("approve", "email")
    builder.add_edge("email", END)
    return builder.compile(checkpointer=InMemorySaver())


PAUSE_CASES = [
    False,
    pytest.param(True, marks=gap(
        "a resume is a new root run, so monitors reset and the end-of-run "
        "check fires at the pause (assumes an interrupt is a pause, which is "
        "an open design question)")),
]


@pytest.mark.parametrize("pause", PAUSE_CASES)
def test_rule_state_survives_interrupt_and_resume(pause):
    ran = []
    app = approval_graph(pause, ran)
    props = registry_props({"read": {"read"}, "email": {"email"}})
    monitor = Monitor.from_formula(once_then_never("read", "email"), props)
    guardrail = Guardrail([monitor])
    config = {"configurable": {"thread_id": "t"}, "callbacks": [guardrail]}

    stopped = halted(lambda: app.invoke({}, config))
    if pause and not stopped:
        stopped = halted(lambda: app.invoke(Command(resume=True), config))

    # ``read`` ran, so ``email`` must be stopped before its body runs.
    assert stopped
    assert "email" not in ran


@pytest.mark.parametrize("pause", PAUSE_CASES)
def test_a_paused_run_does_not_fail_an_eventually_rule(pause):
    ran = []
    app = approval_graph(pause, ran)
    monitor = Monitor.from_formula(
        F(atom("email")), registry_props({"email": {"email"}}))
    guardrail = Guardrail([monitor])
    config = {"configurable": {"thread_id": "t"}, "callbacks": [guardrail]}

    stops = [halted(lambda: app.invoke({}, config))]
    if pause:
        stops.append(halted(lambda: app.invoke(Command(resume=True), config)))

    # The run does reach ``email``, so no part of it should be stopped.
    assert not any(stops)
    assert ran == ["read", "approve", "email"]


# ---------------------------------------------------------------------------
# One Guardrail, overlapping runs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("overlap", [
    False,
    pytest.param(True, marks=gap(
        "a second root start resets the monitors shared with the first run")),
])
def test_a_second_run_does_not_reset_the_first_runs_state(overlap):
    props = registry_props({"read": {"read"}, "email": {"email"}})
    monitor = Monitor.from_formula(once_then_never("read", "email"), props)
    guardrail = Guardrail([monitor])

    def start_node(root, node):
        guardrail.on_chain_start(
            {"name": node}, {}, run_id=uuid4(), parent_run_id=root,
            metadata={"langgraph_node": node}, name=node)

    first = uuid4()
    guardrail.on_chain_start({}, {}, run_id=first)
    start_node(first, "read")
    if overlap:
        try:
            guardrail.on_chain_start({}, {}, run_id=uuid4())
        except Exception:
            return  # refusing the overlapping run is an acceptable fix

    assert halted(lambda: start_node(first, "email"))


# ---------------------------------------------------------------------------
# ToolNodes the batch checks do not reach
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("nested", [
    False,
    pytest.param(True, marks=gap(
        "ToolNodes are only detected at the top level of the graph")),
])
def test_tool_rules_apply_to_a_toolnode_inside_a_subgraph(nested):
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

    def agent(state):
        return {"messages": [AIMessage(content="", tool_calls=[
            {"id": "s1", "name": "search", "args": {"q": "x"}},
            {"id": "m1", "name": "send_email", "args": {"body": "hi"}},
        ])]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode([search, send_email]))
    builder.add_edge(START, "agent")
    builder.add_edge("agent", "tools")
    builder.add_edge("tools", END)
    app = builder.compile()
    if nested:
        outer = StateGraph(MessagesState)
        outer.add_node("team", app)
        outer.add_edge(START, "team")
        outer.add_edge("team", END)
        app = outer.compile()
    guardrail = Guardrail([no_email_monitor()], graph=app)

    stopped = halted(lambda: app.invoke(
        {"messages": []}, config={"callbacks": [guardrail]}))

    assert stopped
    assert ran == []


@pytest.mark.parametrize("wrapped", [
    False,
    pytest.param(True, marks=gap(
        "a guarded Send child returns early in on_chain_start, before the "
        "ToolNode batch check")),
])
def test_tool_rules_apply_when_a_guarded_send_targets_a_toolnode(wrapped):
    moved = []

    @tool
    def transfer(amount: int) -> str:
        """Move money out of the account."""
        moved.append(amount)
        return "moved"

    def agent(state):
        return {"messages": [AIMessage(content="", tool_calls=[
            {"id": "t1", "name": "transfer", "args": {"amount": 6000}},
            {"id": "t2", "name": "transfer", "args": {"amount": 5000}},
        ])]}

    def route(state):
        return [Send("tools", {"messages": [state["messages"][-1]]})]

    within_budget = sum_tool_calls(
        lambda call: call["args"]["amount"], tools={"transfer"},
        at_most=10_000)
    monitor = Monitor.from_formula(
        G(atom("within_budget")), {"within_budget": within_budget})
    guardrail = Guardrail([monitor])

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode([transfer]))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        guardrail.send_router("agent", route) if wrapped else route,
        ["tools"])
    builder.add_edge("tools", END)
    app = builder.compile()
    guardrail.bind_graph(app)

    halted(lambda: app.invoke(
        {"messages": []}, config={"callbacks": [guardrail]}))

    assert sum(moved) <= 10_000


@pytest.mark.parametrize("payload", [
    "tool_call_with_context",
    pytest.param("tool_call_list", marks=gap(
        "a plain list of tool calls is rejected as a non-dict node input; "
        "this fails closed", raises=TypeError)),
])
def test_per_call_dispatch_is_judged_for_every_payload_form(payload):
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

    def agent(state):
        if any(isinstance(message, ToolMessage)
               for message in state["messages"]):
            return {"messages": [AIMessage(content="done")]}
        return {"messages": [AIMessage(content="", tool_calls=[
            {"id": "s1", "name": "search", "args": {"q": "x"}},
            {"id": "m1", "name": "send_email", "args": {"body": "hi"}},
        ])]}

    def route(state):
        calls = state["messages"][-1].tool_calls
        if not calls:
            return END
        if payload == "tool_call_list":
            return [Send("tools", [tool_call]) for tool_call in calls]
        return [
            Send("tools", {"__type": "tool_call_with_context",
                           "tool_call": tool_call, "state": state})
            for tool_call in calls
        ]

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(
        [search, send_email],
        handle_tool_errors=(ToolInvocationError, ToolCallRefused)))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route, ["tools", END])
    builder.add_edge("tools", "agent")
    app = builder.compile()
    guardrail = Guardrail(
        [no_email_monitor()], graph=app, tool_enforcement="suppress")

    app.invoke({"messages": []}, config={"callbacks": [guardrail]})

    assert ran == ["search"]


# ---------------------------------------------------------------------------
# Sends that do not pass through send_router
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dispatch", [
    "guarded_router",
    pytest.param("command_goto", marks=gap(
        "Sends returned inside Command(goto=...) never reach send_router")),
])
def test_send_rules_apply_however_the_sends_are_dispatched(dispatch):
    worked = []
    monitor = Monitor.from_formula(
        G(neg(atom("delete"))),
        {"delete": any_send(lambda send: send.arg["job"] == "delete")})

    def sends(state):
        return [Send("worker", {"job": job}) for job in state["jobs"]]

    def worker(state):
        worked.append(state["job"])
        return {"done": [state["job"]]}

    builder = StateGraph(JobsState)
    builder.add_node("worker", worker)
    if dispatch == "guarded_router":
        guardrail = Guardrail([monitor], send_sources={"plan"})
        builder.add_node("plan", lambda state: {})
        builder.add_conditional_edges(
            "plan", guardrail.send_router("plan", sends), ["worker"])
    else:
        guardrail = Guardrail([monitor])
        builder.add_node(
            "plan", lambda state: Command(goto=sends(state)),
            destinations=("worker",))
    builder.add_edge(START, "plan")
    builder.add_edge("worker", END)
    app = builder.compile()

    halted(lambda: app.invoke(
        {"jobs": ["read", "delete"]}, config={"callbacks": [guardrail]}))

    assert "delete" not in worked


# ---------------------------------------------------------------------------
# Proposals are recorded, not completions
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("first_attempt_fails", [
    False,
    pytest.param(True, marks=gap(
        "each attempt of a retried node is recorded as a separate step "
        "(depends on the open question of whether a proposal or a "
        "completion counts as the action)")),
])
def test_a_retried_node_counts_once(first_attempt_fails):
    attempts, ran = [], []

    def pay(state):
        attempts.append(1)
        if first_attempt_fails and len(attempts) == 1:
            raise ConnectionError("temporary failure")
        ran.append("pay")
        return {"log": ["pay"]}

    builder = StateGraph(LogState)
    builder.add_node("pay", pay, retry_policy=RetryPolicy(
        max_attempts=3, initial_interval=0.0, jitter=False,
        retry_on=ConnectionError))
    builder.add_edge(START, "pay")
    builder.add_edge("pay", END)
    app = builder.compile()
    # ``pay`` may run at most once.
    monitor = Monitor.from_formula(
        once_then_never("pay", "pay"), registry_props({"pay": {"pay"}}))
    guardrail = Guardrail([monitor])

    stopped = halted(lambda: app.invoke({}, config={"callbacks": [guardrail]}))

    # One successful payment happened, so the rule is not broken.
    assert not stopped
    assert ran == ["pay"]


@pytest.mark.parametrize("audit_fails", [
    False,
    pytest.param(True, marks=gap(
        "an accepted tool call counts as done even when its body raises "
        "(depends on the open question of whether a proposal or a "
        "completion counts as the action)")),
])
def test_a_failed_tool_call_does_not_satisfy_an_eventually_rule(audit_fails):
    @tool
    def audit(note: str) -> str:
        """Write an audit record."""
        if audit_fails:
            raise RuntimeError("audit store is down")
        return "logged"

    def agent(state):
        if any(isinstance(message, ToolMessage)
               for message in state["messages"]):
            return {"messages": [AIMessage(content="done")]}
        return {"messages": [AIMessage(content="", tool_calls=[
            {"id": "a1", "name": "audit", "args": {"note": "n"}}])]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode([audit], handle_tool_errors=True))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        lambda state: "tools" if state["messages"][-1].tool_calls else END,
        ["tools", END])
    builder.add_edge("tools", "agent")
    app = builder.compile()
    # An audit record must be written at some point.
    monitor = Monitor.from_formula(
        F(atom("audited")),
        {"audited": count_tool_calls(tools={"audit"}, at_least=1)})
    guardrail = Guardrail([monitor], graph=app)

    stopped = halted(lambda: app.invoke(
        {"messages": []}, config={"callbacks": [guardrail]}))

    # The run ends with a violation exactly when no record was written.
    assert stopped == audit_fails

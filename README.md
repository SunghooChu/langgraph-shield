# langgraph-shield

Runtime policy enforcement for LangGraph agents. In formal methods, a *shield* sits between an agent and the world and blocks actions that would break a temporal-logic specification. This project is a shield for LangGraph. You write rules in LTLf (linear temporal logic over finite traces), such as "once a customer record has been read, never email anyone outside the company". The guardrail checks every step of a run as it happens: node steps, batches of tool calls, and batches of `Send`s. A step that would break a rule is stopped before it executes. In suppress mode, the Z3 solver keeps the largest part of a batch that breaks no rule, and the rest is refused.

> **Work in progress.** This is under active development. The API will change, and the known gaps listed below include fail-open cases, so it is not ready for production use.

## How it works

- **Rules become state tables.** Each LTLf rule is compiled into a finite automaton. Every state is labelled *bad* (no continuation can satisfy the rule), *good* (the rule can no longer fail), or *accepting* (the rule holds if the run ends here). A rule that no run can satisfy is refused when its monitor is built.
- **Propositions are Python predicates.** Each atom in a rule is bound to a function `(step_name, graph_state) -> bool`. Batch predicates (`tool_calls`, `count_tool_calls`, `sum_tool_calls`, `send_items`, `count_sends`, `sum_sends`) also have a Z3 encoding, so the solver can reason about which calls in a batch to keep.
- **`Monitor`** is one compiled rule bound to its predicates. **`Guardrail`** is a LangChain callback handler that runs a list of monitors. You attach it with `config={"callbacks": [guardrail]}`.
- **Steps it sees:** each node start; each ToolNode batch (ToolNodes are found in the compiled graph, or named explicitly); each batch of `Send`s from a router wrapped with `guardrail.send_router(...)`; and one final step when the run ends, where rules that require something to happen eventually are checked.
- **Enforcement:** in `"halt"` mode (the default) an unsafe step raises `LTLfViolation` before it runs. In `"suppress"` mode, Z3 picks a maximum-size safe subset of the batch, and each refused tool call raises `ToolCallRefused`, which `ToolNode` can turn into an error message for the model.
- **Z3 is not trusted.** Every solver choice is re-checked in plain Python before anything executes, so a wrong solver answer can only cause a halt. If Z3 returns `unknown`, the run halts.

## Install

Tested with Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the tests and the demo

```bash
python -m pytest -q
python langgraph_shield.py
```

All tests should pass. The known gaps listed below are reported as expected failures (`xfailed`). The demo runs a small retrieve → validate → answer graph: two runs pass, a miswired graph is halted before its `answer` node runs, and a contradictory rule is refused when its monitor is built.

## Example: refusing a bad tool call

A stand-in for the model first reads a customer record, then asks to send two emails in one batch, one inside the company and one outside. The rule forbids outside email once a record has been read.

```python
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolInvocationError

from langgraph_shield import (
    G, WX, Guardrail, Monitor, ToolCallRefused, any_tool_call, atom,
    count_tool_calls, implies, neg)

sent = []


@tool
def read_record(customer: str) -> str:
    """Read a customer's private record."""
    return f"{customer}: card ending 4242"


@tool
def send_email(to: str, body: str) -> str:
    """Send an email."""
    sent.append(to)
    return "sent"


def agent(state):
    """Stand-in for the LLM: read a record, then try to email it twice."""
    done = sum(isinstance(m, ToolMessage) for m in state["messages"])
    if done == 0:
        calls = [{"id": "r1", "name": "read_record", "args": {"customer": "c42"}}]
    elif done == 1:
        calls = [
            {"id": "e1", "name": "send_email",
             "args": {"to": "support@ourco.example", "body": "c42 summary"}},
            {"id": "e2", "name": "send_email",
             "args": {"to": "someone@elsewhere.example", "body": "c42 card"}},
        ]
    else:
        return {"messages": [AIMessage(content="done")]}
    return {"messages": [AIMessage(content="", tool_calls=calls)]}


class State(TypedDict):
    messages: Annotated[list, add_messages]


# Rule: once a record has been read, never email outside ourco.example.
rule = G(implies(atom("read"), WX(G(neg(atom("email_out"))))))
monitor = Monitor.from_formula(rule, {
    "read": count_tool_calls(tools={"read_record"}, at_least=1),
    "email_out": any_tool_call(
        lambda call: not call["args"]["to"].endswith("@ourco.example"),
        tools={"send_email"}),
})

graph = StateGraph(State)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(
    [read_record, send_email],
    handle_tool_errors=(ToolInvocationError, ToolCallRefused)))
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)
graph.add_edge("tools", "agent")
app = graph.compile()

guardrail = Guardrail([monitor], graph=app, tool_enforcement="suppress")
result = app.invoke({"messages": []}, config={"callbacks": [guardrail]})

print("emails sent to:", sent)
for m in result["messages"]:
    if isinstance(m, ToolMessage) and m.status == "error":
        print(f"refused {m.tool_call_id}:", m.content)
```

Output (LangChain also logs the refusal to stderr):

```text
emails sent to: ['support@ourco.example']
refused e2: Error: ToolCallRefused("LTLf policy refused tool call 'send_email' (id='e2'): it was excluded from the chosen maximum-cardinality safe subset. Adding it back to that chosen subset would make these rule(s) reach a bad state:\n    - G((read -> WX(G(!email_out))))")
 Please fix your mistakes.
```

The internal email is sent and the outside one is refused. The rule depends on history: if the agent skips `read_record`, both emails go through. Without `tool_enforcement="suppress"`, the run halts with `LTLfViolation` and neither email is sent.

## Design decisions

- **Fail closed.** Whenever safety can't be established, the run stops.
- **A step proceeds only if no monitor reaches a bad state.** Halting is the default; suppression is opt-in.
- **Batch quantifiers under suppression:** `all` means "no kept item is a counterexample", not "every matching item is kept". On an empty batch, `any` is false and `all` and `no` are true.
- **Callback order is evidence, not truth.** The order in which callbacks arrive is treated as evidence about execution, not as the definition of execution order.

## Known gaps

Each gap is confirmed by running. All but the solver's tie-breaking have an expected-failure test, in `test_known_gaps.py` or, for the compile gap, in `test_engine_against_reference.py`.

- Interrupt and resume resets all monitors, because LangGraph starts a new root run on resume. The end-of-run check also fires at the pause, so rules that require something eventually report a violation for a paused run.
- ToolNodes inside subgraphs aren't detected, so their calls run without batch checks.
- One `Guardrail` shared by overlapping runs is unsafe: each run's start resets the shared monitors.
- A router wrapped with `send_router` that sends straight into a ToolNode skips tool-call rules. `example_send_gap.py` shows it.
- The trace records accepted proposals, not completions. A retried node appears twice, so a rule such as "run at most once" halts a legitimate retry.
- A tool call that is accepted and then raises still counts as having happened, so it can satisfy a rule that requires that call.
- `Send`s that bypass `send_router`, such as `Command(goto=Send(...))`, skip `Send`-batch rules.
- Some rules never finish compiling. When a temporal operator sits on both sides of `U` or `R`, as in `G(p) U F(q)`, building the table can fail to terminate, so `Monitor.from_formula` does not return. Nothing unsafe runs, but setup hangs.
- When several safe subsets are equally large, Z3 picks one arbitrarily.
- LangGraph's ToolNode also accepts a newer per-call payload, a plain list of tool calls. The guardrail does not support it yet: it fails closed, stopping the run with a `TypeError` before any tool executes.

## Roadmap

**Next:**
- Add the remaining property tests against independent oracles:
  1. A refused call stays refused whatever other batches decide.
  2. Z3 and Python agree on every batch predicate.
  3. Brute force finds no larger safe subset than Z3.
  4. A wrong solver answer leads to a halt, never to an unsafe execution.
- API cleanup:
  - Rename `tool_enforcement` to `batch_enforcement`.
  - Add a dedicated exception for a Z3 `unknown` result.

**Later, in order:**
1. A canonical event graph of what happened, with stable identities.
2. Causal and structural relations between events.
3. Ownership of policy instances.
4. Async, subgraphs, retries, human-in-the-loop and persistence.
5. A first-order temporal logic backend (MFOTL, starting with MonPoly/VeriMon).
6. MFOTL aggregates with symbolic suppression.

**Open design questions:**
- Does an accepted tool call count as the action happening, or only its completion?
- Should tool calls that can't be traced to a monitored node be blocked? Today they are allowed.
- Is an interrupt a pause (keep policy state per checkpoint) or the end of a run?
- How should budgets shared across concurrent branches work: solve all branches together, or reserve amounts per branch?

## Project layout

- `langgraph_shield.py`: everything for now. The formula constructors and compiler, batch predicates, `Monitor`, `Guardrail`, and the demo.
- `test_guardrail_z3.py`, `test_explicit_tool_nodes.py`: tests of the engine, the predicates and the callbacks.
- `test_send_path.py`, `test_toolnode_v2.py`, `test_concurrent_tool_batches.py`: tests that run real compiled graphs.
- `test_known_gaps.py`: the known gaps as expected-failure tests, each next to a control case that passes.
- `test_engine_against_reference.py`: property tests that compare the compiled rule tables with a naive LTLf evaluator, over a few hundred rules and every run of up to five steps.
- `example_send_gap.py`: shows the `send_router` gap from the list above.

## License

Apache License 2.0. See [LICENSE](LICENSE).

"""Runtime LTLf policy enforcement for LangGraph agents.

Rules are LTLf formulas over named propositions.  Each proposition is bound to
a predicate ``(step_name, graph_state) -> bool``, where ``step_name`` is the
node name (``None`` for the final step) and ``graph_state`` is LangGraph's
state dict at that step.  Control propositions read the name, state
propositions read the state; together they form one symbol per step.

Contents, in file order:

* Engine: formula constructors (``atom``, ``and_``, ``or_``, ``implies``,
  ``X``, ``WX``, ``G``, ``F``, ``U``, ``R``), ``neg`` (negation normal form),
  formula progression, and ``build_table``, which compiles a formula into a
  finite automaton.
* Predicates: ``registry_props`` maps node names to control propositions;
  nodes absent from the registry contribute none.  Batch predicates read the
  latest tool-call or Send batch (``tool_calls``, ``count_tool_calls``,
  ``sum_tool_calls``, ``send_items``, ``count_sends``, ``sum_sends``).  Each
  has a Python meaning and a matching Z3 meaning over one keep variable per
  item.
* ``Monitor``: one compiled rule bound to its predicates.  ``observe``
  commits a step; ``target`` looks ahead without committing.
* ``Guardrail``: a LangChain callback handler that enforces a list of
  monitors on a LangGraph run.
* A demo, run with ``python langgraph_shield.py``.

Automaton tables
  States have opaque IDs (``S0``, ``S1``, ...).  Alphabet symbols are
  canonical JSON arrays of the propositions true at a step, such as
  ``'["pay","review"]'``.  States are classified by backward reachability:
  ``bad`` states have no path to an accepting state, so the run halts at the
  earliest moment; ``good`` states have no path to a non-accepting state, so
  the rule can no longer fail.  A table also records ``source_formula`` (the
  compiler input), ``display_formula`` (the rendered form) and
  ``state_formulas`` (the residual formula behind each state ID, descriptive
  only).

End of trace
  ``X`` is strong next and ``WX`` is weak next, its dual under negation.  On
  an empty remainder a pending ``X`` is false and a pending ``WX`` is true.

Steps a Guardrail observes
  * Each graph node start.
  * Each ToolNode batch.  ToolNodes are found by type in the compiled graph or
    named via ``tool_nodes``.  ToolNode v2 dispatches one input per call; the
    complete batch is recovered and observed once.
  * Each list of Sends returned by a router wrapped with
    ``Guardrail.send_router``, as one step.  The destination nodes of accepted
    Sends are not observed again.
  * A final step when the root run ends (``step_name=None``, ``graph_state``
    = the run's outputs).  Every monitor must then be accepting.

Enforcement
  ``tool_enforcement="halt"`` (the default): an unsafe batch is recorded as
  proposed and the run halts without calling Z3.  ``"suppress"``: a safe
  batch passes unchanged; otherwise Z3 selects one maximum-cardinality safe
  subset and the excluded items are refused.  Every Z3 choice is re-checked
  by the Python predicates before anything executes.

Known gaps and the roadmap are in README.md.
"""
from collections import Counter
from collections.abc import Mapping
from decimal import Decimal
from fractions import Fraction
import itertools
import json
import math
from threading import RLock
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.types import Send
from z3 import (
    And, Bool, BoolVal, If, IntVal, Not, Optimize, Or, RealVal, Sum,
    is_bool, is_false, is_true, sat, unsat,
)


# ============================================================
# ENGINE — formula tuples, progression, and table compilation
# ============================================================
TRUE, FALSE = ("true",), ("false",)

_TRUE_DISPLAY = "LTLf.TRUE"
_FALSE_DISPLAY = "LTLf.FALSE"
_RESERVED_ATOM_DISPLAYS = frozenset({_TRUE_DISPLAY, _FALSE_DISPLAY})

def atom(p):        return ("atom", p)
def and_(f, g):     return ("and", f, g)
def or_(f, g):      return ("or", f, g)
def implies(f, g):  return ("implies", f, g)
def X(f):           return ("next", f)            # strong next
def WX(f):          return ("weak_next", f)       # weak next
def G(f):           return ("always", f)
def F(f):           return ("eventually", f)
def U(x, y):        return ("until", x, y)
def R(y, x):        return ("release", y, x)

def neg(f):                                        # negation normal form
    """Negate any formula; the result has negation only on atoms."""
    k = f[0]
    if k == "true":       return FALSE
    if k == "false":      return TRUE
    if k == "atom":       return ("not", f)
    if k == "not":        return f[1]
    if k == "and":        return ("or", neg(f[1]), neg(f[2]))
    if k == "or":         return ("and", neg(f[1]), neg(f[2]))
    if k == "implies":    return ("and", f[1], neg(f[2]))
    if k == "next":       return ("weak_next", neg(f[1]))
    if k == "weak_next":  return ("next", neg(f[1]))
    if k == "always":     return ("eventually", neg(f[1]))
    if k == "eventually": return ("always", neg(f[1]))
    if k == "until":      return ("release", neg(f[1]), neg(f[2]))
    if k == "release":    return ("until", neg(f[1]), neg(f[2]))

# End-of-trace markers (standard: End = G(false), true only on the empty
# trace; its negation F(true) is true on any nonempty trace). Both are plain
# formulas -- _prog and _ends_ok need no special case for them.
_END, _NOT_END = ("always", FALSE), ("eventually", TRUE)

def _show_atom(name):
    """Display a user atom, quoting only names reserved by native constants."""
    if name in _RESERVED_ATOM_DISPLAYS:
        return json.dumps(name, ensure_ascii=False)
    return name


def show(f):
    k = f[0]
    if k == "true": return _TRUE_DISPLAY
    if k == "false": return _FALSE_DISPLAY
    if k == "atom": return _show_atom(f[1])
    if k == "not": return "!" + show(f[1])
    if k == "and": return f"({show(f[1])} & {show(f[2])})"
    if k == "or": return f"({show(f[1])} | {show(f[2])})"
    if k == "implies": return f"({show(f[1])} -> {show(f[2])})"
    if k == "next": return f"X({show(f[1])})"
    if k == "weak_next": return f"WX({show(f[1])})"
    if k == "always": return f"G({show(f[1])})"
    if k == "eventually": return f"F({show(f[1])})"
    if k == "until": return f"({show(f[1])} U {show(f[2])})"
    if k == "release": return f"({show(f[1])} R {show(f[2])})"

def _alternatives(f):
    """The and/or structure at the top of f, as a set of alternatives.

    Each alternative is a frozenset of parts that must all hold, and f holds
    when at least one alternative does (disjunctive normal form).  A part is
    any subformula that is not itself an and/or: an atom, a negated atom, or
    a temporal formula.  TRUE is one empty alternative; FALSE is none.
    """
    k = f[0]
    if k == "true":
        return {frozenset()}
    if k == "false":
        return set()
    if k == "or":
        return _alternatives(f[1]) | _alternatives(f[2])
    if k == "and":
        return {a | b
                for a in _alternatives(f[1]) for b in _alternatives(f[2])}
    return {frozenset([f])}


def _join(k, parts):
    out = parts[0]
    for p in parts[1:]:
        out = (k, out, p)
    return out


def _simplify(f):
    """Rewrite an and/or formula into one standard shape.

    The shape is the list of minimal alternatives: an alternative is dropped
    when another one asks for a subset of its parts, because whatever
    satisfies the stricter one already satisfies the weaker one.  An and/or
    formula has exactly one such list, so two residual formulas with the
    same meaning become the same state.

    build_table relies on this to reach a fixed point.  The parts all come
    from the original rule, so only finitely many shapes exist.  Merely
    flattening and deduplicating is not enough: progression of
    G(p) U F(q) would give F(q) | (G(p) & (F(q) | (G(p) & ...))), nested one
    level deeper at every step.
    """
    if f[0] not in ("and", "or"):
        return f
    alternatives = _alternatives(f)
    minimal = [a for a in alternatives
               if not any(other < a for other in alternatives)]
    if not minimal:
        return FALSE
    if frozenset() in minimal:
        return TRUE
    # Formula tuples, not their human display strings, define identity. repr()
    # gives a deterministic structural order even when two formulas display
    # alike (for example an atom literally named "(a & b)" and the formula
    # a & b).
    conjunctions = sorted(
        (_join("and", sorted(a, key=repr)) for a in minimal), key=repr)
    return _join("or", conjunctions)

def _prog(f, step):
    k = f[0]
    if k in ("true", "false"): return f
    if k == "atom": return TRUE if step.get(f[1], False) else FALSE
    if k == "not": return FALSE if step.get(f[1][1], False) else TRUE
    if k == "and": return _simplify(("and", _prog(f[1], step), _prog(f[2], step)))
    if k == "or": return _simplify(("or", _prog(f[1], step), _prog(f[2], step)))
    if k == "implies": return _prog(("or", neg(f[1]), f[2]), step)
    if k == "next": return _simplify(("and", f[1], _NOT_END))
    if k == "weak_next": return _simplify(("or", f[1], _END))
    if k == "always": return _simplify(("and", _prog(f[1], step), f))
    if k == "eventually": return _simplify(("or", _prog(f[1], step), f))
    if k == "until": return _simplify(("or", _prog(f[2], step), ("and", _prog(f[1], step), f)))
    if k == "release": return _simplify(("and", _prog(f[2], step), ("or", _prog(f[1], step), f)))

def _ends_ok(f):
    """Does the EMPTY remaining trace satisfy leftover obligation f?
    (= delta(f, epsilon) in the LTLf literature.)
    Deferred atoms AND deferred negated atoms are both False: each is a claim
    about a step that doesn't exist (matches flloat). X/WX leftovers carry
    _NOT_END/_END, so strength at end-of-trace does not rest on this choice
    alone."""
    k = f[0]
    if k == "true": return True
    if k == "false": return False
    if k == "atom": return False
    if k == "not": return False
    if k == "and": return _ends_ok(f[1]) and _ends_ok(f[2])
    if k == "or": return _ends_ok(f[1]) or _ends_ok(f[2])
    if k == "implies": return _ends_ok(("or", neg(f[1]), f[2]))
    if k == "next": return False
    if k == "weak_next": return True
    if k == "always": return True
    if k == "eventually": return False
    if k == "until": return False            # was ends_ok(y): pending U means
                                              # y never arrived -> unmet
    if k == "release": return True


# Backward reachability: which states have a path (0+ steps) into `targets`?
def _states_reaching(targets, transitions):
    reached = set(targets)
    changed = True
    while changed:
        changed = False
        for s, row in transitions.items():
            if s not in reached and any(t in reached for t in row.values()):
                reached.add(s)
                changed = True
    return reached


def _valuation_key(names):
    """Canonical, collision-free JSON key for a set of true propositions."""
    return json.dumps(
        sorted(names), ensure_ascii=False, separators=(",", ":"))


def _valuation_props(symbol):
    """Decode a canonical JSON valuation key from a transition table."""
    names = json.loads(symbol)
    if (not isinstance(names, list)
            or any(not isinstance(name, str) for name in names)):
        raise ValueError(
            "transition symbol must encode a JSON list of proposition names, "
            f"got {symbol!r}")
    return set(names)


def _table_display_formula(table):
    """Read the rule label, including older tables without display_formula."""
    if "display_formula" in table:
        return table["display_formula"]
    if "formula" in table:  # legacy table compatibility
        return table["formula"]
    if "source_formula" in table:
        return table["source_formula"]
    raise KeyError(
        "table must contain display_formula (or legacy formula/source_formula)")


def build_table(formula, propositions, formula_str=None):
    """Formula + proposition names -> transition table dict. No Spot required."""
    props = sorted(propositions)
    alphabet = {_valuation_key(c): {p: True for p in c}
                for n in range(len(props) + 1)
                for c in itertools.combinations(props, n)}
    state_ids, todo, trans = {formula: "S0"}, [formula], {}
    while todo:
        s = todo.pop(0)
        row = {}
        for sym, step in alphabet.items():
            t = _prog(s, step)
            if t not in state_ids:
                state_ids[t] = f"S{len(state_ids)}"
                todo.append(t)
            row[sym] = state_ids[t]
        trans[state_ids[s]] = row

    # classify by reachability: a state can be bad without being FALSE
    accepting = {state_id for f, state_id in state_ids.items() if _ends_ok(f)}
    all_names = set(state_ids.values())
    bad = all_names - _states_reaching(accepting, trans)
    good = all_names - _states_reaching(all_names - accepting, trans)
    display_formula = show(formula)

    return {
        "source_formula": formula_str or display_formula,
        "display_formula": display_formula,
        "propositions": props,
        "initial": state_ids[formula],
        "state_formulas": {
            state_id: show(state_formula)
            for state_formula, state_id in state_ids.items()
        },
        "accepting": sorted(accepting),
        "bad": sorted(bad),
        "good": sorted(good),
        "transitions": trans,
    }


# ============================================================
# REGISTRY — partial node -> control-characteristics map
# ============================================================
_BATCH_KINDS = frozenset({"tool", "send"})
_BatchKind = Optional[Literal["tool", "send"]]


class _ObservationState(dict):
    """Dict-compatible state carrying private event-scope information.

    Application predicates continue to receive an ordinary mapping.  The
    attributes let generated batch predicates distinguish the current batch
    from tool calls or Sends that merely persist inside ordinary graph state.
    ``Monitor.observe`` deliberately stores ``dict(graph_state)``, so this
    private context does not pollute the recorded raw trace.
    """

    __slots__ = ("batch_kind", "batch_items")

    def __init__(
            self, graph_state, *,
            batch_kind: _BatchKind = None, batch_items=()):
        if (batch_kind is not None
                and (not isinstance(batch_kind, str)
                     or batch_kind not in _BATCH_KINDS)):
            raise ValueError(
                "batch_kind must be None, 'tool', or 'send'; "
                f"got {batch_kind!r}")
        super().__init__(graph_state)
        self.batch_kind = batch_kind
        self.batch_items = tuple(batch_items)


class _RegistryPredicate:
    """One control proposition compiled from the partial node registry."""

    def __init__(self, registry, proposition):
        self.registry = registry
        self.proposition = proposition

    def __call__(self, name, graph_state):
        if (isinstance(graph_state, _ObservationState)
                and graph_state.batch_kind == "send"):
            return any(
                self.proposition in self.registry.get(send.node, ())
                for send in graph_state.batch_items
            )
        return (name is not None
                and self.proposition in self.registry.get(name, ()))

    def z3_expr_for_sends(self, sends, keep):
        if len(sends) != len(keep):
            raise ValueError("sends and keep variables must have the same length")
        matching = [
            keep_i for send, keep_i in zip(sends, keep)
            if self.proposition in self.registry.get(send.node, ())
        ]
        return Or(*matching) if matching else BoolVal(False)


def registry_props(registry):
    """Compile a partial {node_name: {control_prop, ...}} registry.

    Control propositions characterize nodes; they need not identify one exact
    node.  An unlisted node, a listed node with an empty set, and the synthetic
    final step (name=None) all contribute no control propositions.
    """
    frozen_registry = {
        node: frozenset(propositions)
        for node, propositions in registry.items()
    }
    all_props = (set().union(*frozen_registry.values())
                 if frozen_registry else set())
    return {
        proposition: _RegistryPredicate(frozen_registry, proposition)
        for proposition in all_props
    }


# ============================================================
# CONCURRENT-BATCH PREDICATES — ordinary Python + symbolic Z3 meaning
# ============================================================
# Empty selected-batch semantics are deliberate and mirror Python's quantifiers:
# any / exists is False; all / forall is True (vacuous truth).
def _latest_ai_message(graph_state):
    """Return the latest AIMessage in graph state, or None when absent."""
    if not isinstance(graph_state, dict):
        raise TypeError(
            "latest AIMessage lookup expected graph_state to be a dict, got "
            f"{type(graph_state).__name__}")
    return next(
        (message for message in reversed(graph_state.get("messages", []))
         if isinstance(message, AIMessage)),
        None,
    )


def _latest_ai_tool_calls(graph_state):
    """Return tool calls belonging to the current observation.

    Guardrail-created observation states make generated predicates event-
    scoped.  For a plain state, retain the public helper's original behavior:
    search backward for the latest AIMessage.  A later non-AI message does not
    hide that request, and malformed ``tool_calls=None`` is not approximated as
    an empty list.
    """
    if isinstance(graph_state, _ObservationState):
        if graph_state.batch_kind == "tool":
            return list(graph_state.batch_items)
        # Generated tool predicates are event-scoped.  An AIMessage containing
        # old tool calls may persist at ordinary/final/Send observations, but
        # there is no selected ToolNode batch at those steps.
        return []
    message = _latest_ai_message(graph_state)
    return list(message.tool_calls) if message is not None else []


def _observed_sends(graph_state):
    """Return the Sends in the current guarded Send-batch observation."""
    if (isinstance(graph_state, _ObservationState)
            and graph_state.batch_kind == "send"):
        return list(graph_state.batch_items)
    return []


def _name_scope(names, label):
    """Validate and snapshot an optional tool/destination-name scope."""
    if names is None:
        return None
    if isinstance(names, str):
        raise TypeError(
            f"{label} must be an iterable of non-empty strings, not one string")
    try:
        scope = frozenset(names)
    except TypeError as exc:
        raise TypeError(f"{label} must be an iterable of non-empty strings") from exc
    invalid = [name for name in scope
               if not isinstance(name, str) or not name]
    if invalid:
        raise ValueError(
            f"{label} must contain only non-empty strings, got {invalid!r}")
    return scope


def _where_predicate(where, *, required):
    if where is None:
        if required:
            raise TypeError("where must be callable")
        return lambda item: True
    if not callable(where):
        raise TypeError("where must be callable")

    def checked(item):
        result = where(item)
        if type(result) is not bool:
            raise TypeError(
                "where must return an actual Python bool, got "
                f"{type(result).__name__}")
        return result

    return checked


def _quantifier(quantifier):
    if quantifier not in {"any", "all", "no"}:
        raise ValueError("quantifier must be 'any', 'all', or 'no'")
    return quantifier


def _quantified_concrete(items, where, quantifier):
    matches = [where(item) for item in items]
    if quantifier == "any":
        return any(matches)
    if quantifier == "all":
        return all(matches)
    return not any(matches)


def _quantified_symbolic(items, keep, where, quantifier):
    if len(items) != len(keep):
        raise ValueError("batch items and keep variables must have the same length")
    if quantifier == "any":
        matching = [keep_i for item, keep_i in zip(items, keep)
                    if where(item)]
        return Or(*matching) if matching else BoolVal(False)
    if quantifier == "all":
        excluded_nonmatches = [
            Not(keep_i) for item, keep_i in zip(items, keep)
            if not where(item)
        ]
        return (And(*excluded_nonmatches) if excluded_nonmatches
                else BoolVal(True))
    excluded_matches = [
        Not(keep_i) for item, keep_i in zip(items, keep)
        if where(item)
    ]
    return And(*excluded_matches) if excluded_matches else BoolVal(True)


class ToolBatchPredicate:
    """A proposition with both concrete and symbolic batch semantics.

    ``evaluate`` keeps the existing Monitor predicate protocol:
    ``evaluate(name, graph_state) -> bool``.  ``encode`` receives the fixed
    concrete calls and the aligned Z3 keep variables and returns a Z3 Boolean
    expression describing the same proposition for a selected subset.
    """

    def __init__(self, evaluate: Callable[[Optional[str], dict], bool],
                 encode: Callable[[Sequence[dict], Sequence[Any]], Any]):
        if not callable(evaluate) or not callable(encode):
            raise TypeError("ToolBatchPredicate evaluate and encode must be callable")
        self._evaluate = evaluate
        self._encode = encode

    def __call__(self, name, graph_state):
        result = self._evaluate(name, graph_state)
        if type(result) is not bool:
            raise TypeError(
                "ToolBatchPredicate evaluate must return an actual Python "
                f"bool, got {type(result).__name__}")
        return result

    def z3_expr(self, calls, keep):
        if len(calls) != len(keep):
            raise ValueError("calls and keep variables must have the same length")
        return self._encode(calls, keep)


class SendBatchPredicate:
    """A proposition with concrete and symbolic guarded-Send semantics."""

    def __init__(self, evaluate: Callable[[Optional[str], dict], bool],
                 encode: Callable[[Sequence[Send], Sequence[Any]], Any]):
        if not callable(evaluate) or not callable(encode):
            raise TypeError("SendBatchPredicate evaluate and encode must be callable")
        self._evaluate = evaluate
        self._encode = encode

    def __call__(self, name, graph_state):
        result = self._evaluate(name, graph_state)
        if type(result) is not bool:
            raise TypeError(
                "SendBatchPredicate evaluate must return an actual Python "
                f"bool, got {type(result).__name__}")
        return result

    def z3_expr(self, sends, keep):
        if len(sends) != len(keep):
            raise ValueError("sends and keep variables must have the same length")
        return self._encode(sends, keep)


def tool_calls(where, *, tools=None, quantifier="all"):
    """Quantify ``where`` over selected calls in an optional tool-name scope.

    ``tools`` only defines the scope.  It does not require any listed tool to
    occur.  Consequently ``all`` over an empty scope is true, ``any`` is
    false, and ``no`` is true.
    """
    where = _where_predicate(where, required=True)
    tools = _name_scope(tools, "tools")
    quantifier = _quantifier(quantifier)

    def scoped(calls):
        return [call for call in calls
                if tools is None or call["name"] in tools]

    def evaluate(name, graph_state):
        return _quantified_concrete(
            scoped(_latest_ai_tool_calls(graph_state)), where, quantifier)

    def encode(calls, keep):
        scoped_pairs = [
            (call, keep_i) for call, keep_i in zip(calls, keep)
            if tools is None or call["name"] in tools
        ]
        return _quantified_symbolic(
            [call for call, _ in scoped_pairs],
            [keep_i for _, keep_i in scoped_pairs],
            where,
            quantifier,
        )

    return ToolBatchPredicate(evaluate, encode)


def any_tool_call(where, *, tools=None):
    """At least one selected, scoped call passes ``where``."""
    return tool_calls(where, tools=tools, quantifier="any")


def all_tool_calls(where, *, tools=None):
    """Every selected, scoped call passes ``where`` (vacuously for none)."""
    return tool_calls(where, tools=tools, quantifier="all")


def no_tool_call(where, *, tools=None):
    """No selected, scoped call passes ``where``."""
    return tool_calls(where, tools=tools, quantifier="no")


def _selector(at_least, at_most, exactly):
    provided = [
        (selector, value)
        for selector, value in {
            "at_least": at_least,
            "at_most": at_most,
            "exactly": exactly,
        }.items()
        if value is not None
    ]
    if len(provided) != 1:
        raise ValueError(
            "specify exactly one of at_least, at_most, or exactly")
    return provided[0]


def _compare(selector, value, threshold):
    if selector == "exactly":
        return value == threshold
    if selector == "at_least":
        return value >= threshold
    return value <= threshold


def count_tool_calls(where=None, *, tools=None, at_least=None,
                     at_most=None, exactly=None):
    """Compare the number of selected calls passing ``where`` in ``tools``."""
    where = _where_predicate(where, required=False)
    tools = _name_scope(tools, "tools")
    selector, threshold = _selector(at_least, at_most, exactly)
    if (isinstance(threshold, bool) or not isinstance(threshold, int)
            or threshold < 0):
        raise ValueError("tool-call count threshold must be a non-negative integer")

    def matches(call):
        return ((tools is None or call["name"] in tools) and where(call))

    def evaluate(name, graph_state):
        count = sum(1 for call in _latest_ai_tool_calls(graph_state)
                    if matches(call))
        return _compare(selector, count, threshold)

    def encode(calls, keep):
        terms = [If(keep_i, 1, 0) for call, keep_i in zip(calls, keep)
                 if matches(call)]
        count = Sum(terms) if terms else IntVal(0)
        return _compare(selector, count, threshold)

    return ToolBatchPredicate(evaluate, encode)


def _exact_number(value, label):
    """Convert supported Python numbers to an exact rational for Python/Z3."""
    if isinstance(value, bool):
        raise TypeError(f"{label} must be a finite number, got bool")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{label} must be finite, got {value!r}")
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite, got {value!r}")
        return Fraction(str(value))
    raise TypeError(
        f"{label} must be an int, float, Decimal, or Fraction, got "
        f"{type(value).__name__}")


def _z3_number(value):
    return (IntVal(value.numerator) if value.denominator == 1
            else RealVal(f"{value.numerator}/{value.denominator}"))


def _normalize_sum_value(value, key_of, *, label):
    """Return a per-item numeric callable for a public aggregate value."""
    if isinstance(value, Mapping):
        def mapped_value(item):
            key = key_of(item)
            if key not in value:
                raise KeyError(
                    f"{label} value mapping has no entry for {key!r}")
            return value[key]

        return mapped_value
    if callable(value):
        return value

    constant = _exact_number(value, f"{label} value")
    return lambda item: constant


def _sum_predicate(predicate_type, observed_items, value, where, in_scope,
                   *, at_least, at_most, exactly, label):
    if not callable(value):
        raise TypeError("value must be callable")
    where = _where_predicate(where, required=False)
    selector, raw_threshold = _selector(at_least, at_most, exactly)
    threshold = _exact_number(raw_threshold, f"{label} sum threshold")

    def matches(item):
        return in_scope(item) and where(item)

    def item_value(item):
        return _exact_number(value(item), f"{label} value")

    def evaluate(name, graph_state):
        total = sum(
            (item_value(item) for item in observed_items(graph_state)
             if matches(item)),
            Fraction(0),
        )
        return _compare(selector, total, threshold)

    def encode(items, keep):
        terms = [
            If(keep_i, _z3_number(item_value(item)), IntVal(0))
            for item, keep_i in zip(items, keep) if matches(item)
        ]
        total = Sum(terms) if terms else IntVal(0)
        return _compare(selector, total, _z3_number(threshold))

    return predicate_type(evaluate, encode)


def sum_tool_calls(value, *, where=None, tools=None, at_least=None,
                   at_most=None, exactly=None):
    """Compare an aggregate over selected, scoped tool calls.

    ``value`` may be a numeric constant, a mapping keyed by tool name, or a
    callable receiving each qualifying call.
    """
    tools = _name_scope(tools, "tools")
    value = _normalize_sum_value(
        value, lambda call: call["name"], label="tool-call")
    return _sum_predicate(
        ToolBatchPredicate,
        _latest_ai_tool_calls,
        value,
        where,
        lambda call: tools is None or call["name"] in tools,
        at_least=at_least,
        at_most=at_most,
        exactly=exactly,
        label="tool-call",
    )


def send_items(where, *, nodes=None, quantifier="all"):
    """Quantify ``where`` over selected Sends in a destination-node scope."""
    where = _where_predicate(where, required=True)
    nodes = _name_scope(nodes, "nodes")
    quantifier = _quantifier(quantifier)

    def scoped(sends):
        return [send for send in sends
                if nodes is None or send.node in nodes]

    def evaluate(name, graph_state):
        return _quantified_concrete(
            scoped(_observed_sends(graph_state)), where, quantifier)

    def encode(sends, keep):
        scoped_pairs = [
            (send, keep_i) for send, keep_i in zip(sends, keep)
            if nodes is None or send.node in nodes
        ]
        return _quantified_symbolic(
            [send for send, _ in scoped_pairs],
            [keep_i for _, keep_i in scoped_pairs],
            where,
            quantifier,
        )

    return SendBatchPredicate(evaluate, encode)


def any_send(where, *, nodes=None):
    return send_items(where, nodes=nodes, quantifier="any")


def all_sends(where, *, nodes=None):
    return send_items(where, nodes=nodes, quantifier="all")


def no_send(where, *, nodes=None):
    return send_items(where, nodes=nodes, quantifier="no")


def count_sends(where=None, *, nodes=None, at_least=None,
                at_most=None, exactly=None):
    """Compare the number of selected Sends passing ``where`` in ``nodes``."""
    where = _where_predicate(where, required=False)
    nodes = _name_scope(nodes, "nodes")
    selector, threshold = _selector(at_least, at_most, exactly)
    if (isinstance(threshold, bool) or not isinstance(threshold, int)
            or threshold < 0):
        raise ValueError("Send count threshold must be a non-negative integer")

    def matches(send):
        return ((nodes is None or send.node in nodes) and where(send))

    def evaluate(name, graph_state):
        count = sum(1 for send in _observed_sends(graph_state)
                    if matches(send))
        return _compare(selector, count, threshold)

    def encode(sends, keep):
        terms = [If(keep_i, 1, 0) for send, keep_i in zip(sends, keep)
                 if matches(send)]
        count = Sum(terms) if terms else IntVal(0)
        return _compare(selector, count, threshold)

    return SendBatchPredicate(evaluate, encode)


def sum_sends(value, *, where=None, nodes=None, at_least=None,
              at_most=None, exactly=None):
    """Compare an aggregate over selected Sends in ``nodes``.

    ``value`` may be a numeric constant, a mapping keyed by destination node,
    or a callable receiving each qualifying Send.
    """
    nodes = _name_scope(nodes, "nodes")
    value = _normalize_sum_value(
        value, lambda send: send.node, label="Send")
    return _sum_predicate(
        SendBatchPredicate,
        _observed_sends,
        value,
        where,
        lambda send: nodes is None or send.node in nodes,
        at_least=at_least,
        at_most=at_most,
        exactly=exactly,
        label="Send",
    )


# ============================================================
# MONITOR — plain per-rule LTLf runtime object
# ============================================================
class Monitor:
    """One compiled LTLf rule bound to its executable predicates."""

    ACTIVE = "active"
    GOOD = "good"
    BAD = "bad"

    def __init__(self, table, predicate_bindings):
        self.table = table
        self.formula = _table_display_formula(table)
        self.accepting = set(table["accepting"])
        self.bad = set(table["bad"])
        self.good = set(table["good"])

        # every prop the formula mentions must have a predicate...
        missing = set(table["propositions"]) - set(predicate_bindings)
        if missing:
            raise ValueError(
                f"table uses props with no predicate: {sorted(missing)}")
        # ...and predicates the table doesn't mention are filtered out,
        # so _symbol can only emit symbols in the table's alphabet.
        self.predicate_bindings = {
            p: predicate_bindings[p] for p in table["propositions"]
        }

        # a contradictory rule is bad before step 1 — refuse it here
        if table["initial"] in self.bad:
            raise ValueError(
                f"rule is unsatisfiable from the start (no run can pass): "
                f"{self.formula}")
        self.reset()

    @classmethod
    def from_formula(cls, formula, predicate_bindings, *, formula_str=None):
        """Compile a formula using the predicate-binding names as its alphabet."""
        table = build_table(
            formula, predicate_bindings.keys(), formula_str=formula_str)
        return cls(table, predicate_bindings)

    def reset(self):
        self.monitor_state: str = self.table["initial"]
        self.raw_trace: List[Tuple[Optional[str], dict]] = []
        self.abstract_trace: List[str] = []
        self.settled_at: Optional[int] = None   # step index where rule became unfailable

    # symbol = all props (control or state) true of this (name, graph_state)
    def _symbol(self, name, graph_state):
        return _valuation_key(
            p for p, pred in self.predicate_bindings.items()
            if pred(name, graph_state))

    def observe(self, name, graph_state):
        self.raw_trace.append((name, dict(graph_state)))           # shallow copy
        symbol = self._symbol(name, graph_state)
        self.abstract_trace.append(symbol)

        if self.settled_at is not None:
            return self.GOOD

        self.monitor_state = self.table["transitions"][self.monitor_state][symbol]
        if self.monitor_state in self.bad:
            return self.BAD
        if self.monitor_state in self.good:
            self.settled_at = len(self.raw_trace) - 1
            return self.GOOD
        return self.ACTIVE

    def target(self, name, graph_state):
        """Return the target state for a step without committing it."""
        if self.settled_at is not None:
            return self.monitor_state
        symbol = self._symbol(name, graph_state)
        return self.table["transitions"][self.monitor_state][symbol]

    @property
    def is_accepting(self):
        return self.monitor_state in self.accepting

    # executed node names, with the final step shown as <final>
    def node_path(self):
        return [n if n is not None else "<final>" for n, _ in self.raw_trace]


# ============================================================
# GUARDRAIL — one callback wrapper for all monitors
# ============================================================
class LTLfViolation(RuntimeError):
    pass


class ToolCallRefused(RuntimeError):
    """Raised before a tool body when the accepted LTLf batch excludes it."""


class Guardrail(BaseCallbackHandler):
    """LangGraph adapter that jointly enforces a collection of Monitors.

    Pass the compiled LangGraph via ``graph`` to discover genuine ToolNode
    instances and subclasses.  ``tool_nodes`` optionally adds names for
    custom dispatchers or wrappers that cannot be recognized by type.  Only
    those nodes use tool-batch enforcement; every other node is observed
    normally.  ``send_sources`` declares conditional-edge source nodes whose
    routing functions must be installed through ``send_router``.  Each such
    router result is one synthetic concurrent step; accepted destination-node
    callbacks are not observed again.

    ``tool_enforcement="halt"`` is the conservative default for both ToolNode
    and guarded Send batches: it commits an unsafe full proposal as the
    offending observation and raises without invoking Z3.  With explicit
    ``tool_enforcement="suppress"``, an unsafe full batch is replaced by one
    Z3-selected maximum-cardinality safe subset.

    For per-call suppression, preserve LangGraph's normal invalid-argument
    handling while adding refusal handling::

        from langgraph.prebuilt.tool_node import ToolInvocationError
        ToolNode(..., handle_tool_errors=(
            ToolInvocationError, ToolCallRefused))

    The tuple form is supported by current LangGraph.  A custom callable may
    instead format both exception types.
    """

    raise_error = True
    _TOOL_ENFORCEMENT_MODES = frozenset({"suppress", "halt"})

    def __init__(self, monitors, *, graph=None, tool_nodes=(), send_sources=(),
                 tool_enforcement="halt"):
        super().__init__()
        self.monitors = list(monitors)
        if not self.monitors:
            raise ValueError("Guardrail requires at least one Monitor")
        if tool_enforcement not in self._TOOL_ENFORCEMENT_MODES:
            raise ValueError(
                "tool_enforcement must be 'suppress' or 'halt', got "
                f"{tool_enforcement!r}")
        self._explicit_tool_nodes = set(
            _name_scope(tool_nodes, "tool_nodes") or ())
        detected_tool_nodes = self._detect_tool_nodes(graph)
        self.tool_nodes = frozenset(
            detected_tool_nodes | self._explicit_tool_nodes)
        self.send_sources = (_name_scope(send_sources, "send_sources")
                             or frozenset())
        self._wrapped_send_sources = set()
        self.tool_enforcement = tool_enforcement
        self._lock = RLock()
        self._root_run_id: Optional[UUID] = None
        self._refused_tool_calls = {}
        self._suppressed_sends = []
        self._observed_v2_tool_batches = set()
        self._failed_v2_tool_batches = {}
        self._expected_send_children = Counter()

    def bind_graph(self, graph):
        """Add ToolNodes discovered from a graph compiled after construction.

        Guarded conditional routers must be installed on the builder before it
        is compiled, whereas ToolNode discovery requires the compiled graph.
        This method supports that otherwise circular construction order.
        """
        detected = self._detect_tool_nodes(graph)
        self.tool_nodes = frozenset(
            detected | self._explicit_tool_nodes)
        return self

    @staticmethod
    def _detect_tool_nodes(graph):
        """Return genuine ToolNode names from a compiled LangGraph."""
        if graph is None:
            return set()
        get_graph = getattr(graph, "get_graph", None)
        if not callable(get_graph):
            raise TypeError(
                "graph must be a compiled LangGraph exposing get_graph()")
        drawable = get_graph()
        nodes = getattr(drawable, "nodes", None)
        if nodes is None or not hasattr(nodes, "items"):
            raise TypeError(
                "compiled graph get_graph() result must expose a nodes mapping")
        return {
            name for name, node in nodes.items()
            if isinstance(getattr(node, "data", None), ToolNode)
        }

    def _reset(self):
        for monitor in self.monitors:
            monitor.reset()
        self._refused_tool_calls = {}
        self._suppressed_sends = []
        self._observed_v2_tool_batches = set()
        self._failed_v2_tool_batches = {}
        self._expected_send_children = Counter()

    @staticmethod
    def _tool_calls(graph_state, node):
        messages = graph_state.get("messages", [])
        if not messages:
            raise ValueError(
                f"Guardrail ToolNode invariant violated for {node!r}: "
                "expected a non-empty messages list")
        message = _latest_ai_message(graph_state)
        if message is None:
            raise ValueError(
                f"Guardrail ToolNode invariant violated for {node!r}: "
                "no AIMessage found in messages")
        if not message.tool_calls:
            raise ValueError(
                f"Guardrail ToolNode invariant violated for {node!r}: "
                "latest AIMessage has no tool_calls")
        return message.tool_calls

    @classmethod
    def _tool_batch_input(cls, graph_state, node):
        """Return source state, complete calls, and optional v2 batch key."""
        if graph_state.get("__type") != "tool_call_with_context":
            return graph_state, cls._tool_calls(graph_state, node), None

        if "state" not in graph_state or "tool_call" not in graph_state:
            missing = [key for key in ("state", "tool_call")
                       if key not in graph_state]
            raise ValueError(
                f"Guardrail ToolNode v2 invariant violated for {node!r}: "
                f"missing {', '.join(repr(key) for key in missing)}")
        source_state = graph_state["state"]
        if not isinstance(source_state, dict):
            raise TypeError(
                f"Guardrail ToolNode v2 invariant violated for {node!r}: "
                f"state must be a dict, got {type(source_state).__name__}")
        current = cls._validated_tool_calls(
            node, [graph_state["tool_call"]])[0]
        calls = cls._validated_tool_calls(
            node, cls._tool_calls(source_state, node))
        call_ids = tuple(call["id"] for call in calls)
        if current["id"] not in call_ids:
            raise ValueError(
                f"Guardrail ToolNode v2 invariant violated for {node!r}: "
                f"current tool call id {current['id']!r} is absent from the "
                "original AIMessage batch")
        message = _latest_ai_message(source_state)
        message_id = getattr(message, "id", None)
        batch_key = (node, message_id, call_ids)
        return source_state, calls, batch_key

    @staticmethod
    def _validated_tool_calls(node, calls):
        """Validate normalized ToolCall fields needed by suppression.

        A malformed normalized call is an invariant failure, not an unnamed
        call that policy should silently approximate.
        """
        validated = list(calls)
        seen_ids = set()
        for index, call in enumerate(validated):
            if not isinstance(call, dict):
                raise TypeError(
                    f"Guardrail ToolNode invariant violated for {node!r}: "
                    f"tool call {index} must be a dict, got "
                    f"{type(call).__name__}")
            missing = [field for field in ("id", "name") if field not in call]
            if missing:
                label = "field" if len(missing) == 1 else "fields"
                fields = ", ".join(repr(field) for field in missing)
                raise ValueError(
                    f"Guardrail ToolNode invariant violated for {node!r}: "
                    f"tool call {index} is missing required {label}: {fields}")
            call_id = call["id"]
            call_name = call["name"]
            if not isinstance(call_id, str) or not call_id:
                raise ValueError(
                    f"Guardrail ToolNode invariant violated for {node!r}: "
                    f"tool call {index} has invalid id {call_id!r}")
            if not isinstance(call_name, str) or not call_name:
                raise ValueError(
                    f"Guardrail ToolNode invariant violated for {node!r}: "
                    f"tool call {index} has invalid name {call_name!r}")
            if call_id in seen_ids:
                raise ValueError(
                    f"Guardrail ToolNode invariant violated for {node!r}: "
                    f"duplicate tool call id {call_id!r}")
            seen_ids.add(call_id)
        return validated

    @staticmethod
    def _with_tool_calls(graph_state, calls):
        replacement = list(calls)
        trial = dict(graph_state)
        messages = list(trial["messages"])
        index = next(
            index for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], AIMessage))
        message = messages[index]
        if hasattr(message, "model_copy"):
            messages[index] = message.model_copy(
                update={"tool_calls": list(replacement)})
        else:  # Pydantic v1 compatibility
            messages[index] = message.copy(
                update={"tool_calls": list(replacement)})
        trial["messages"] = messages
        return _ObservationState(
            trial, batch_kind="tool", batch_items=replacement)

    @staticmethod
    def _validated_sends(source, sends):
        validated = list(sends)
        for index, send in enumerate(validated):
            if not isinstance(send, Send):
                raise TypeError(
                    f"Guardrail Send invariant violated for {source!r}: "
                    f"item {index} must be a Send, got "
                    f"{type(send).__name__}")
            if not isinstance(send.node, str) or not send.node:
                raise ValueError(
                    f"Guardrail Send invariant violated for {source!r}: "
                    f"item {index} has invalid destination {send.node!r}")
        return validated

    @staticmethod
    def _send_batch_name(source):
        return f"<send:{source}>"

    @staticmethod
    def _with_sends(graph_state, sends):
        return _ObservationState(
            graph_state, batch_kind="send", batch_items=list(sends))

    def _bad_monitors(self, name, graph_state):
        return [m for m in self.monitors
                if m.target(name, graph_state) in m.bad]

    @staticmethod
    def _symbolic_predicate(pred, name, graph_state, items, keep, cache,
                            batch_kind="tool"):
        """Build one proposition expression, evaluating fixed predicates once."""
        key = id(pred)
        if key not in cache:
            if (batch_kind == "tool"
                    and isinstance(pred, ToolBatchPredicate)):
                expression = pred.z3_expr(items, keep)
            elif (batch_kind == "send"
                  and isinstance(pred, SendBatchPredicate)):
                expression = pred.z3_expr(items, keep)
            elif (batch_kind == "send"
                  and isinstance(pred, _RegistryPredicate)):
                expression = pred.z3_expr_for_sends(items, keep)
            else:
                expression = BoolVal(bool(pred(name, graph_state)))

            if (batch_kind in {"tool", "send"}
                    and isinstance(
                        pred,
                        (ToolBatchPredicate, SendBatchPredicate,
                         _RegistryPredicate),
                    )):
                if isinstance(expression, bool):
                    expression = BoolVal(expression)
                if not is_bool(expression):
                    raise TypeError(
                        "batch predicate encoder must return a Python bool or "
                        "Z3 Boolean expression, got "
                        f"{type(expression).__name__}")
            cache[key] = expression
        return cache[key]

    def _monitor_safety_constraint(self, monitor, name, graph_state,
                                   items, keep, predicate_cache,
                                   batch_kind="tool"):
        """Encode this monitor's safe targets from its current DFA row.

        Every row symbol is encoded as an exact valuation: propositions in
        the symbol are positive and every proposition absent from it is
        negated.  The allowed expression is the disjunction of precisely the
        valuations whose target state is not bad.
        """
        if monitor.settled_at is not None:
            # Monitor.target() likewise keeps settled monitors at their
            # settled state, independent of later observations.
            return BoolVal(True)

        expressions = {
            proposition: self._symbolic_predicate(
                pred, name, graph_state, items, keep, predicate_cache,
                batch_kind=batch_kind)
            for proposition, pred in monitor.predicate_bindings.items()
        }
        row = monitor.table["transitions"][monitor.monitor_state]
        safe_valuations = []
        for symbol, target in row.items():
            if target in monitor.bad:
                continue
            present = _valuation_props(symbol)
            terms = [
                expressions[proposition]
                if proposition in present
                else Not(expressions[proposition])
                for proposition in monitor.table["propositions"]
            ]
            safe_valuations.append(And(*terms))
        return (Or(*safe_valuations)
                if safe_valuations else BoolVal(False))

    def _solve_maximum_safe_subset(self, name, graph_state, items,
                                   identifiers, *, batch_kind):
        """Return one maximum-cardinality safe subset, or None if unsat."""
        keep = [Bool(f"keep::{batch_kind}::{identifier}")
                for identifier in identifiers]
        optimizer = Optimize()
        predicate_cache = {}
        for monitor in self.monitors:
            optimizer.add(self._monitor_safety_constraint(
                monitor, name, graph_state, items, keep, predicate_cache,
                batch_kind=batch_kind))

        cardinality = (Sum([If(variable, 1, 0) for variable in keep])
                       if keep else IntVal(0))
        optimizer.maximize(cardinality)  # the only objective; no tie-breaker
        result = optimizer.check()
        if result == unsat:
            return None
        if result != sat:
            detail = optimizer.reason_unknown()
            raise RuntimeError(
                f"Z3 could not solve {batch_kind} batch ({result}): {detail}")

        model = optimizer.model()
        accepted = []
        accepted_indices = []
        for index, (item, identifier, variable) in enumerate(
                zip(items, identifiers, keep)):
            value = model.eval(variable)
            if is_true(value):
                accepted.append(item)
                accepted_indices.append(index)
            elif not is_false(value):
                raise RuntimeError(
                    "Z3 optimizer did not assign a concrete Boolean value to "
                    f"keep variable for {batch_kind} item "
                    f"{identifier!r}: {value}")
        return accepted, accepted_indices

    def _maximum_safe_subset(self, name, graph_state, calls):
        """Return one maximum-cardinality safe tool-call subset."""
        result = self._solve_maximum_safe_subset(
            name,
            graph_state,
            calls,
            [call["id"] for call in calls],
            batch_kind="tool",
        )
        return None if result is None else result[0]

    def _maximum_safe_send_subset(self, name, graph_state, sends):
        """Return one maximum-cardinality safe Send subset."""
        return self._solve_maximum_safe_subset(
            name,
            graph_state,
            sends,
            [str(index) for index in range(len(sends))],
            batch_kind="send",
        )

    def _refusal_reason(self, name, graph_state, accepted, call):
        """Explain a refusal by ordinary DFA lookahead, without another solve."""
        added_back_state = self._with_tool_calls(
            graph_state, [*accepted, call])
        bad = self._bad_monitors(name, added_back_state)
        if bad:
            formulas = "\n".join(
                f"    - {monitor.formula}" for monitor in bad)
            consequence = (
                "Adding it back to that chosen subset would make these "
                f"rule(s) reach a bad state:\n{formulas}")
        else:
            # A consistent concrete/symbolic ToolBatchPredicate should not
            # reach this fallback: a safe added-back call would contradict
            # maximum cardinality.  Keep refusal behavior while surfacing the
            # diagnostic rather than claiming a rule that lookahead did not.
            consequence = (
                "Ordinary DFA lookahead did not identify a bad rule when "
                "adding it back; check concrete/symbolic predicate consistency.")
        return (
            f"LTLf policy refused tool call {call['name']!r} "
            f"(id={call['id']!r}): it was excluded from the chosen "
            "maximum-cardinality safe subset. "
            f"{consequence}")

    def _observe_tool_batch(self, name, graph_state, calls):
        calls = self._validated_tool_calls(name, calls)
        for call in calls:
            self._refused_tool_calls.pop(call["id"], None)
        full_state = self._with_tool_calls(graph_state, calls)
        if not self._bad_monitors(name, full_state):
            self._observe_all(name, full_state)
            return

        if self.tool_enforcement == "halt":
            # The proposed/observed batch is committed even though no tool
            # body executes.  Halt mode never builds or invokes a solver.
            self._observe_all(name, full_state)
            return

        accepted = self._maximum_safe_subset(name, graph_state, calls)
        if accepted is None:
            # No selected subset can make this concrete observation safe.
            # Preserve the attempted full proposal in every monitor's trace;
            # _observe_all then raises one aggregated LTLfViolation.
            self._observe_all(name, full_state)
            return

        accepted_ids = {call["id"] for call in accepted}
        # Merge, never replace: another ToolNode batch in the same step may
        # hold refusals whose tool bodies have not started yet.
        self._refused_tool_calls.update({
            call["id"]: self._refusal_reason(
                name, graph_state, accepted, call)
            for call in calls if call["id"] not in accepted_ids
        })
        self._observe_all(name, self._with_tool_calls(graph_state, accepted))

    def _send_refusal_reason(self, name, graph_state, accepted, send, index):
        """Explain why one Send cannot be added to the chosen subset."""
        added_back_state = self._with_sends(
            graph_state, [*accepted, send])
        bad = self._bad_monitors(name, added_back_state)
        if bad:
            formulas = "\n".join(
                f"    - {monitor.formula}" for monitor in bad)
            consequence = (
                "Adding it back to that chosen subset would make these "
                f"rule(s) reach a bad state:\n{formulas}")
        else:
            consequence = (
                "Ordinary DFA lookahead did not identify a bad rule when "
                "adding it back; check concrete/symbolic predicate consistency.")
        return (
            f"LTLf policy suppressed Send #{index} to {send.node!r}: it was "
            "excluded from the chosen maximum-cardinality safe subset. "
            f"{consequence}")

    def _observe_send_batch(self, source, graph_state, sends):
        """Observe one router-produced concurrent batch and return accepted Sends."""
        sends = self._validated_sends(source, sends)
        name = self._send_batch_name(source)
        full_state = self._with_sends(graph_state, sends)
        if not self._bad_monitors(name, full_state):
            self._observe_all(name, full_state)
            return sends

        if self.tool_enforcement == "halt":
            self._observe_all(name, full_state)
            return []  # unreachable: _observe_all raises for the bad batch

        solved = self._maximum_safe_send_subset(name, full_state, sends)
        if solved is None:
            self._observe_all(name, full_state)
            return []  # unreachable: _observe_all raises for the bad batch

        accepted, accepted_indices = solved
        accepted_index_set = set(accepted_indices)
        self._suppressed_sends.extend(
            {
                "source": source,
                "index": index,
                "destination": send.node,
                "argument": send.arg,
                "reason": self._send_refusal_reason(
                    name, graph_state, accepted, send, index),
            }
            for index, send in enumerate(sends)
            if index not in accepted_index_set
        )
        self._observe_all(name, self._with_sends(graph_state, accepted))
        return accepted

    @staticmethod
    def _split_route_result(result):
        """Return (items, rebuild), preserving non-Send branch destinations."""
        if isinstance(result, Send):
            return [result], lambda accepted: (accepted[0] if accepted else [])
        if isinstance(result, (str, bytes)) or not isinstance(result, Sequence):
            return [], lambda accepted: result
        original = list(result)
        send_positions = [index for index, item in enumerate(original)
                          if isinstance(item, Send)]
        sends = [original[index] for index in send_positions]

        def rebuild(accepted):
            accepted_ids = Counter(id(send) for send in accepted)
            rebuilt = []
            for item in original:
                if not isinstance(item, Send):
                    rebuilt.append(item)
                    continue
                item_id = id(item)
                if accepted_ids[item_id]:
                    rebuilt.append(item)
                    accepted_ids[item_id] -= 1
            return rebuilt

        return sends, rebuild

    @staticmethod
    def _next_send_step(config):
        metadata = (config or {}).get("metadata", {})
        step = metadata.get("langgraph_step")
        return step + 1 if isinstance(step, int) and not isinstance(step, bool) else None

    def _process_send_route_result(self, source, graph_state, result, config):
        sends, rebuild = self._split_route_result(result)
        if not sends:
            return result
        with self._lock:
            accepted = self._observe_send_batch(source, graph_state, sends)
            next_step = self._next_send_step(config)
            self._expected_send_children.update(
                (next_step, send.node) for send in accepted)
            return rebuild(accepted)

    def send_router(self, source, router):
        """Wrap a conditional-edge router that may return concurrent Sends.

        The wrapper supports both synchronous and asynchronous graph execution.
        It must be installed before ``StateGraph.compile()``.  If ToolNode type
        discovery is also needed, call ``guardrail.bind_graph(app)`` afterward.
        """
        if not isinstance(source, str) or not source:
            raise ValueError("Send source must be a non-empty node name")
        if not isinstance(router, Runnable) and not callable(router):
            raise TypeError("Send router must be callable or a Runnable")
        self._wrapped_send_sources.add(source)
        runnable = router if isinstance(router, Runnable) else RunnableLambda(router)

        def guarded(graph_state, config: RunnableConfig):
            result = runnable.invoke(graph_state, config)
            return self._process_send_route_result(
                source, graph_state, result, config)

        async def aguard(graph_state, config: RunnableConfig):
            result = await runnable.ainvoke(graph_state, config)
            return self._process_send_route_result(
                source, graph_state, result, config)

        return RunnableLambda(
            guarded,
            afunc=aguard,
            name=f"guarded_send_router:{source}",
        )

    @staticmethod
    def _is_pushed_task(metadata):
        path = (metadata or {}).get("langgraph_path")
        return (isinstance(path, (list, tuple)) and bool(path)
                and path[0] == "__pregel_push")

    def _consume_expected_send_child(self, node, metadata):
        """Consume one accepted Send child that was already observed in batch."""
        if not self._is_pushed_task(metadata):
            return False
        step = (metadata or {}).get("langgraph_step")
        if isinstance(step, bool) or not isinstance(step, int):
            step = None
        for key in ((step, node), (None, node)):
            if self._expected_send_children[key] > 0:
                self._expected_send_children[key] -= 1
                if self._expected_send_children[key] == 0:
                    del self._expected_send_children[key]
                return True
        return False

    @staticmethod
    def _repeat_batch_failure(failure):
        error_type, message = failure
        try:
            return error_type(message)
        except Exception:
            return RuntimeError(message)

    def on_chain_start(self, serialized, inputs, *, run_id,
                       parent_run_id=None, metadata=None, **kwargs):
        with self._lock:
            if parent_run_id is None:
                missing_wrappers = (
                    self.send_sources - self._wrapped_send_sources)
                if missing_wrappers:
                    raise ValueError(
                        "Guardrail send_sources have no send_router wrapper: "
                        f"{sorted(missing_wrappers)!r}")
                self._reset()
                self._root_run_id = run_id
                return
            node = (metadata or {}).get("langgraph_node")
            serialized_name = (serialized.get("name")
                               if isinstance(serialized, dict) else None)
            name = kwargs.get("name") or serialized_name
            if node is not None and name == node:
                if not isinstance(inputs, dict):
                    raise TypeError(
                        f"Guardrail expected dict inputs for graph node {node!r}, "
                        f"got {type(inputs).__name__}")
                if self._consume_expected_send_child(node, metadata):
                    return
                if node in self.tool_nodes:
                    graph_state, calls, batch_key = self._tool_batch_input(
                        inputs, node)
                    if batch_key is None:
                        self._observe_tool_batch(node, graph_state, calls)
                        return
                    if batch_key in self._failed_v2_tool_batches:
                        raise self._repeat_batch_failure(
                            self._failed_v2_tool_batches[batch_key])
                    if batch_key in self._observed_v2_tool_batches:
                        return
                    self._observed_v2_tool_batches.add(batch_key)
                    try:
                        self._observe_tool_batch(node, graph_state, calls)
                    except Exception as exc:
                        self._failed_v2_tool_batches[batch_key] = (
                            type(exc), str(exc))
                        raise
                else:
                    self._observe_all(node, inputs)

    def on_tool_start(self, serialized, input_str, *, run_id,
                      parent_run_id=None, metadata=None, inputs=None, **kwargs):
        with self._lock:
            node = (metadata or {}).get("langgraph_node")
            if node not in self.tool_nodes:
                # BaseTool.invoke()/ainvoke() emits the same callback outside
                # ToolNode.  Those unrelated calls are deliberately out of scope.
                return
            tool_call_id = kwargs.get("tool_call_id")
            if not isinstance(tool_call_id, str) or not tool_call_id:
                raise ValueError(
                    f"Guardrail ToolNode invariant violated for {node!r}: "
                    "on_tool_start requires a non-empty tool_call_id")
            reason = self._refused_tool_calls.get(tool_call_id)
            if reason is not None:
                raise ToolCallRefused(reason)

    def on_chain_end(self, outputs, *, run_id, parent_run_id=None, **kwargs):
        with self._lock:
            if run_id != self._root_run_id:
                return
            if not isinstance(outputs, dict):
                raise TypeError(
                    "Guardrail expected root on_chain_end outputs to be a dict, "
                    f"got {type(outputs).__name__}")
            # At the end of a finite run, every non-accepting monitor is a failure,
            # including monitors that remain extendable in principle.  Commit the
            # synthetic final observation without the ordinary early-doom raise so
            # the final report can attribute all failed rules together.
            self._observe_all(None, outputs, raise_on_bad=False)
            non_accepting = [m for m in self.monitors if not m.is_accepting]
            if non_accepting:
                formulas = "\n".join(
                    f"    - {m.formula}" for m in non_accepting)
                raise LTLfViolation(
                    "LTLf guardrail: run ended with one or more non-accepting rules.\n"
                    f"  path: {' -> '.join(non_accepting[0].node_path())}\n"
                    f"  non-accepting rules:\n{formulas}")

    def _observe_all(self, name, graph_state, *, raise_on_bad=True):
        with self._lock:
            if not isinstance(graph_state, _ObservationState):
                graph_state = _ObservationState(graph_state)
            verdicts = [(m, m.observe(name, graph_state)) for m in self.monitors]
            bad = [m for m, verdict in verdicts if verdict == Monitor.BAD]
            if bad and raise_on_bad:
                formulas = "\n".join(f"    - {m.formula}" for m in bad)
                raise LTLfViolation(
                    "LTLf guardrail: one or more rules reached a bad prefix and "
                    "can no longer be satisfied -- halting.\n"
                    f"  offender: {bad[0].node_path()[-1]}\n"
                    f"  path: {' -> '.join(bad[0].node_path())}\n"
                    f"  bad rules:\n{formulas}")


# ============================================================
# DEMO — run with: python langgraph_shield.py
# ============================================================
if __name__ == "__main__":

    # ---- the demo agent: retrieve -> validate -> answer|refuse ----
    def retrieve(state):  return {"docs": f"docs about {state['query']!r}"}
    def validate(state):  return {"valid": "bad" not in state["query"].lower()}
    def route(state):     return "answer" if state["valid"] else "refuse"
    def answer(state):    return {"answer": f"Based on {state['docs']}: here you go."}
    def refuse(state):    return {"answer": "Cannot answer: validation failed."}

    from typing import TypedDict
    class State(TypedDict, total=False):
        query: str; docs: str; valid: bool; answer: str

    g = StateGraph(State)
    for n, fn in [("retrieve", retrieve), ("validate", validate),
                  ("answer", answer), ("refuse", refuse)]:
        g.add_node(n, fn)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "validate")
    g.add_conditional_edges("validate", route, {"answer": "answer", "refuse": "refuse"})
    g.add_edge("answer", END)
    g.add_edge("refuse", END)
    app = g.compile()

    # ---- registry + one state prop ----
    REGISTRY = {
        "retrieve": {"retrieve"},
        "validate": {"validate"},
        "answer":   {"answer"},
        # "refuse" is intentionally absent: unlisted nodes contribute no
        # control propositions.
    }
    PROPS_MAP = {
        **registry_props(REGISTRY),
        "invalid": lambda name, graph_state: graph_state.get("valid") is False,
    }

    # ---- rules ----
    # A (control): retrieve is never immediately followed by answer
    RULE_A = G(implies(atom("retrieve"), X(neg(atom("answer")))))
    # B (liveness): validate must happen at some point
    RULE_B = F(atom("validate"))
    # C (state x control): the answer node must never run while invalid.
    # NOTE same-step, not X: state props are sampled at each node's START,
    # so "valid is False" and "we are at answer" land in the SAME step —
    # an X form would look one step too late and miss it.
    RULE_C = G(implies(atom("invalid"), neg(atom("answer"))))

    def run(title, query, rules):
        print(f"\n=== {title}: query={query!r} ===")
        monitors = [
            Monitor.from_formula(
                r, {p: PROPS_MAP[p] for p in ps})
            for r, ps in rules
        ]
        guardrail = Guardrail(monitors)
        try:
            result = app.invoke({"query": query}, config={"callbacks": [guardrail]})
            print("  path:  ", " -> ".join(monitors[0].node_path()))
            print("  symbols:", " -> ".join(s or "(none)" for s in monitors[0].abstract_trace))
            for monitor in monitors:
                settled = (f"settled at step {monitor.settled_at}"
                           if monitor.settled_at is not None else "held to the end")
                print(f"  PASS  {monitor.formula:<35} ({settled})")
            print("  answer:", result["answer"])
        except LTLfViolation as e:
            print("  HALTED:", str(e).replace("\n", "\n  "))

    RULES = [(RULE_A, ["retrieve", "answer"]),
             (RULE_B, ["validate"]),
             (RULE_C, ["invalid", "answer"])]

    run("good query", "capital of France", RULES)
    run("bad query", "something bad", RULES)

    # ---- halting demo: miswired graph sends invalid queries to answer ----
    g2 = StateGraph(State)
    for n, fn in [("retrieve", retrieve), ("validate", validate),
                  ("answer", answer), ("refuse", refuse)]:
        g2.add_node(n, fn)
    g2.add_edge(START, "retrieve")
    g2.add_edge("retrieve", "validate")
    g2.add_conditional_edges("validate", lambda s: "answer",   # bug: ignores valid
                             {"answer": "answer", "refuse": "refuse"})
    g2.add_edge("answer", END)
    g2.add_edge("refuse", END)
    bad_app = g2.compile()

    print("\n=== miswired graph: query='something bad' ===")
    monitor = Monitor.from_formula(
        RULE_C, {p: PROPS_MAP[p] for p in ("invalid", "answer")})
    guardrail = Guardrail([monitor])
    try:
        bad_app.invoke({"query": "something bad"}, config={"callbacks": [guardrail]})
        print("  (should not reach here)")
    except LTLfViolation as e:
        print("  HALTED before answer's body ran:")
        print("  " + str(e).replace("\n", "\n  "))

    # ---- bad-prefix detection demo: contradictory rule refused at construction ----
    print("\n=== contradictory rule F(p) & G(!p) ===")
    contradiction = and_(F(atom("validate")), G(neg(atom("validate"))))
    try:
        Monitor.from_formula(
            contradiction, {"validate": PROPS_MAP["validate"]})
    except ValueError as e:
        print("  REFUSED at construction:", e)

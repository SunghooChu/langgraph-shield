"""Property tests: the compiled rule tables against a naive LTLf evaluator.

The engine compiles each rule into a state table and classifies every state
as accepting, bad or good.  Everything else trusts that table.  These tests
check it against ``holds`` below, a direct transcription of the textbook
LTLf semantics that shares no code with the engine.

For a few hundred rules over two propositions, on every run of up to
``MAX_STEPS`` steps:

* acceptance:  the table accepts a run  <=>  ``holds`` says the rule is true;
* bad:   a state is bad   <=>  no continuation of the run satisfies the rule;
* good:  a state is good  <=>  every continuation of the run satisfies it;
* ``neg`` is real negation;
* ``Monitor`` reports the same verdicts as the table.

"Every continuation" is checked up to ``MAX_STEPS`` steps in total.  If that
bound were too small for some rule, a test would fail, not pass: a state the
engine calls "not bad" would have no satisfying run within the bound.

A few rules never finish compiling (see ``RUNAWAY`` below).  They are left
out of the comparisons and reported by an expected-failure test.
"""
import itertools
import json
import random
from functools import lru_cache

import pytest

from langgraph_shield import (
    FALSE, TRUE, F, G, Monitor, R, U, WX, X, _prog, and_, atom, build_table,
    implies, neg, or_, show)

# ---------------------------------------------------------------------------
# Runs.  A run is a string with one letter per step; the letter says which
# propositions are true at that step.
# ---------------------------------------------------------------------------
PROPS = ("p", "q")
LETTERS = {
    "-": frozenset(),
    "p": frozenset({"p"}),
    "q": frozenset({"q"}),
    "b": frozenset({"p", "q"}),   # both
}
MAX_STEPS = 5
RUNS = ["".join(letters)
        for length in range(1, MAX_STEPS + 1)
        for letters in itertools.product(LETTERS, repeat=length)]
PREFIXES = [run for run in RUNS if len(run) <= 2]
CONTINUATIONS = {
    prefix: frozenset(run for run in RUNS if run.startswith(prefix))
    for prefix in PREFIXES
}


# ---------------------------------------------------------------------------
# The reference: textbook LTLf on a finite, non-empty run.
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def holds(formula, run):
    """Is ``formula`` true at the first step of ``run``?

    ``run[j:]`` is the run as seen from step ``j``, so "at some later step"
    and "at every later step" are plain loops over ``later``.
    """
    kind = formula[0]
    later = [run[j:] for j in range(len(run))]
    if kind == "true":
        return True
    if kind == "false":
        return False
    if kind == "atom":
        return formula[1] in LETTERS[run[0]]
    if kind == "not":
        return not holds(formula[1], run)
    if kind == "and":
        return holds(formula[1], run) and holds(formula[2], run)
    if kind == "or":
        return holds(formula[1], run) or holds(formula[2], run)
    if kind == "implies":
        return (not holds(formula[1], run)) or holds(formula[2], run)
    if kind == "next":         # X: there is a next step, and it satisfies f
        return len(run) > 1 and holds(formula[1], run[1:])
    if kind == "weak_next":    # WX: if there is a next step, it satisfies f
        return len(run) == 1 or holds(formula[1], run[1:])
    if kind == "always":       # G: f at every step from here on
        return all(holds(formula[1], rest) for rest in later)
    if kind == "eventually":   # F: f at some step from here on
        return any(holds(formula[1], rest) for rest in later)
    if kind == "until":        # f U g: g at some step, f at every step before
        return any(
            holds(formula[2], later[j])
            and all(holds(formula[1], later[k]) for k in range(j))
            for j in range(len(later)))
    if kind == "release":      # f R g: g at every step, unless f came earlier
        return all(
            holds(formula[2], later[j])
            or any(holds(formula[1], later[k]) for k in range(j))
            for j in range(len(later)))
    raise ValueError(f"unknown formula kind {kind!r}")


# ---------------------------------------------------------------------------
# The rules under test.
# ---------------------------------------------------------------------------
P, Q = atom("p"), atom("q")
LEAVES = [P, Q, neg(P), neg(Q)]
UNARY = [X, WX, G, F]
BINARY = [and_, or_, implies, U, R]


def random_formula(rng, depth):
    roll = rng.random()
    if depth == 0 or roll < 0.15:
        return rng.choice(LEAVES + [TRUE, FALSE] if roll < 0.02 else LEAVES)
    if roll < 0.55:
        return rng.choice(UNARY)(random_formula(rng, depth - 1))
    return rng.choice(BINARY)(
        random_formula(rng, depth - 1), random_formula(rng, depth - 1))


def base_formulas():
    one_level = (
        [op(leaf) for op in UNARY for leaf in LEAVES]
        + [op(a, b) for op in BINARY for a in LEAVES for b in LEAVES])
    patterns = [
        G(implies(P, X(Q))),                 # p is always followed by q
        G(implies(P, WX(Q))),
        G(implies(P, F(Q))),                 # every p gets a q
        G(implies(P, WX(G(neg(Q))))),        # after p, never q
        G(implies(P, WX(G(neg(P))))),        # p at most once
        U(neg(P), Q),                        # no p before q
        F(and_(P, X(Q))),
        F(and_(P, F(Q))),
        G(F(P)),
        F(G(P)),
        X(X(P)),
        WX(WX(P)),
        X(G(P)),
        X(WX(P)),
        WX(X(P)),
        U(P, U(Q, P)),
        R(P, R(Q, P)),
        U(G(P), F(Q)),
        and_(F(P), G(neg(P))),               # contradiction
        or_(G(P), F(neg(P))),                # tautology
        and_(U(P, Q), G(neg(Q))),            # contradiction
        G(and_(P, neg(P))),
        F(or_(P, neg(P))),
    ]
    rng = random.Random(20261221)
    sampled = [random_formula(rng, 3) for _ in range(150)]
    return list(dict.fromkeys(one_level + patterns + sampled))


BASE = base_formulas()
FORMULAS = list(dict.fromkeys(BASE + [neg(formula) for formula in BASE]))


def reference_runs(formula):
    """Every run in RUNS that satisfies ``formula``, by the reference."""
    satisfied = frozenset(run for run in RUNS if holds(formula, run))
    holds.cache_clear()   # keep memory flat across a few hundred rules
    return satisfied


SATISFIED = {formula: reference_runs(formula) for formula in FORMULAS}


def size(formula):
    return 1 + sum(size(part) for part in formula[1:] if isinstance(part, tuple))


def compiles(formula, max_states=60, max_size=150):
    """Does progression from ``formula`` reach a fixed point?

    ``build_table`` explores the same states with no limit, so a rule that
    fails this check would never finish compiling.  Rules that do compile
    need at most a handful of states.
    """
    steps = [{name: True for name in letters} for letters in LETTERS.values()]
    seen, todo = {formula}, [formula]
    while todo:
        state = todo.pop()
        for step in steps:
            target = _prog(state, step)
            if target not in seen:
                if len(seen) >= max_states or size(target) > max_size:
                    return False
                seen.add(target)
                todo.append(target)
    return True


RUNAWAY = [formula for formula in FORMULAS if not compiles(formula)]


class Compiled:
    """One rule's table, plus the state it reaches after every run."""

    def __init__(self, formula):
        self.formula = formula
        self.satisfied = SATISFIED[formula]
        self.table = build_table(formula, PROPS)
        self.bad = set(self.table["bad"])
        self.good = set(self.table["good"])
        self.accepting = set(self.table["accepting"])
        transitions = self.table["transitions"]
        initial = self.table["initial"]
        # Symbols are JSON arrays of the propositions that are true.
        symbol = {frozenset(json.loads(text)): text for text in transitions[initial]}
        self.state = {"": initial}
        for run in RUNS:  # RUNS is ordered by length, so the prefix is known
            self.state[run] = transitions[
                self.state[run[:-1]]][symbol[LETTERS[run[-1]]]]


COMPILED = [Compiled(formula) for formula in FORMULAS
            if formula not in RUNAWAY]


def report(mismatches):
    return "\n".join(mismatches[:8]) + f"\n({len(mismatches)} mismatches)"


# ---------------------------------------------------------------------------
# The properties.
# ---------------------------------------------------------------------------
def test_the_rule_set_is_varied():
    # Guards against the properties passing on a trivial rule set.
    assert len(COMPILED) > 300
    satisfied = [bool(c.satisfied) for c in COMPILED]
    violated = [len(c.satisfied) < len(RUNS) for c in COMPILED]
    assert sum(s and v for s, v in zip(satisfied, violated)) > 200
    assert satisfied.count(False) > 3      # some contradictions
    assert violated.count(False) > 3       # some tautologies


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "progression of some rules with a temporal operator on both sides of U "
    "or R nests ever deeper, because and/or simplification has no "
    "absorption step; build_table does not terminate on them"))
def test_every_rule_compiles_to_a_finite_table():
    assert not RUNAWAY, report([show(formula) for formula in RUNAWAY])


def test_acceptance_matches_the_reference():
    mismatches = [
        f"{show(c.formula)}  run={run!r}  reference={run in c.satisfied}"
        for c in COMPILED for run in RUNS
        if (c.state[run] in c.accepting) != (run in c.satisfied)
    ]
    assert not mismatches, report(mismatches)


def test_bad_means_no_continuation_can_satisfy_the_rule():
    mismatches = []
    for c in COMPILED:
        for prefix in PREFIXES:
            hopeless = c.satisfied.isdisjoint(CONTINUATIONS[prefix])
            if (c.state[prefix] in c.bad) != hopeless:
                mismatches.append(
                    f"{show(c.formula)}  prefix={prefix!r}  "
                    f"reference says hopeless={hopeless}")
    assert not mismatches, report(mismatches)


def test_good_means_no_continuation_can_break_the_rule():
    mismatches = []
    for c in COMPILED:
        for prefix in PREFIXES:
            settled = CONTINUATIONS[prefix] <= c.satisfied
            if (c.state[prefix] in c.good) != settled:
                mismatches.append(
                    f"{show(c.formula)}  prefix={prefix!r}  "
                    f"reference says settled={settled}")
    assert not mismatches, report(mismatches)


def test_neg_is_real_negation():
    # Uses the reference only, so it covers the runaway rules too.
    mismatches = [
        f"{show(formula)}  run={run!r}"
        for formula in BASE for run in RUNS
        if (run in SATISFIED[neg(formula)]) == (run in SATISFIED[formula])
    ]
    assert not mismatches, report(mismatches)


def test_an_unsatisfiable_rule_is_refused_when_its_monitor_is_built():
    bindings = {name: (lambda step, state, name=name: state[name])
                for name in PROPS}
    for c in COMPILED:
        satisfiable = bool(c.satisfied)
        try:
            Monitor.from_formula(c.formula, bindings)
            refused = False
        except ValueError:
            refused = True
        if refused:
            assert not satisfiable, show(c.formula)
        else:
            # Built: some run satisfies it, or only the empty run does.
            assert satisfiable or c.table["initial"] in c.accepting, (
                show(c.formula))


def test_monitor_reports_the_same_verdicts_as_the_reference():
    bindings = {name: (lambda step, state, name=name: state[name])
                for name in PROPS}
    mismatches = []
    for c in COMPILED:
        try:
            monitor = Monitor.from_formula(c.formula, bindings)
        except ValueError:
            continue  # refused; covered by the test above
        for run in PREFIXES:
            monitor.reset()
            for end in range(1, len(run) + 1):
                prefix = run[:end]
                letter = LETTERS[prefix[-1]]
                state = {name: name in letter for name in PROPS}
                looked_ahead = monitor.target("step", state)
                verdict = monitor.observe("step", state)
                continuations = CONTINUATIONS[prefix]
                expected = (
                    Monitor.BAD if c.satisfied.isdisjoint(continuations)
                    else Monitor.GOOD if continuations <= c.satisfied
                    else Monitor.ACTIVE)
                problems = []
                if verdict != expected:
                    problems.append(f"verdict {verdict}, expected {expected}")
                if monitor.is_accepting != (prefix in c.satisfied):
                    problems.append("is_accepting differs")
                if looked_ahead != monitor.monitor_state:
                    problems.append("target() differs from observe()")
                if problems:
                    mismatches.append(
                        f"{show(c.formula)}  prefix={prefix!r}  "
                        + "; ".join(problems))
                if verdict == Monitor.BAD:
                    break  # a real run halts here
    assert not mismatches, report(mismatches)

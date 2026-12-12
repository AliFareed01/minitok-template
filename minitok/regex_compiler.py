"""Part A2 — Regular-expression compiler: regex -> NFA (Thompson's construction).

Grammar you must support (see spec.py for the surface syntax):

    union   := concat ('|' concat)*
    concat  := star+
    star    := atom '*'*
    atom    := LITERAL | CLASS | '(' union ')'
    CLASS   := '<letter>' | '<digit>'
    LITERAL := any non-operator char | backslash followed by any char
               (operators: | * ( ) and backslash; see spec.py for '<')

Design guidance:
  - Parse to an AST (or postfix) with correct precedence (* > concat > |).
  - Compile each AST node to an NFA fragment following Sipser's inductive
    construction (§1.3): one start state, one accept state per fragment.
  - Remember: postfix '*' in THIS spec means "one or more" (a+), so
    `a*` compiles as concat(a, closure(a)). Empty matches must be impossible.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

from .automata import EPS, NFA

CLASSES = {"letter": string.ascii_letters, "digit": string.digits}


class RegexSyntaxError(ValueError):
    """Raised for malformed regular expressions."""


@dataclass
class _Node:
    """Suggested AST node. You may use your own representation."""

    kind: str  # 'literal' | 'class' | 'union' | 'concat' | 'plus'
    value: str = ""
    children: list["_Node"] | None = None


def parse(regex: str) -> _Node:
    """Parse a regex string into an AST. Raise RegexSyntaxError on bad input."""
    if regex == "":
        raise RegexSyntaxError("empty regex")

    pos = 0  # where we are in the regex

    def peek():
        return regex[pos] if pos < len(regex) else None

    def union():
        nonlocal pos
        options = [concat()]
        while peek() == "|":
            pos += 1
            options.append(concat())
        return options[0] if len(options) == 1 else _Node("union", children=options)

    def concat():
        parts = []
        while peek() is not None and peek() not in "|)":
            parts.append(star())
        if not parts:
            raise RegexSyntaxError(f"missing expression at position {pos}")
        return parts[0] if len(parts) == 1 else _Node("concat", children=parts)

    def star():
        nonlocal pos
        node = atom()
        while peek() == "*":
            pos += 1
            if node.kind != "plus":  # a** is the same as a*
                node = _Node("plus", children=[node])
        return node

    def atom():
        nonlocal pos
        start = pos
        c = peek()

        if c == "*":
            raise RegexSyntaxError(f"'*' at position {start} has nothing to repeat")

        if c == "(":
            pos += 1
            inside = union()
            if peek() != ")":
                raise RegexSyntaxError(f"unbalanced '(' at position {start}")
            pos += 1
            return inside

        if c == "\\":
            if start + 1 >= len(regex):
                raise RegexSyntaxError(f"dangling escape at position {start}")
            pos += 2
            return _Node("literal", regex[start + 1])

        if c == "<":
            # <name> is a class only when name is letters; otherwise '<' is a literal
            end = regex.find(">", start)
            name = regex[start + 1:end]
            if end != -1 and name.isascii() and name.isalpha():
                if name not in CLASSES:
                    raise RegexSyntaxError(f"unknown class <{name}> at position {start}")
                pos = end + 1
                return _Node("class", name)

        pos += 1
        return _Node("literal", c)

    tree = union()
    if peek() == ")":
        raise RegexSyntaxError(f"unbalanced ')' at position {pos}")
    return tree


def compile_regex(regex: str) -> NFA:
    """Compile a regex string to an NFA (see automata.NFA for the model).

    The returned NFA must accept exactly the (non-empty) language of the
    regex, have exactly one start state and one accept state, and use
    epsilon transitions as needed (automata.EPS).
    """
    transitions = {}

    def new_state():
        state = len(transitions)
        transitions[state] = {}
        return state

    def edge(a, symbol, b):
        transitions[a].setdefault(symbol, set()).add(b)

    def closure(node):
        """Sipser's star (zero or more): new start/accept around the fragment."""
        start, accept = new_state(), new_state()
        inner_start, inner_accept = build(node)
        edge(start, EPS, inner_start)
        edge(start, EPS, accept)               # zero times
        edge(inner_accept, EPS, inner_start)   # again
        edge(inner_accept, EPS, accept)
        return start, accept

    def build(node):
        """Return (start, accept) of a new fragment for this node."""
        if node.kind in ("literal", "class"):
            start, accept = new_state(), new_state()
            for c in (node.value if node.kind == "literal" else CLASSES[node.value]):
                edge(start, c, accept)
            return start, accept

        if node.kind == "concat":
            pieces = [build(child) for child in node.children]
            for i in range(len(pieces) - 1):
                edge(pieces[i][1], EPS, pieces[i + 1][0])
            return pieces[0][0], pieces[-1][1]

        if node.kind == "union":
            start = new_state()
            pieces = [build(child) for child in node.children]
            accept = new_state()
            for piece_start, piece_accept in pieces:
                edge(start, EPS, piece_start)
                edge(piece_accept, EPS, accept)
            return start, accept

        # "plus": a* (one or more) = concat(a, closure(a))
        first_start, first_accept = build(node.children[0])
        rest_start, rest_accept = closure(node.children[0])
        edge(first_accept, EPS, rest_start)
        return first_start, rest_accept

    start, accept = build(parse(regex))
    alphabet = {s for row in transitions.values() for s in row if s != EPS}
    return NFA(states=set(transitions), alphabet=alphabet, transitions=transitions,
               start=start, accepts={accept})

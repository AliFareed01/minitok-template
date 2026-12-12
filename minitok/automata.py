"""Parts A3/A4 — Finite automata models, determinization, and the scanner.

Data model (plain Python, no external deps):

  - An NFA is a set of states with transitions
        nfa.transitions[state][symbol] -> set of states
    symbol is a single character, or EPS (epsilon).
  - A DFA has a total transition function
        dfa.transitions[state][symbol] -> state
  - Accepting states of a tokenizer DFA are *labeled* with the token-class
    name they recognize (dfa.accepts[state] == "IDENT"), because one DFA
    serves the whole token specification.

The scanner performs MAXIMAL MUNCH (longest match wins) with PRIORITY
tie-breaking: among equally-long matches at the same position, the token
class declared earliest in the spec wins.

Dead state choice: transitions to the dead state (the empty set of NFA
states) are omitted. A missing entry in dfa.transitions[state] means
"stuck": no token can be matched from there.
"""

from __future__ import annotations

from dataclasses import dataclass, field

EPS = ""  # epsilon-transition marker


class ScanError(ValueError):
    """Raised when no token class matches at the current input position.

    `position` is the 0-based character offset of the failure."""

    def __init__(self, message: str, position: int):
        super().__init__(message)
        self.position = position


@dataclass
class NFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)  # excludes EPS
    transitions: dict[int, dict[str, set[int]]] = field(default_factory=dict)
    start: int = 0
    accepts: set[int] = field(default_factory=set)

    def simulate(self, s: str) -> bool:
        """True iff this NFA accepts string s (on-the-fly subset simulation
        with epsilon closures). Must handle epsilon cycles."""
        current = eps_closure(self, {self.start})
        for c in s:
            next_states = set()
            for state in current:
                next_states |= self.transitions.get(state, {}).get(c, set())
            current = eps_closure(self, next_states)
        return len(current & self.accepts) > 0


@dataclass
class DFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)
    transitions: dict[int, dict[str, int]] = field(default_factory=dict)
    start: int = 0
    # tokenizer DFAs label accepting states with token-class names:
    accepts: dict[int, str] = field(default_factory=dict)

    def simulate(self, s: str) -> str | None:
        """Return the accepting label for s, or None if rejected/incomplete."""
        state = self.start
        for c in s:
            state = self.transitions.get(state, {}).get(c)
            if state is None:  # dead state
                return None
        return self.accepts.get(state)


@dataclass
class Token:
    type: str
    lexeme: str
    position: int  # 0-based offset of the first character of the lexeme


def eps_closure(nfa: NFA, states: set[int]) -> set[int]:
    """Epsilon closure of a set of NFA states."""
    closure = set(states)
    stack = list(closure)
    while stack:
        state = stack.pop()
        for next_state in nfa.transitions.get(state, {}).get(EPS, set()):
            if next_state not in closure:  # visit each state once, so cycles stop
                closure.add(next_state)
                stack.append(next_state)
    return closure


def determinize(nfa: NFA, label_of: dict[int, str], priority: list[str]) -> DFA:
    """Subset construction (Sipser §1.2) producing a tokenizer DFA.

    label_of: NFA accept state -> token-class name.
    priority: token-class names from highest to lowest priority; when a
    DFA state contains several labeled NFA accept states, keep the label
    with the highest priority (this implements tie-breaking).
    Transitions must be total over `nfa.alphabet` (use a dead state -1 or
    omit transitions to it consistently and document your choice).
    """
    dfa = DFA(alphabet=set(nfa.alphabet), start=0)

    start_set = frozenset(eps_closure(nfa, {nfa.start}))
    number_of = {start_set: 0}  # set of NFA states -> DFA state number
    todo = [start_set]

    while todo:
        current = todo.pop(0)
        number = number_of[current]
        dfa.states.add(number)

        # label: the best token name among the accept states in this set
        names = [label_of[s] for s in current if s in label_of]
        if names:
            dfa.accepts[number] = min(names, key=priority.index)

        dfa.transitions[number] = {}
        for symbol in sorted(nfa.alphabet):
            moved = set()
            for state in current:
                moved |= nfa.transitions.get(state, {}).get(symbol, set())
            target = frozenset(eps_closure(nfa, moved))
            if not target:
                continue  # dead state: edge omitted
            if target not in number_of:
                number_of[target] = len(number_of)
                todo.append(target)
            dfa.transitions[number][symbol] = number_of[target]

    return dfa


def build_token_dfa(spec: "TokenSpec") -> DFA:
    """Compile every token class of the spec into one combined DFA.

    Steps: compile each class regex to an NFA (regex_compiler), union the
    NFAs with a new start state and epsilon edges, then determinize with
    per-class labels and spec-order priority.
    """
    from .regex_compiler import compile_regex  # here to avoid a circular import

    big = NFA(states={0}, transitions={0: {EPS: set()}}, start=0)
    label_of = {}
    offset = 1  # state 0 is the new start, so every part is shifted up

    for token_class in spec.tokens:
        part = compile_regex(token_class.regex)
        for state, row in part.transitions.items():
            big.transitions[state + offset] = {
                symbol: {t + offset for t in targets} for symbol, targets in row.items()}
        big.states |= {s + offset for s in part.states}
        big.alphabet |= part.alphabet
        big.transitions[0][EPS].add(part.start + offset)
        for accept in part.accepts:
            big.accepts.add(accept + offset)
            label_of[accept + offset] = token_class.name
        offset += len(part.states)

    return determinize(big, label_of, spec.names)


def scan(dfa: DFA, spec: "TokenSpec", text: str) -> list[Token]:
    """Tokenize `text` by repeated maximal munch from the DFA start state.

    At each position: walk the DFA as far as possible, remember the last
    accepting label seen and its length; emit that Token (longest match);
    if the class has skip=true, discard instead. On no match, raise
    ScanError with the failing position. Must handle end-of-input while
    inside a token (e.g. text ending in an identifier).
    """
    skip = {t.name for t in spec.tokens if t.skip}
    tokens = []
    pos = 0

    while pos < len(text):
        state = dfa.start
        last_label, last_end = None, None
        i = pos
        while i < len(text):
            state = dfa.transitions.get(state, {}).get(text[i])
            if state is None:  # stuck
                break
            i += 1
            if state in dfa.accepts:
                last_label, last_end = dfa.accepts[state], i

        if last_label is None:
            raise ScanError(f"no token matches at position {pos}", pos)

        if last_label not in skip:
            tokens.append(Token(last_label, text[pos:last_end], pos))
        pos = last_end

    return tokens

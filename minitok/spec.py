r"""Part A1 — Token specification loader and validator.

A token specification is a JSON object:

{
  "tokens": [
    {"name": "WS",    "regex": "( |\t|\n)*",        "skip": true},
    {"name": "FLOAT", "regex": "<digit>*.<digit>*", "skip": false},
    {"name": "INT",   "regex": "<digit>*",          "skip": false},
    {"name": "IDENT", "regex": "<letter>|<letter>(<letter>|<digit>|_)*", "skip": false},
    {"name": "OP",    "regex": "==|=|\\+|\\-|\\*|/|<|>", "skip": false}
  ]
}

(The examples above are JSON text: "\\*" in the JSON file is the two-character
regex \* after JSON decoding, and "\t" / "\n" are real tab / newline chars.)

Regex syntax (a small extension of Sipser §1.3):
  literals          any character that is not an operator ( | * ( ) \ ) stands
                    for itself, e.g. letters, digits, space, _ . + - / = < >
  \c                escape: a backslash followed by ANY character c is the
                    literal c (\* is a literal asterisk, \( a literal paren,
                    \+ and \- are simply + and -)
  <letter>          shorthand class: a-z A-Z
  <digit>           shorthand class: 0-9
  <name>            '<' followed by one or more letters and then '>' is a
                    shorthand class; any name other than letter/digit is an
                    error (e.g. <word>). A '<' NOT of this form (as in "<|>"
                    or "<=") is a literal '<'.
  a|b               union
  ab                concatenation
  a*                Kleene star (in this spec: ONE or more repetitions, i.e.
                    the regular operation a(a)*  — "plus" — because a token
                    must be non-empty; see README §A2)
  ( ... )           grouping
  Precedence: * > concatenation > |

`skip: true` token classes (typically whitespace/comments) are recognized
and discarded by the scanner instead of being emitted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .regex_compiler import RegexSyntaxError, compile_regex


class SpecError(ValueError):
    """Raised when a token specification is invalid."""


@dataclass
class TokenClass:
    name: str
    regex: str
    skip: bool = False


@dataclass
class TokenSpec:
    tokens: list[TokenClass] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tokens]


def load_spec(source: str | Path) -> TokenSpec:
    """Load and validate a token specification from a JSON file path or a
    JSON string.

    How to tell them apart: a `Path` object is always a file path. A `str`
    whose first non-whitespace character is '{' is JSON text; any other
    `str` is a file path. (So "{not json" is malformed JSON -> SpecError,
    and a missing file may raise OSError or SpecError.)

    Must raise SpecError (with a helpful message) for:
      - malformed JSON
      - missing/empty "tokens" list
      - duplicate token names
      - empty regex strings
      - regexes that can match the empty string (tokens must be non-empty)
      - unknown shorthand classes or unbalanced parentheses

    Returns a TokenSpec preserving the declared order (order defines
    priority for maximal-munch tie-breaking: earlier = higher priority).
    """
    if isinstance(source, str) and source.lstrip().startswith("{"):
        text = source
    else:
        try:
            text = Path(source).read_text(encoding="utf-8")
        except OSError as exc:
            raise SpecError(f"cannot read spec file {source}: {exc}") from exc

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SpecError(f"malformed JSON: {exc}") from exc

    if not isinstance(data, dict) or not isinstance(data.get("tokens"), list):
        raise SpecError('spec must be a JSON object like {"tokens": [...]}')
    if not data["tokens"]:
        raise SpecError('"tokens" is empty: define at least one token class')

    tokens: list[TokenClass] = []
    for i, entry in enumerate(data["tokens"]):
        if not isinstance(entry, dict):
            raise SpecError(f"tokens[{i}]: must be an object")
        name = entry.get("name")
        regex = entry.get("regex")
        skip = entry.get("skip", False)

        if not isinstance(name, str) or not name:
            raise SpecError(f"tokens[{i}]: missing token name")
        if name in [t.name for t in tokens]:
            raise SpecError(f"tokens[{i}]: duplicate token name {name!r}")
        if not isinstance(regex, str) or regex == "":
            raise SpecError(f"tokens[{i}] ({name}): regex is empty")
        if not isinstance(skip, bool):
            raise SpecError(f"tokens[{i}] ({name}): skip must be true or false")

        try:
            nfa = compile_regex(regex)
        except RegexSyntaxError as exc:
            raise SpecError(f"tokens[{i}] ({name}): invalid regex {regex!r}: {exc}") from exc
        if nfa.simulate(""):
            raise SpecError(f"tokens[{i}] ({name}): regex matches the empty string")

        tokens.append(TokenClass(name, regex, skip))

    return TokenSpec(tokens)

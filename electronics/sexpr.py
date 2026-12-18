# SPDX-License-Identifier: Apache-2.0
"""Minimal KiCad S-expression engine shared by the schematic and PCB tools."""

from __future__ import annotations

import re
import uuid
from typing import Any

SexprTree = list[Any]
"""A parsed or to-be-formatted S-expression node: ``[tag, atom | SexprTree, ...]``."""

_TOKEN_RE = re.compile(r'\s+|([()])|("(?:\\.|[^"\\])*")|(")|([^\s()"]+)')
_ATOM_RE = re.compile(r'[^\s()"]+|"(?:\\.|[^"\\])*"')
_LINE_WIDTH = 100


class Quoted(str):
    """A string atom that was quoted in the source, so it is re-quoted when formatted."""


def quote_str(text: str) -> str:
    """Return ``text`` as a quoted S-expression string literal."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def format_sexpr(node: SexprTree | str | int | float, depth: int = 0) -> str:
    """Serialize a tree. Plain strings are emitted verbatim: wrap values in ``quote_str``."""
    if isinstance(node, Quoted):
        return quote_str(node)
    if not isinstance(node, list):
        text = str(node)
        if not _ATOM_RE.fullmatch(text):
            raise ValueError(f"Not an S-expression atom (missing quote_str?): {text!r}")
        return text
    out, wrapped = "(", False
    for i, child in enumerate(node):
        part = format_sexpr(child, depth + 1)
        gap = " " if i else ""
        fits = "\n" not in part and len(out) + len(part) + 2 * depth < _LINE_WIDTH
        wrapped = wrapped or (i > 0 and isinstance(child, list) and not fits)
        out += ("\n" + "  " * (depth + 1) if wrapped and isinstance(child, list) else gap) + part
    return out + ("\n" + "  " * depth if wrapped else "") + ")"


def parse_sexpr(text: str) -> SexprTree:
    """Parse a single-root S-expression; quoted strings are returned unquoted as ``Quoted``."""
    stack: list[SexprTree] = [[]]
    for m in _TOKEN_RE.finditer(text):
        paren, quoted, bad_quote, atom = m.groups()
        if paren == "(":
            node: SexprTree = []
            stack[-1].append(node)
            stack.append(node)
        elif paren == ")":
            if len(stack) == 1:
                raise ValueError("Unbalanced ')' in S-expression")
            stack.pop()
        elif quoted is not None:
            stack[-1].append(Quoted(re.sub(r'\\(["\\])', r"\1", quoted[1:-1])))
        elif bad_quote is not None:
            raise ValueError("Unterminated string in S-expression")
        elif atom is not None:
            stack[-1].append(atom)
    if len(stack) != 1:
        raise ValueError("Unclosed '(' in S-expression")
    if len(stack[0]) != 1 or not isinstance(stack[0][0], list):
        raise ValueError("Expected single root S-expression")
    return stack[0][0]


def find_children(node: SexprTree, tag: str) -> list[SexprTree]:
    """Return the direct child nodes of ``node`` whose tag is ``tag``."""
    return [c for c in node if isinstance(c, list) and c and c[0] == tag]


def find_child(node: SexprTree, tag: str) -> SexprTree | None:
    """Return the first direct child node tagged ``tag``, or None."""
    return next(iter(find_children(node, tag)), None)


def det_uuid(key: str) -> str:
    """Return the stable KiCad UUID for ``key`` (unquoted)."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"bipedal_duck.kicad.{key}"))

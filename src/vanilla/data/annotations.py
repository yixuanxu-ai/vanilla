"""Annotation files: the small part of YAML they need, read strictly.

    objects:
      - class: person
        box: [120, 40, 260, 400]
      - {class: dog, box: [1, 2, 30, 40]}

Anything else is an error that names the file and line, never a silently skipped object.
"""

import json
import math
import os
import re

from ..errors import DataError


def _strip(line):
    """Without its comment (a # at the start or after a space, outside quotes)."""
    quote = None
    for i, c in enumerate(line):
        if quote:
            quote = None if c == quote else quote
        elif c in "\"'" and (i == 0 or line[i - 1] in " :[{,"):
            quote = c
        elif c == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i].rstrip()
    return line.rstrip()


def _scalar(s):
    s = s.strip()
    if len(s) > 1 and s[0] == s[-1] == '"':
        return json.loads(s)
    if len(s) > 1 and s[0] == s[-1] == "'":
        return s[1:-1].replace("''", "'")
    return s


def parse(text, name):
    """[(class, x1, y1, x2, y2)] in pixels."""
    def bad(no, why):
        return DataError(f"{name}, line {no}: {why}", "an annotation is a list of objects, each with a class and a box.",
                         "objects:\n          - class: person\n            box: [x1, y1, x2, y2]")

    def field(item, key, value, no):
        if key not in ("class", "box"):
            return                      # other notes about an object are allowed
        if key in item:
            raise bad(no, f"a second {key!r} in one object.")
        if key == "class":
            item["class"] = _scalar(value)
            if not item["class"]:
                raise bad(no, "the class is empty.")
            return
        m = re.fullmatch(r"\[(.*)\]", value.strip())
        try:
            v = [float(p) for p in m.group(1).split(",")] if m else []
        except ValueError:
            v = []
        if len(v) != 4 or not all(map(math.isfinite, v)):
            raise bad(no, f"box must be [x1, y1, x2, y2], got {value.strip()!r}.")
        if v[2] <= v[0] or v[3] <= v[1]:
            raise bad(no, f"the box {value.strip()} is empty: x2 must be above x1 and y2 above y1.")
        item["box"] = v

    items, seen, item, dash, inner = [], False, None, None, None
    for no, raw in enumerate(text.splitlines(), 1):
        line = _strip(raw)
        if "\t" in line[:len(line) - len(line.lstrip())]:
            raise bad(no, "indented with a tab; YAML uses spaces.")
        body = line.strip()
        if not body or body in ("---", "..."):
            continue
        indent = len(line) - len(line.lstrip())
        starts = body == "-" or body.startswith("- ")
        if indent == 0 and not starts:
            key, sep, value = body.partition(":")
            if not sep:
                raise bad(no, f"expected 'key: value', got {body!r}.")
            item = None
            if key.strip() != "objects":
                inner = "other"
                continue
            if seen:
                raise bad(no, "a second 'objects:'.")
            seen, inner = True, "objects"
            if value.strip() not in ("", "[]", "null", "~"):
                raise bad(no, f"objects must be a list, got {value.strip()!r}.")
            if value.strip() == "[]":
                inner = "closed"
            continue
        if inner == "other":
            continue
        if inner != "objects":
            raise bad(no, f"{body!r} is not inside 'objects:'.")
        if starts:
            if dash is None:
                dash = indent
            if indent != dash:
                raise bad(no, "this '-' is not lined up with the others.")
            item, rest = {"_line": no}, body[1:].strip()
            items.append(item)
            if rest.startswith("{") and rest.endswith("}"):
                for part in re.findall(r"""([\w ]+):\s*(\[[^\]]*\]|"(?:[^"\\]|\\.)*"|'[^']*'|[^,\[\]]*)""", rest[1:-1]):
                    field(item, part[0].strip(), part[1], no)
                item = None
                continue
            body = rest
            if not body:
                continue
        elif item is None or indent <= dash:
            raise bad(no, f"{body!r} does not belong to an object.")
        key, sep, value = body.partition(":")
        if not sep:
            raise bad(no, f"expected 'key: value', got {body!r}.")
        field(item, key.strip(), value, no)
    if not seen:
        raise bad(1, "there is no 'objects:'.")
    for it in items:
        for k in ("class", "box"):
            if k not in it:
                raise bad(it["_line"], f"this object has no {k}.")
    return [(it["class"], *it["box"]) for it in items]


def dump(objects):
    """The text of an annotation file for [(class, x1, y1, x2, y2)]."""
    if not objects:
        return "objects: []\n"
    num = lambda v: f"{v:.2f}".rstrip("0").rstrip(".")
    name = lambda c: c if re.fullmatch(r"[A-Za-z][\w ./-]*", c) and c == c.strip() else json.dumps(c)
    return "objects:\n" + "".join(f"  - class: {name(c)}\n    box: [{', '.join(map(num, b))}]\n" for c, *b in objects)


def read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return parse(f.read(), os.fspath(path))
    except UnicodeDecodeError:
        raise DataError(f"{os.fspath(path)} is not a text file.", None, "save it as UTF-8.") from None

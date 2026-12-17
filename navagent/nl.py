"""Deterministic reading of a navigation request.

Used in two places:

* by the offline stub LLM, which stands in for a real model in tests;
* as a cross-check when the agent finishes: if the request clearly asks for
  something the final constraints do not reflect, the agent must resolve
  the discrepancy before a result can be accepted.

It covers the phrasings in the brief and close variants; a real LLM is not
limited to them.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

NUM = r"(-?\d+(?:\.\d+)?)"
UNIT = r"\s*(?:m|meters?|metres?)\b"
FILL = r"\s*(?:of|to|at|=|:|<=?|below|under|cap(?:ped)?\s+(?:at|to)|limit(?:ed)?\s+(?:at|to)|is)?\s*"
AWAY_FROM = r"\s+(?:away\s+)?from\s+(?:the\s+|all\s+|any\s+|every\s+|each\s+)?(?:obstacles?|boxes|walls?)\b"
SCENE_ID = r"([a-z]|\d{1,3})(?![a-z0-9])"  # "case B", "scene 2"; not "the scene as is"
PT = r"\(?\s*\[?\s*" + NUM + r"\s*,\s*" + NUM + r"\s*,\s*" + NUM + r"\s*\]?\s*\)?"

_PREF_CLEARANCE = (
    r"\b(?:greatest|largest|most|max(?:imum|imal|imi[sz]e|imi[sz]ing)?|highest|biggest|widest|best|safest)\b"
    r"[\w\s-]{0,20}?\bclearance\b(?!" + r"\s*(?:of\s+at\s+least|of|to|=|:|at\s+least|>=?|is)?\s*-?\d)",
    r"\bclearance\b[\w\s-]{0,15}?\b(?:preference|first|priority|maximi[sz]ed?)\b",
    r"\b(?:safest|farthest\s+from\s+(?:the\s+)?obstacles|stay\s+(?:well\s+)?away\s+from\s+(?:the\s+)?obstacles)\b",
)
_PREF_SHORTEST = r"\b(?:shortest|fastest|quickest|minimum\s+(?:distance|length)|minimi[sz]e\s+(?:the\s+)?(?:distance|length))\b"


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def interpret(request: str, known_obstacle_ids: Iterable[str] = ()) -> dict[str, Any]:
    """Return the constraint changes and preference a request asks for."""
    t = _norm(request)
    out: dict[str, Any] = {}

    if any(re.search(p, t) for p in _PREF_CLEARANCE):
        out["preference"] = "clearance"
    elif re.search(_PREF_SHORTEST, t):
        out["preference"] = "shortest"

    m = re.search(r"\b(?:case|scene)[\s_-]*" + SCENE_ID + r"(?:'s)?\s+obstacles?\b", t) or re.search(
        r"\bobstacles?\s+(?:of|from|in)\s+(?:the\s+)?(?:case|scene)[\s_-]*" + SCENE_ID + r"\b", t
    )
    if m:
        out["obstacles_from_scene"] = f"case {m.group(1).upper()}"
    else:
        m = re.search(r"\b(?:use|switch\s+to|load|change\s+to)\s+(?:the\s+)?(?:case|scene)[\s_-]*" + SCENE_ID + r"\b", t)
        if m:
            out["load_scene"] = f"case {m.group(1).upper()}"

    m = re.search(r"\b(?:altitude|height|ceiling)(?:\s+(?:cap|limit|ceiling|max(?:imum)?))?" + FILL + NUM + UNIT, t)
    m = m or re.search(r"\b(?:fly|stay|remain|keep)\s+(?:no\s+higher\s+than|below|under|beneath)\s+" + NUM + UNIT, t)
    m = m or re.search(
        r"\b(?:do\s+not|don't|never)\s+(?:fly|go|climb)\s+(?:any\s+)?(?:higher\s+than|above|over)\s+" + NUM + UNIT, t
    )
    if m:
        out["max_altitude"] = float(m.group(1))

    for m in re.finditer(
        r"\b(?:max(?:imum)?\s+(?:travel\s+)?distance|distance\s+(?:limit|budget|cap)|travel\s+distance|"
        r"route\s+length|path\s+length|range|distance)" + FILL + NUM + UNIT,
        t,
    ):
        if not re.match(AWAY_FROM, t[m.end():]):
            out["max_distance"] = float(m.group(1))
            break

    m = (
        re.search(r"\bclearance\s*(?:of\s+at\s+least|of|to|=|:|at\s+least|>=?|is)?\s*" + NUM + UNIT, t)
        or re.search(NUM + UNIT + r"\s+(?:of\s+)?clearance\b", t)
        or re.search(NUM + UNIT + AWAY_FROM, t)
    )
    if m:
        out["clearance"] = float(m.group(1))

    m = re.search(r"\bstart(?:ing)?(?:\s+point)?\s*(?:at|to|=|:|from|is)?\s*" + PT, t)
    if m:
        out["start"] = [float(m.group(i)) for i in (1, 2, 3)]
    m = re.search(r"\b(?:goal|destination|target|end)(?:\s+point)?\s*(?:at|to|=|:|is)?\s*" + PT, t)
    if m:
        out["goal"] = [float(m.group(i)) for i in (1, 2, 3)]

    known = {k.lower(): k for k in known_obstacle_ids}
    removed: list[str] = []
    for m in re.finditer(r"\b(?:remove|ignore|delete|drop|without)\s+(?:the\s+)?(?:obstacles?\s+)?([a-z0-9_]+(?:\s*(?:,|and)\s*[a-z0-9_]+)*)", t):
        for tok in re.split(r"\s*(?:,|and)\s*", m.group(1)):
            if tok in known and known[tok] not in removed:
                removed.append(known[tok])
    if removed:
        out["remove_obstacle_ids"] = removed

    added = []
    for i, m in enumerate(
        re.finditer(
            r"\badd\s+(?:an?\s+)?(?:new\s+)?(?:box\s+)?obstacle\s*([a-z0-9_]*)\s*(?:from|at|with\s+min)?\s*"
            + PT + r"\s*(?:to|-|and|with\s+max)\s*" + PT,
            t,
        ),
        start=1,
    ):
        oid = m.group(1).upper() if m.group(1) else f"N{i}"
        added.append({"id": oid, "min": [float(m.group(k)) for k in (2, 3, 4)], "max": [float(m.group(k)) for k in (5, 6, 7)]})
    if added:
        out["add_obstacles"] = added
    return out

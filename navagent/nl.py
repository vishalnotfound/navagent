"""Deterministic reading of a navigation request.

Used in two places:

* by the built-in planner, to understand requests without a language model;
* as a cross-check when any model finishes: if the request clearly asks for
  something the final constraints do not reflect, the model must resolve the
  discrepancy before a result is accepted.

It covers common phrasings; a language model is not limited to them. Every part
of the text that is understood is crossed out, so whatever remains can be
reported instead of being ignored silently.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

NUM = r"(-?\d+(?:\.\d+)?)"
# metres, or no unit at all when the number ends the phrase ("altitude 30, shortest route")
UNIT = r"(?:\s*(?:m|meters?|metres?)\b(?!\s*/)|(?=\s*(?:$|[|,;!?]|\.(?!\d)|(?:and|then|with|but)\b)))"
FILL = r"\s*(?:of|to|at|=|:|<=?|below|under|cap(?:ped)?\s+(?:at|to)|limit(?:ed)?\s+(?:at|to)|is)?\s*"
AWAY_FROM = (
    r"\s+(?:away\s+)?from\s+(?:the\s+|all\s+|any\s+|every\s+|each\s+)?"
    r"(?:obstacles?|boxes|walls?|buildings?|structures?|everything|anything)\b"
)
SCENE_ID = r"([a-z]|\d{1,3})(?![a-z0-9])"  # "scene B", "scene 2"; not "the scene as is"
PT = r"\(?\s*\[?\s*" + NUM + r"\s*,\s*" + NUM + r"\s*,\s*" + NUM + r"\s*\]?\s*\)?"
SECONDS = r"(s|secs?|seconds?|min|mins|minutes?)\b"

_PREF_CLEARANCE = (
    r"\b(?:greatest|largest|most|max(?:imum|imal|imi[sz]e|imi[sz]ing)?|highest|biggest|widest|best|safest)\b"
    r"[\w\s-]{0,20}?\bclearance\b(?!" + r"\s*(?:of\s+at\s+least|of|to|=|:|at\s+least|>=?|is)?\s*-?\d)",
    r"\bclearance\b[\w\s-]{0,15}?\b(?:preference|first|priority|maximi[sz]ed?)\b",
    r"\b(?:safest|farthest\s+from\s+(?:the\s+)?obstacles|stay\s+(?:well\s+)?away\s+from\s+(?:the\s+)?obstacles)\b",
)
_PREF_SHORTEST = r"\b(?:shortest|fastest|quickest|minimum\s+(?:distance|length)|minimi[sz]e\s+(?:the\s+)?(?:distance|length))\b"
_NOT = r"(?:not|n't|never|without|avoid|no)\s+(?:\w+\s+){0,2}$"

_VISIT = (r"(?:visit(?:ing)?|inspect(?:ing)?|(?:fly|flying|pass|passing|go|going|hover|hovering)\s+(?:over|above|via|through|past)|"
          r"(?:stop|stopping|hover|hovering)(?:\s+(?:at|over|above))?|via|check(?:\s+on)?)")
_GO = r"(?:(?:fly|go|travel|get|head|continue)\s+(?:on\s+)?to|reach)"
_THEN = r"(?:\s+(?:first|next|afterwards?))?(?:\s*[,;&]\s*|\s+)(?:(?:and|then|also|finally|before|after\s+that|afterwards?)\s+)*"

_STOPS = r"(?:stops|places|points|check\s?points|waypoints)"
_BEST = r"(?:any|whatever|whichever|best|optimal|optimum|optimi[sz]ed|ideal|smartest|shortest|quickest|fastest|(?:most\s+)?efficient)"
_ALL = r"(?:(?:all|of|the|my|these|those|them|every|each|both|other|\d+|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+)*"

# words that ask for nothing beyond what the app does anyway
_FILLER = set("""
a an the this that these those it its them there here i we you me us my our your
find search look show give get make plan replan re-plan recommend suggest calculate compute choose pick use need want would like
can could please pls just now again new also then and or but with within for from to of in on at by as is are be do so if
route routes path paths way ways option options alternative alternatives trip flight mission drone
possible feasible valid different distinct available best good one two three up all both among between any each every other others
start goal finish end destination point points obstacle obstacles scene
keep keeping same everything rest else constraints constraint limits limit settings unchanged current currently as-is
also too have has having set w/ first next let lets let's hi hello hey thanks thank ok okay which what whats what's how tell see still go fly going flying take home
1 2 3
""".split())
_COUNTS = {"four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def _words(name: str) -> str:
    """Pattern for a name, however its words are joined."""
    return r"[\s_-]+".join(re.escape(w) for w in re.split(r"[\s_-]+", name.lower()) if w)


def _any_of(names: Iterable[str]) -> str:
    return "|".join(sorted((_words(n) for n in names), key=len, reverse=True)) or r"(?!)"


class _Reader:
    """Reads one request; ``t`` is the text that has not been used yet."""

    def __init__(self, request: str, obstacles: Iterable[str], scenes: Iterable[str], stops: Iterable[str]) -> None:
        self.request = request
        self.obstacles = list(obstacles)
        self.scenes = list(scenes)
        self.stops = list(stops)
        self.out: dict[str, Any] = {}
        t = " ".join(request.lower().replace("\u2019", "'").split())
        t = re.sub(NUM + r"\s*(?:ft|feet|foot)\b(?!\s*/)", lambda m: f"{float(m[1]) * 0.3048:.6g} m", t)
        self.t = re.sub(NUM + r"\s*(?:km|kilomet(?:er|re)s?)\b(?!\s*/)", lambda m: f"{float(m[1]) * 1000:g} m", t)

    def take(self, pattern: str) -> re.Match | None:
        """Find a pattern and cross it out."""
        m = re.search(pattern, self.t)
        if m:
            self.cross_out(m.start(), m.end())
        return m

    def cross_out(self, start: int, end: int) -> None:
        self.t = self.t[:start] + " | " + self.t[end:]

    def original(self, names: Iterable[str], text: str) -> str:
        return next(n for n in names if re.fullmatch(_words(n), text))

    # ------------------------------------------------------------------ parts

    def read(self) -> dict[str, Any]:
        self._order()
        self._time()
        self._removed_stops()
        self._return()
        self._visits()
        self._preference()
        self._scene()
        self._limits()
        self._ends()
        self._obstacle_changes()
        # every route keeps clear of every obstacle, so this asks for nothing more
        self.take(rf"\bavoid(?:ing)?\s+(?:the\s+|all\s+)?(?:obstacles?|buildings?|{_any_of(self.obstacles)})(?=\s*(?:$|[|,;.!]))")
        self.take(r"\bhow\s+long\s+(?:will|does|would|is)\s+(?:it|that|this|the\s+(?:flight|trip|route|mission))(?:\s+take)?\b")
        return self.out

    def _order(self) -> None:
        """Runs first: "the shortest order" says nothing about which route to prefer."""
        of_stops = rf"(?:\s+(?:of|for|to\s+(?:visit|fly|do))\s+{_ALL}(?:{_STOPS}|them|it)\b)?"
        keep = (
            rf"\b(?:do(?:n't|\s+not)|never|without)\s+(?:re-?order(?:ing)?|re-?arrang(?:e|ing)|chang(?:e|ing)|optimi[sz](?:e|ing))\s+{_ALL}(?:{_STOPS}|order)\b{of_stops}",
            rf"\b(?:keep\s+)?(?:in\s+)?(?:this|that|the\s+(?:same|given|current))\s+order\b{of_stops}",
        )
        best = (
            rf"\b(?:(?:put|place|arrange|visit|do)\s+{_ALL}(?:{_STOPS}|them)\s+)?(?:(?:in|find|use|pick|choose|plan|work\s+out|figure\s+out|calculate|compute|get|show|what(?:'s|\s+is))\s+(?:me\s+)?)?(?:the\s+|an?\s+)?{_BEST}"
            rf"\s+(?:possible\s+)?(?:(?:visiting|stop|flying)\s+)?(?:order|sequence)\b{of_stops}(?:\s+(?:is\s+{_BEST}|you\s+(?:like|want)|possible|works))?",
            rf"\b(?:re-?order|re-?arrange|optimi[sz]e|sort)\s+{_ALL}(?:{_STOPS}|order|sequence)\b{of_stops}",
            rf"\b(?:the\s+)?order{of_stops}\s+(?:does(?:n't|\s+not)\s+matter|is(?:n't|\s+not)\s+important|is\s+up\s+to\s+you)\b",
        )
        for pattern in (*keep, *best):
            # leaves no mark, so "visit in any order the Hotel and the Library" still reads as one list
            while m := re.search(pattern, self.t):
                self.t = f"{self.t[:m.start()]} {self.t[m.end():]}"
                if pattern in best:
                    self.out["optimize_order"] = True
        self.t = " ".join(self.t.split())
        if self.stops:  # every planned stop is visited anyway
            self.take(rf"\b(?:{_VISIT}|through|past|over|to)\s+{_ALL}(?:{_STOPS}|them(?:\s+all)?|(?:every|each)\s+(?:stop|place|point))(?![a-z0-9])(?!\s*\(?\s*-?\d)")

    def _time(self) -> None:
        lead = r"(?:\b(?:set\s+|use\s+)?(?:(?:the|a)\s+)?(?:(?:cruise|cruising|max(?:imum)?|flight|top)\s+)?speed" + FILL + r"|\b(?:at|with)\s+(?:a\s+speed\s+of\s+)?|\bfly\s+)?"
        m = self.take(lead + r"(\d+(?:\.\d+)?)\s*(m\s*/\s*s|mps|met(?:er|re)s?\s+per\s+second|km\s*/\s*h|kph|kmh)\b")
        if m:
            self.out["speed"] = round(float(m[1]) / (3.6 if m[2].startswith("k") else 1), 4)
        m = self.take(r"\b(?:keep\s+|leave\s+|with\s+)?(?:an?\s+)?(\d+(?:\.\d+)?)\s*(?:%|percent)\s*(?:of\s+(?:the\s+)?battery\s+)?(?:battery\s+)?(?:(?:in|as\s+a?)\s+)?reserve\b"
                      ) or self.take(r"\b(?:battery\s+)?reserve" + FILL + r"(\d+(?:\.\d+)?)\s*(?:%|percent)")
        if m:
            self.out["battery_reserve"] = float(m[1])
        minutes = r"(\d+(?:\.\d+)?)[\s-]*(?:min|mins|minutes?)\b"
        m = self.take(r"\b(?:the\s+|my\s+|an?\s+)?battery(?:\s+(?:life|time|lasts?|is|for|has|holds|gives))*" + FILL + r"(\d+(?:\.\d+)?)[\s-]*(min|mins|minutes?|s|secs?|seconds?)\b(?:\s+of\s+flight)?"
                      ) or self.take(r"\b(?:with\s+)?(?:an?\s+)?" + minutes + r"\s*(?:of\s+)?(?:battery|flight\s+time)(?:\s+life)?\b")
        if m:
            in_seconds = m.re.groups > 1 and m[2].lower().startswith("s")
            self.out["battery_min"] = round(float(m[1]) / 60, 4) if in_seconds else float(m[1])
        m = self.take(r"\b(?:hover|wait|stop|pause)\s+(?:for\s+)?" + NUM + r"\s*" + SECONDS + r"\s+(?:at|over|above)\s+(?:each|every|all)(?:\s+(?:of\s+)?(?:the\s+)?(?:stops?|points?|one))?")
        if m:
            self.out["hover_s"] = _seconds(m[1], m[2])

    def _removed_stops(self) -> None:
        if self.take(r"\b(?:(?:remove|clear|delete|drop|skip|cancel)\s+(?:all\s+)?(?:of\s+)?(?:the\s+|my\s+)?stops\b(?!\s+(?:at|over))|(?:with\s+)?no\s+stops|without\s+(?:any\s+)?stops)"):
            self.out["stops"] = []
        gone = []
        names = _any_of(self.stops)
        while m := self.take(rf"\b(?:skip|do(?:n't|\s+not)\s+(?:visit|stop\s+at|fly\s+over)|(?:remove|delete|drop|cancel)\s+(?:the\s+)?stop(?:\s+(?:at|over))?)\s+(?:the\s+)?({names})(?![a-z0-9])"):
            gone.append(self.original(self.stops, m[1]))
        if gone:
            self.out["remove_stop_ids"] = gone

    def _return(self) -> None:
        home = r"(?:\s+(?:to\s+)?(?:the\s+)?(?:start(?:ing\s+point)?|home|launch(?:\s+point)?|base|take-?off(?:\s+point)?|beginning))"
        after = r"(?:\s+(?:afterwards?|at\s+the\s+end|again))?"
        if self.take(rf"\b(?:do(?:n't|\s+not)\s+(?:return|(?:come|fly|go)\s+back){home}?|no\s+return|one[\s-]way(?:\s+(?:trip|flight))?)\b{after}"):
            self.out["return_to_start"] = False
        elif self.take(rf"\b(?:(?:and\s+|then\s+)*(?:return(?:ing)?|(?:come|fly|go|get|head|be)\s+back|back){home}|(?:come|fly|go)\s+back(?!\s+to)|"
                       rf"(?:come|fly|go|return)\s+home|round[\s-]?trip|return\s+(?:trip|flight)|end\s+(?:at|back\s+at){home}|and\s+back\b(?!\s+to)){after}"):
            self.out["return_to_start"] = True

    def _visits(self) -> None:
        obstacle = rf"(?:the\s+)?(?:top\s+of\s+)?(?:the\s+)?(?P<name>{_any_of(self.obstacles)})(?![a-z0-9])"
        at = rf"(?:the\s+)?(?:point\s+)?(?P<at>{PT})"
        extra = rf"(?:\s+(?:and\s+(?:hover|wait|stay)\s+(?:there\s+)?)?(?:for\s+)?{NUM}\s*{SECONDS})?"
        first = re.compile(rf"\b(?:only\s+|just\s+|also\s+|first\s+)*(?:(?P<visit>{_VISIT})\s+(?:{obstacle}|{at.replace('<at>', '<at_>')})|{_GO}\s+{obstacle.replace('<name>', '<name_>')}){extra}")
        more = re.compile(rf"{_THEN}(?:(?:{_VISIT}|{_GO})\s+)?{obstacle}{extra}")
        more_at = re.compile(rf"{_THEN}(?:{_VISIT}\s+)?{at}{extra}")
        stops: list[dict] = []
        only = in_front = False
        pos = 0
        while m := first.search(self.t, pos):
            if re.search(_NOT, self.t[:m.start()]):
                pos = m.end()
                continue
            begin, end = m.start(), m.end()
            only |= bool(re.match(r"(?:also\s+|first\s+)*(?:only|just)\b", m[0]))
            in_front |= "first" in m[0].split()[:2]
            together: list[dict] = []  # "visit A and B for 15 s" means 15 s at each
            while m:
                g = m.groupdict()
                if re.search(rf"\b(?:{_VISIT}|{_GO})\s", m[0]):
                    together = []
                hover = [v for v in m.groups()[-2:]]
                name = g.get("name") or g.get("name_")
                stop: dict[str, Any] = (
                    {"over": self.original(self.obstacles, name)} if name
                    else {"at": [float(v) for v in re.findall(NUM, g.get("at") or g.get("at_"))]}
                )
                together.append(stop)
                if hover[1]:
                    for s in together:
                        s["hover_s"] = _seconds(*hover)
                    together = []
                stops = [s for s in stops if s.get("over") is None or s.get("over") != stop.get("over")]
                via = bool(stops) and re.match(r"\s*via\b", m[0])  # "to A via B" passes B first
                stops.insert(len(stops) - 1 if via else len(stops), stop)
                end = m.end()
                m = more.match(self.t, end) or more_at.match(self.t, end)
            tail = re.match(r"\s+(first|instead|only|on\s+the\s+way(?:\s+back)?|along\s+the\s+way|too|as\s+well)\b", self.t[end:])
            if tail and not tail[1].endswith("back"):
                end += tail.end()
                only |= tail[1] in ("instead", "only")
                in_front |= tail[1] == "first"
            self.cross_out(begin, end)
            pos = begin
        if stops and only:
            self.out["stops"] = stops
        elif stops:
            self.out["add_stops"] = stops
            if in_front and self.stops:
                self.out["stops_first"] = True

    def _preference(self) -> None:
        if any([self.take(p) for p in _PREF_CLEARANCE]):
            self.out["preference"] = "clearance"
            self.take(_PREF_SHORTEST)
        elif self.take(_PREF_SHORTEST):
            self.out["preference"] = "shortest"

    def _scene(self) -> None:
        # very short names ("A") only count after the word "scene"
        named = [n for n in self.scenes if len(n) > 3]
        options = [rf"scene[\s_-]*{SCENE_ID}", r'(?:scene\s+)?"([^"]+)"']
        if named:
            options.insert(0, rf"(?:scene\s+)?({_any_of(named)})(?:\s+scene)?(?![a-z0-9])")
        ref = "(?:" + "|".join(options) + ")"

        def name(m: re.Match) -> str:
            hit = next(g for g in m.groups() if g)
            known = [n for n in named if re.fullmatch(_words(n), hit)]
            return known[0] if known else f"scene {hit.upper()}" if len(hit) <= 3 else hit

        m = self.take(rf"(?<![a-z0-9]){ref}(?:'s)?\s+obstacles?\b") or self.take(
            rf"\bobstacles?\s+(?:of|from|in)\s+(?:the\s+)?{ref}")
        if m:
            self.out["obstacles_from_scene"] = name(m)
            return
        m = self.take(rf"\b(?:use|switch\s+to|load|open|change\s+to|go\s+to)\s+(?:the\s+)?{ref}")
        if m:
            self.out["load_scene"] = name(m)

    def _limits(self) -> None:
        cap = r"(?:\b(?:set|limit|cap|keep|lower|raise|reduce|increase|change)\s+)?(?:the\s+)?(?:max(?:imum)?\s+)?"
        m = (
            self.take(cap + r"\b(?:altitude|height|ceiling)(?:\s+(?:cap|limit|ceiling|max(?:imum)?))?" + FILL + NUM + UNIT)
            or self.take(r"\b(?:fly|stay|remain|keep)\s+(?:no\s+higher\s+than|below|under|beneath)\s+" + NUM + UNIT)
            or self.take(r"\b(?:no\s+higher\s+than|(?:routes?|paths?)\s+(?:below|beneath))\s+" + NUM + UNIT
                         + r"(?!\s*(?:long|in\s+length|total))")
            or self.take(NUM + r"\s*(?:m|meters?|metres?)\s+(?:altitude|height)\s+(?:cap|limit|ceiling)\b")
            or self.take(r"\b(?:do\s+not|don't|never)\s+(?:fly|go|climb)\s+(?:any\s+)?(?:higher\s+than|above|over)\s+" + NUM + UNIT)
        )
        if m:
            self.out["max_altitude"] = float(m[1])

        distance = (cap + r"\b(?:max(?:imum)?\s+(?:travel\s+)?distance|distance\s+(?:limit|budget|cap)|travel\s+distance|"
                    r"(?:max(?:imum)?\s+)?(?:route\s+|path\s+)?length|range|distance)" + FILL + NUM + UNIT)
        m = self.take(rf"{distance}(?!{AWAY_FROM})") or self.take(NUM + r"\s*(?:m|meters?|metres?)\s+(?:distance|length)\s+(?:cap|limit)\b")
        if m:
            self.out["max_distance"] = float(m[1])

        clear = r"(?:\b(?:keep|stay|remain|leave|use|set|with|at\s+least|a|the)\s+)*"
        m = (
            self.take(clear + r"\bclearance\s*(?:of\s+at\s+least|of|to|=|:|at\s+least|>=?|is)?\s*" + NUM + UNIT)
            or self.take(clear + NUM + r"\s*(?:m|meters?|metres?)\s+(?:of\s+)?clearance\b")
            or self.take(clear + NUM + r"\s*(?:m|meters?|metres?)\b" + AWAY_FROM)
        )
        if m:
            self.out["clearance"] = float(m[1])

    def _ends(self) -> None:
        for key, pattern in (
            ("start", r"\bstart(?:ing)?(?:\s+point)?\s*(?:at|to|=|:|from|is)?\s*" + PT),
            ("goal", r"\b(?:goal|destination|target|end)(?:\s+point)?\s*(?:at|to|=|:|is)?\s*" + PT),
            ("goal", rf"\b{_GO}\s+(?:the\s+)?(?:point\s+)?" + PT),
        ):
            m = None if key in self.out else self.take(r"(?:\b(?:move|set|change)\s+)?(?:the\s+)?" + pattern)
            if m:
                self.out[key] = [float(m[i]) for i in (1, 2, 3)]

    def _obstacle_changes(self) -> None:
        added: list[dict] = []
        known = {k.lower() for k in self.obstacles}
        while m := self.take(
            r"\badd\s+(?:an?\s+)?(?:new\s+)?(?:box\s+)?obstacle\s*((?!(?:from|at|with)\b)[a-z0-9_]*)\s*(?:from|at|with\s+min)?\s*"
            + PT + r"\s*(?:to|-|and|with\s+max)\s*" + PT
        ):
            typed = re.search(re.escape(m[1]), self.request, re.IGNORECASE)  # keep the user's capitals
            oid, n = typed[0] if typed else "", 1
            while not oid or oid.lower() in {a["id"].lower() for a in added} or (not m[1] and oid.lower() in known):
                oid, n = f"N{n}", n + 1
            added.append({"id": oid, "min": [float(m[k]) for k in (2, 3, 4)], "max": [float(m[k]) for k in (5, 6, 7)]})

        removed: list[str] = []
        name = rf"(?:the\s+)?(?:obstacles?\s+)?({_any_of(self.obstacles)})(?![a-z0-9])"
        m = re.search(rf"\b(?:remove|ignore|delete|drop|without)\s+{name}", self.t)
        while m:
            removed += [n for n in [self.original(self.obstacles, m[1])] if n not in removed]
            begin, end = m.start(), m.end()
            follow = re.compile(rf"(?:\s*[,;&]\s*|\s+)(?:and\s+)?{name}")
            while n := follow.match(self.t, end):
                removed += [x for x in [self.original(self.obstacles, n[1])] if x not in removed]
                end = n.end()
            self.cross_out(begin, end)
            m = re.search(rf"\b(?:remove|ignore|delete|drop|without)\s+{name}", self.t)
        if removed:
            self.out["remove_obstacle_ids"] = removed
        if added:
            self.out["add_obstacles"] = added

    # -------------------------------------------------------------- remainder

    def leftovers(self) -> list[str]:
        """Phrases that were not used, without the words that ask for nothing."""
        out = []
        for part in re.split(r"\||[;!?\"]|\.(?!\d)", self.t):
            words = part.split()
            plain = [w.strip(",:()'") in _FILLER or not re.search(r"\w", w) for w in words]
            if all(plain):
                continue
            first, last = plain.index(False), len(plain) - 1 - plain[::-1].index(False)
            out.append(" ".join(words[first:last + 1]).strip(",: "))
        return out


def _seconds(value: str, unit: str) -> float:
    return float(value) * (60 if unit.startswith("m") else 1)


def interpret(request: str, known_obstacle_ids: Iterable[str] = (), known_scenes: Iterable[str] = (),
              known_stops: Iterable[str] = ()) -> dict[str, Any]:
    """Return the constraint changes and preference a request asks for."""
    return _Reader(request, known_obstacle_ids, known_scenes, known_stops).read()


def unread_parts(request: str, known_obstacle_ids: Iterable[str] = (), known_scenes: Iterable[str] = (),
                 known_stops: Iterable[str] = ()) -> list[str]:
    """Notes about parts of a request that :func:`interpret` did not use, so that the
    built-in planner never ignores an instruction silently."""
    reader = _Reader(request, known_obstacle_ids, known_scenes, known_stops)
    found = reader.read()
    notes = []
    m = reader.take(rf"\b(\d+|{'|'.join(_COUNTS)})\s+(?:[a-z]+\s+){{0,2}}(?:routes?|paths?|options?|alternatives?|ways?)\b")
    if m and int(_COUNTS.get(m[1], 0) or (m[1] if m[1].isdigit() else 0)) > 3:
        notes.append("NavAgent shows at most three routes.")
    if found.get("optimize_order") and not (reader.stops or found.get("stops") or found.get("add_stops")):
        notes.append("There are no stops to put in order.")
    left = reader.leftovers()
    if left:
        quoted = ", ".join(f'"{p}"' for p in left)
        lead = "" if found else "Nothing in this request was recognised as a change, so the routes use the current settings. "
        notes.append(f"{lead}The built-in planner did not understand {quoted}.")
    return notes

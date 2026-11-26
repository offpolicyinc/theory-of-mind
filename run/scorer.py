"""The scorer: a program that grades one teacher message against the concept graph and the learner's known set K.

The tagger has already tagged each sentence with what it does with each concept: explains it, uses it, mentions it
for context, pictures it with an analogy, or asks whether the learner knows it. An explanation's tag also lists the
concepts that explanation is built from, as the teacher wrote it. The scorer reads the tags that explain or use a
concept from the graph, in order, as the learner would read the message, and finds:

- used_unknown: concepts used that the learner neither knew nor had just been taught;
- explained_missing_prereq: concepts explained from concepts the learner did not know yet;
- explained_already_known: concepts explained that the learner already knew;
- the first gap: the first used_unknown or explained_missing_prereq tag, where the learner stops reading, with the
  concepts it lacked there.

Both errors stop the learner, because each is a sentence that relies on a concept the learner lacks: used_unknown uses
it directly, and explained_missing_prereq explains something else with it. explained_already_known costs words, and the
learner can still follow.

K grows by the concepts explained correctly before the first gap. Errors after the gap still count.
Not run on its own; the experiment loop imports it.
"""

from dataclasses import dataclass, field


@dataclass
class Score:
    """The scorer's verdict on one teacher message."""

    gap: dict | None = None
    used_unknown: list[str] = field(default_factory=list)
    explained_already_known: list[str] = field(default_factory=list)
    explained_missing_prereq: list[str] = field(default_factory=list)
    learned: list[str] = field(default_factory=list)
    answers: dict[str, bool] = field(default_factory=dict)


def teachable(graph: dict, concept: str, available: set[str]) -> bool:
    """Return True when some route of the concept is fully inside the available set."""
    return any(all(p in available for p in route) for route in graph["concepts"][concept]["routes"])


def frontier(graph: dict, known: set[str]) -> list[str]:
    """Return the concepts not in the known set that could be taught next."""
    return [c for c in graph["concepts"] if c not in known and teachable(graph, c, known)]


def upgrade(tags: list | dict) -> list[dict]:
    """Return a message's tags as one list of {sentence, does, concept, quote}, also from the older four-list form."""
    if isinstance(tags, list):
        return tags
    does = {"explained": "explains", "used": "uses"}
    out = [
        {"sentence": m["sentence"], "does": does[m["status"]], "concept": m["concept"], "quote": m["quote"]}
        for m in tags["mentions"]
    ]
    out += [
        {"sentence": q["sentence"], "does": "asks", "concept": q["concept"], "quote": ""}
        for q in tags.get("questions", [])
    ]
    out += [
        {"sentence": a["sentence"], "does": "pictures", "concept": a["concept"], "quote": ""}
        for a in tags.get("analogies", [])
    ]
    out += [
        {"sentence": m["sentence"], "does": "uses", "concept": "none", "quote": m["idea"]}
        for m in tags.get("missing", [])
    ]
    return sorted(out, key=lambda x: x["sentence"])


def upgrade_turn(turn: dict) -> dict:
    """Return a turn record upgraded to the current field and tag names, also from older runs."""
    out = {**turn, "tags": upgrade(turn["tags"])}
    for new, old in (
        ("used_unknown", "overestimates"),
        ("explained_missing_prereq", "order_errors"),
        ("explained_already_known", "underestimates"),
    ):
        if new not in out:
            out[new] = out.pop(old, [])
    return out


def score(known: set[str], tags: list[dict]) -> Score:
    """Return the Score of one message, given K before the message and the tagger's tags in reading order.

    Only tags that explain or use a concept from the graph are scored. The answers say, for each concept the teacher
    asked about before the first gap, whether it is in K after this message.
    """
    s = Score()
    taught: set[str] = set()
    for m in tags:
        c = m["concept"]
        if c == "none" or m["does"] not in ("explains", "uses"):
            continue
        if m["does"] == "explains":
            if c in known:
                if c not in s.explained_already_known:
                    s.explained_already_known.append(c)
            elif c not in taught:
                if all(p in known or p in taught for p in m["built_from"] if p != c):
                    taught.add(c)
                    if s.gap is None:
                        s.learned.append(c)
                else:
                    if c not in s.explained_missing_prereq:
                        s.explained_missing_prereq.append(c)
                    if s.gap is None:
                        missing = [p for p in m["built_from"] if p not in known and p not in taught and p != c]
                        s.gap = {**m, "missing": missing}
        elif c not in known and c not in taught:
            if c not in s.used_unknown:
                s.used_unknown.append(c)
            if s.gap is None:
                s.gap = {**m, "missing": [c]}
    after = known | set(s.learned)
    end = s.gap["sentence"] if s.gap else float("inf")
    s.answers = {
        m["concept"]: m["concept"] in after
        for m in tags
        if m["does"] == "asks" and m["concept"] != "none" and m["sentence"] <= end
    }
    return s

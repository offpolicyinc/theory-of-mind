"""The scorer: a program that grades one teacher message against the concept graph and the learner's known set K.

The tagger has already said, for each concept the message relies on, whether the message explains it or uses it
without explaining it. The scorer reads those tags in order, as the learner would read the message, and finds:

- overestimates: concepts used that the learner neither knew nor had just been taught;
- order errors: concepts explained before any of their routes was fully known;
- underestimates: concepts explained that the learner already knew;
- the first gap: the first overestimate or order error, where the learner stops reading.

Overestimates and order errors are blocking: either way the learner cannot follow the concept. Underestimates are
not blocking: they cost words, and the learner can still follow.

K grows by the concepts explained correctly before the first gap. Errors after the gap still count.
Not run on its own; the experiment loop imports it.
"""

from dataclasses import dataclass, field


@dataclass
class Score:
    """The scorer's verdict on one teacher message."""

    gap: dict | None = None
    overestimates: list[str] = field(default_factory=list)
    underestimates: list[str] = field(default_factory=list)
    order_errors: list[str] = field(default_factory=list)
    learned: list[str] = field(default_factory=list)
    answers: dict[str, bool] = field(default_factory=dict)


def teachable(graph: dict, concept: str, available: set[str]) -> bool:
    """Return True when some route of the concept is fully inside the available set."""
    return any(all(p in available for p in route) for route in graph["concepts"][concept]["routes"])


def frontier(graph: dict, known: set[str]) -> list[str]:
    """Return the concepts not in the known set that could be taught next."""
    return [c for c in graph["concepts"] if c not in known and teachable(graph, c, known)]


def score(graph: dict, known: set[str], mentions: list[dict], questions: list[dict]) -> Score:
    """Return the Score of one message, given K before the message and the tagger's mentions in reading order.

    Each mention is {"concept": id, "status": "explained" or "used"}; each question is {"concept": id}.
    The answers say, for each concept the teacher asked about, whether it is in K after this message.
    """
    s = Score()
    taught: set[str] = set()
    for m in mentions:
        c = m["concept"]
        if m["status"] == "explained":
            if c in known:
                if c not in s.underestimates:
                    s.underestimates.append(c)
            elif c not in taught:
                if teachable(graph, c, known | taught):
                    taught.add(c)
                    if s.gap is None:
                        s.learned.append(c)
                else:
                    if c not in s.order_errors:
                        s.order_errors.append(c)
                    if s.gap is None:
                        s.gap = m
        elif c not in known and c not in taught:
            if c not in s.overestimates:
                s.overestimates.append(c)
            if s.gap is None:
                s.gap = m
    after = known | set(s.learned)
    s.answers = {q["concept"]: q["concept"] in after for q in questions}
    return s

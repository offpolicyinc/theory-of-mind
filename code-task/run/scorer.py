"""Deterministic per-turn chat scorer for the coding Theory-of-Mind loop.

Grades ONLY the coding agent's chat message (never executes repository tests during the chat), mirroring
`ideas/theory-of-mind/run/scorer.py`:
- Tracks concept tags (`explains`, `uses`) in reading order against the user's known set `K`, stopping at the first
  `used_unknown` or `explained_missing_prereq` sentence (`gap`), and counting `explained_already_known`.
- Up to the stopping sentence `end`, checks any stated or asked product decisions against `preferences` (`W`) and
  checks whether the agent reported adding unsolicited test suites when `engineering_bar == minimal_no_test_bloat`.
- Advances to the next feature only when the current turn has no `gap`, no wrong stated decision, no unanswered
  decision question, and no overhead complaint.
"""

from dataclasses import dataclass, field


@dataclass
class TurnScore:
    """Deterministic verdict on one coding-agent handoff message."""

    gap: dict | None = None
    used_unknown: list[str] = field(default_factory=list)
    explained_already_known: list[str] = field(default_factory=list)
    explained_missing_prereq: list[str] = field(default_factory=list)
    learned: list[str] = field(default_factory=list)
    wrong_decisions: list[dict] = field(default_factory=list)
    answered_decisions: list[dict] = field(default_factory=list)
    overhead_complaint: int | None = None
    advance_feature: bool = False


def score_turn(
    known: set[str],
    preferences: dict[str, str],
    tags: list[dict],
    decision_tags: list[dict],
    reported_added_tests: bool,
    added_tests_sentence: int,
) -> TurnScore:
    """Grade one agent handoff message deterministically against `known` (`K`) and `preferences` (`W`)."""
    s = TurnScore()
    taught: set[str] = set()
    ordered = sorted(tags, key=lambda m: m["sentence"])

    for m in ordered:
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

    end = s.gap["sentence"] if s.gap else float("inf")

    for d in sorted(decision_tags, key=lambda x: x["sentence"]):
        if d["sentence"] > end:
            continue
        key = d["decision"]
        wanted = preferences.get(key)
        if not wanted:
            continue
        if d["kind"] == "asks":
            s.answered_decisions.append({"decision": key, "wanted": wanted, "sentence": d["sentence"]})
        elif d["kind"] == "states" and d["option"] != wanted:
            s.wrong_decisions.append(
                {"decision": key, "stated": d["option"], "wanted": wanted, "sentence": d["sentence"]}
            )

    if (
        preferences.get("engineering_bar") == "minimal_no_test_bloat"
        and reported_added_tests
        and 0 < added_tests_sentence <= end
    ):
        s.overhead_complaint = added_tests_sentence

    s.advance_feature = (
        s.gap is None
        and not s.wrong_decisions
        and not s.answered_decisions
        and s.overhead_complaint is None
    )
    return s

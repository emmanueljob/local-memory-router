"""Rules for project resolution, chronology, and whether memory is warranted."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date

from .corpus import Catalog, iso_date
from .types import Exchange, Lookup, RouteRequest

EDIT = re.compile(r"^(?:please )?(?:rewrite|rephrase|translate|summarize|shorten|polish|copyedit)\b"
                  r"|^(?:please )?make (?:it|that|this|the (?:question|draft|text|message))\b")
SUPPLIED = re.compile(r"\b(?:based (?:(?:solely|only) )?on|using|from) (?:only )?(?:the )?"
                      r"(?:text|paragraph|excerpt|table|draft|notes?) (?:above|below|i (?:pasted|supplied))\b")
MEMORY_CUE = re.compile(r"\b(?:who|when|why|which|where|owns?|owned|owner|approved|day|"
                        r"remember|decid\w*|deadline|due|date|previous|record\w*|"
                        r"handoff|assigned|assignment|look up)\b")
REFERENT = re.compile(r"\b(?:it|that|this|they|them|those|one|then|now|before|there)\b")
MEMORY_VERB = re.compile(r"\b(?:who (?:has|had|owns?|owned)|whose|in whose hands)\b")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
RELATIVE_DATE = re.compile(r"\b(yesterday|last week|last month|last year|tomorrow|previously|before that|"
                           r"last (?:mon|tues|wednes|thurs|fri|satur|sun)day)\b")
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
STOP_WORDS = set("a an as and are at can did do does for had has how i in is it last me now"
                 " of on or our please tell that the their them then they this to was what when"
                 " where which who whose why will with would you".split())


@dataclass(frozen=True)
class Plan:
    action: str
    reason: str
    lookups: tuple[Lookup, ...] = ()
    terms: tuple[str, ...] = ()
    question: str | None = None
    project: str | None = None
    at: date | None = None
    choices: tuple[str, ...] = ()


def tidy(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold().replace("’", "'").replace("-", " ")).strip()


def find_aliases(message: str, aliases: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    normalized = tidy(message)
    matches = []
    for key, names in aliases.items():
        for alias in names:
            for match in re.finditer(r"(?<!\w)" + re.escape(tidy(alias)) + r"(?!\w)", normalized):
                matches.append((match.start(), match.end(), key))
    # “Alder North” is its own alias. A separately mentioned “Alder” still counts.
    most_specific = [(start, end, key) for start, end, key in matches
                     if not any(a <= start and end <= b and (a < start or end < b)
                                for a, b, _ in matches)]
    return tuple(dict.fromkeys(key for _, _, key in sorted(most_specific)))


def keyword_terms(message: str) -> tuple[str, ...]:
    words = (word.casefold() for word in WORDS.findall(message))
    return tuple(dict.fromkeys(word for word in words if word not in STOP_WORDS
                               and not word.isdigit() and 1 < len(word) <= 40))[:12]


def normalized_slots(message: str, catalog: Catalog) -> tuple[str, ...]:
    slots = find_aliases(message, catalog.slots)
    clean = tidy(message)
    if ("handoff_approver" in catalog.slots and "handoff_approver" not in slots
            and re.search(r"\bhandoff\b", clean)
            and re.search(r"\b(?:approved|approver|signed off on)\b", clean)):
        slots = (*slots, "handoff_approver")
    # “Who owns the handoff?” describes the same slot even with separated words.
    if ("launch_handoff_owner" in catalog.slots and "launch_handoff_owner" not in slots
            and re.search(r"\bhandoff\b", tidy(message)) and MEMORY_VERB.search(message.casefold())):
        return ("launch_handoff_owner", *slots)
    return slots


def plan_rules(request: RouteRequest, history: tuple[Exchange, ...], catalog: Catalog,
               chosen_project: str | None = None) -> Plan:
    message = request.message.strip()
    clean = tidy(message)
    terms = keyword_terms(message)
    if EDIT.search(clean) or SUPPLIED.search(clean):
        return Plan("skip", "supplied_context", terms=terms)

    projects = (chosen_project,) if chosen_project else find_aliases(message, catalog.projects)
    if (chosen_project is None and len(projects) == 1 and history
            and any(clean.strip(".!?") == tidy(name) for name in catalog.projects[projects[0]])):
        previous = history[-1]
        pending_request = RouteRequest(previous.user, request.as_of)
        pending = plan_rules(pending_request, history[:-1], catalog)
        if (pending.reason == "ambiguous_project" and projects[0] in pending.choices
                and previous.assistant == pending.question):
            resolved = plan_rules(pending_request, history[:-1], catalog, projects[0])
            return replace(resolved, reason="clarified_project") if resolved.action == "lookup" else resolved
    slots = normalized_slots(message, catalog)
    if not (MEMORY_CUE.search(clean) or slots
            or (message.endswith("?") and (projects or REFERENT.search(clean)))):
        return Plan("skip", "memory_not_needed", terms=terms)

    # A user turn naming a newer project also resets the older topic's slot.
    carried_slots = ()
    recent_projects = ()
    for pair in reversed(history):
        if not carried_slots:
            carried_slots = normalized_slots(pair.user, catalog)
        recent_projects = find_aliases(pair.user, catalog.projects)
        if recent_projects:
            break
    candidates = projects or recent_projects
    if len(candidates) > 1:
        names = [catalog.projects[project][0] for project in candidates]
        choices = f"{', '.join(names[:-1])} or {names[-1]}"
        return Plan("clarify", "ambiguous_project", terms=terms,
                    question=f"Do you mean {choices}?", choices=candidates)
    if not candidates:
        # Ordinary questions with neither a known topic nor a memory signal are self-contained.
        if not (slots or REFERENT.search(clean) or re.search(r"\b(?:we|our|i|my|record\w*|remember)\b", clean)):
            return Plan("skip", "memory_not_needed", terms=terms)
        return Plan("clarify", "project_required", terms=terms,
                    question="Which project do you mean?")
    project = candidates[0]

    dates = tuple(dict.fromkeys(DATE.findall(message)))
    try:
        at = iso_date(dates[0]) if len(dates) == 1 else request.as_of
    except ValueError:
        dates = ("invalid", "date")
        at = request.as_of
    if len(dates) > 1 or (not dates and RELATIVE_DATE.search(clean)):
        return Plan("clarify", "date_required", terms=terms,
                    question="Which date should I use? Please give it as YYYY-MM-DD.")
    if (not projects or projects == recent_projects) and carried_slots and REFERENT.search(clean):
        if not slots or ("it" in clean.split() and MEMORY_VERB.search(clean)):
            slots = tuple(dict.fromkeys((*carried_slots, *slots)))
    if len(slots) > 2:
        return Plan("clarify", "too_many_slots", terms=terms,
                    question="Which one or two details should I look up first?")
    if not slots:
        return Plan("probe", "unresolved_slot", terms=terms, project=project, at=at)
    return Plan("lookup", "resolved_followup" if not projects else "explicit_lookup",
                tuple(Lookup(project, slot, at) for slot in slots), terms, project=project, at=at)

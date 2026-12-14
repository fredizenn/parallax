"""E: apparent vs genuine contradictions (annotation rules §5).

Three layers, kept apart so each can be tested and defended on its own:

1. ``Attributes``: what a statement is about (trial, drug, dose, timepoint,
   period, population, measure) and the values it states.
2. ``decide(a, b)``: the §5 checklist as a pure rule over two Attributes.
   The SAME function recomputes a gold label from hand-recorded attributes
   (annotation rules §8), so a wrong system label is either an extraction
   error (layer 3) or a rule error (layer 2), never a mix.
3. Extraction: ``attributes_of(statement)`` combines A's entities (drug norms,
   concentrations, timepoints, NCT ids) with small regexes for what A does not
   extract (period, population/analysis set, measure, values, dates).

On top: ``cross_check`` pairs statements about the same thing, and
``EvidenceReport`` sorts the results into the brief's five buckets
(supported, conflicting, apparent, inference, missing) with source references.

NLI (C) is a plug-in: ``nli(premise, hypothesis) -> {label: prob}``. It is
asked only when numbers cannot settle a pair: no comparable values (e.g.
"Masking: NONE" vs "single masked"), or equal values with possibly opposite
words (HN-11). Differing numbers are decided by rule, never by the model.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Callable, Iterable

# ---------------------------------------------------------------------------
# Labels (annotation rules §4 / §5)
# ---------------------------------------------------------------------------
AGREE = "AGREE"                    # no disagreement (incl. equal after rounding, rule 6)
CONFLICTING = "CONFLICTING"        # all checks pass, values still differ
APPARENT = "APPARENT"              # difference explained: reason in ENTITY/PERIOD/SCOPE
INFERENCE = "INFERENCE"            # a needed detail is not stated on one side
NO_COMPARISON = "NO_COMPARISON"    # nothing comparable (no shared values, no NLI verdict)

NLIFn = Callable[[str, str], dict]          # -> {"entailment": p, "neutral": p, "contradiction": p}
TopicFn = Callable[[str, str], float]       # -> similarity in [0, 1]


# ---------------------------------------------------------------------------
# Values: numbers and dates, each with its precision (needed for rule 6)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Value:
    kind: str          # "num" or "date"
    raw: str           # as written in the source, for the report
    number: Decimal | None = None
    decimals: int = 0  # digits after the point, e.g. "17.9" -> 1, "17.90" -> 2
    date: tuple = ()   # (year,), (year, month) or (year, month, day)


def values_equal(a: Value, b: Value) -> bool:
    """Rule 6: equal after rounding both to the LESS precise of the two."""
    if a.kind != b.kind:
        return False
    if a.kind == "date":
        n = min(len(a.date), len(b.date))          # month precision vs day precision
        return a.date[:n] == b.date[:n]
    d = min(a.decimals, b.decimals)
    q = Decimal(1).scaleb(-d)                       # d = 1 -> Decimal("0.1")
    return a.number.quantize(q, ROUND_HALF_UP) == b.number.quantize(q, ROUND_HALF_UP)


# ---------------------------------------------------------------------------
# Attributes and the §5 rule
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Attributes:
    trials: frozenset = frozenset()       # NCT ids
    drugs: frozenset = frozenset()        # A's drug norms (brand already resolved = check 5)
    doses: frozenset = frozenset()        # A's concentration norms, e.g. "0.005%"
    durations: frozenset = frozenset()    # ISO 8601, e.g. "P4W"
    clock: frozenset = frozenset()        # "08:00"
    period: frozenset = frozenset()       # "period 1"
    population: frozenset = frozenset()   # "ITT", "per group", "all enrolled", ...
    measure: frozenset = frozenset()      # "systolic", "study start", "SD", ...
    quantity: frozenset = frozenset()     # what is measured: "IOP", "BP", "OPP", "DOPP", "HR"
    values: tuple = ()                    # tuple[Value, ...] in text order
    surface_drugs: frozenset = frozenset()  # drug names as written (for the TERM note)


# Measures that exclude each other. Two statements differ in measure (check 4)
# only if they pick DIFFERENT members of the same group; "systolic" vs "SD" is
# not a difference, "systolic" vs "diastolic" is.
MEASURE_GROUPS = (
    frozenset({"systolic", "diastolic"}),
    frozenset({"study start", "recruitment"}),
    frozenset({"percent change", "absolute change", "final value"}),
    frozenset({"SD", "SE"}),
    frozenset({"mean diurnal", "single timepoint"}),
    frozenset({"one-sided", "two-sided"}),
)


@dataclass(frozen=True)
class Verdict:
    label: str                 # AGREE / CONFLICTING / APPARENT / INFERENCE / NO_COMPARISON
    reason: str = ""           # ENTITY / PERIOD / SCOPE for APPARENT; detail for INFERENCE
    check: int | None = None   # which §5 check decided (1-6), None if not reached
    note: str = ""             # human-readable explanation, shown in the report
    term_resolved: bool = False  # check 5: names differed but norms matched
    basis: str = "values"      # "values" (rule) or "nli"
    confidence: float = 1.0    # NLI probability when basis == "nli"

    @property
    def full_label(self) -> str:
        return f"{self.label}/{self.reason}" if self.label == APPARENT else self.label


def _compare_set(a: frozenset, b: frozenset) -> str:
    """'same', 'differ', 'unstated' (one side only) or 'absent' (neither side)."""
    if not a and not b:
        return "absent"
    if not a or not b:
        return "unstated"
    return "same" if a & b else "differ"


def _measure_clash(a: frozenset, b: frozenset) -> tuple[str, str] | None:
    for group in MEASURE_GROUPS:
        ga, gb = a & group, b & group
        if ga and gb and not (ga & gb):
            return sorted(ga)[0], sorted(gb)[0]
    return None


def _values_disagree(a: Attributes, b: Attributes) -> tuple[bool | None, str]:
    """Compare values of the same kind, aligned in text order.

    Returns (None, why) if there is nothing to compare.
    """
    pairs = []
    for kind in ("num", "date"):
        va = [v for v in a.values if v.kind == kind]
        vb = [v for v in b.values if v.kind == kind]
        pairs += list(zip(va, vb))       # extra values on the longer side are ignored
    if not pairs:
        return None, "no comparable values"
    differing = [(x.raw, y.raw) for x, y in pairs if not values_equal(x, y)]
    if differing:
        return True, "; ".join(f"{x} vs {y}" for x, y in differing)
    return False, f"{len(pairs)} value(s) equal after rounding to the less precise (rule 6)"


def decide(a: Attributes, b: Attributes, nli_label: str | None = None,
           nli_prob: float = 1.0) -> Verdict:
    """Annotation rules §5, in order; the first 'no' decides.

    Disagreement first: values by rule 6, or (no values) the NLI label.
    Then checks 1-4. A check where one side states the detail and the other
    does not gives INFERENCE for timepoint/period and population (rule:
    "if a needed detail is not stated, label INFERENCE, not CONFLICTING").
    """
    term = bool(a.surface_drugs and b.surface_drugs and a.surface_drugs != b.surface_drugs
                and a.drugs == b.drugs)

    disagree, why = _values_disagree(a, b)
    basis, conf = "values", 1.0
    if disagree is None:
        if nli_label is None:
            return Verdict(NO_COMPARISON, note=why, term_resolved=term)
        basis, conf = "nli", nli_prob
        if nli_label == "entailment":
            return Verdict(AGREE, check=None, note="NLI: entailment", term_resolved=term,
                           basis=basis, confidence=conf)
        if nli_label != "contradiction":
            return Verdict(NO_COMPARISON, note="NLI: neutral", term_resolved=term,
                           basis=basis, confidence=conf)
        why = "NLI: contradiction"
    elif not disagree:
        if nli_label != "contradiction":
            return Verdict(AGREE, check=6, note=why, term_resolved=term)
        # Equal numbers, opposite words (HN-11: "above" vs "below" 1.5 mmHg)
        basis, conf = "nli", nli_prob
        why = f"NLI: contradiction although {why}"

    kw = dict(term_resolved=term, basis=basis, confidence=conf)

    # Check 1: same trial, arm, drug and dose?  (drugs compared as norms = check 5)
    for name, sa, sb in (("trial", a.trials, b.trials), ("drug", a.drugs, b.drugs),
                         ("dose", a.doses, b.doses)):
        if _compare_set(sa, sb) == "differ":
            return Verdict(APPARENT, "ENTITY", 1,
                           f"different {name}: {sorted(sa)} vs {sorted(sb)} ({why})", **kw)

    # Check 2: same timepoint or reporting period?
    period_same = _compare_set(a.period, b.period) == "same"
    for name, sa, sb in (("period", a.period, b.period), ("timepoint", a.durations, b.durations),
                         ("clock time", a.clock, b.clock)):
        state = _compare_set(sa, sb)
        if name == "timepoint" and state == "unstated" and period_same:
            continue   # the period is identified on both sides; its week count is not a new detail
        if state == "differ":
            return Verdict(APPARENT, "PERIOD", 2,
                           f"different {name}: {sorted(sa)} vs {sorted(sb)} ({why})", **kw)
        if state == "unstated":
            return Verdict(INFERENCE, f"{name} not stated on one side", 2,
                           f"{name}: {sorted(sa) or 'not stated'} vs {sorted(sb) or 'not stated'} "
                           f"({why})", **kw)

    # Check 3: same population and analysis set?
    state = _compare_set(a.population, b.population)
    if state == "differ":
        return Verdict(APPARENT, "SCOPE", 3,
                       f"different population: {sorted(a.population)} vs {sorted(b.population)} "
                       f"({why})", **kw)
    if state == "unstated":
        return Verdict(INFERENCE, "population/analysis set not stated on one side", 3,
                       f"population: {sorted(a.population) or 'not stated'} vs "
                       f"{sorted(b.population) or 'not stated'} ({why})", **kw)

    # Check 4: same measure and definition?
    clash = _measure_clash(a.measure, b.measure)
    if clash:
        return Verdict(APPARENT, "SCOPE", 4, f"different measure: {clash[0]} vs {clash[1]} ({why})",
                       **kw)

    # Checks 5 and 6 already applied (norms; rounding). All yes, still different:
    return Verdict(CONFLICTING, check=None, note=why, **kw)


# ---------------------------------------------------------------------------
# Statements and extraction
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Statement:
    """One checkable claim with its source reference.

    ``text`` is the evidence (quoted in the report). ``context`` is header text
    that qualifies it (table row/column, outcome title, section name): used for
    attributes, never quoted as evidence (as the chunk prefix, D18).
    The entity fields come from A (``Document.entities`` overlapping the span).
    """
    text: str
    doc_id: str
    where: str = ""                 # section path / registry field path
    context: str = ""
    trials: frozenset = frozenset()
    drugs: frozenset = frozenset()
    surface_drugs: frozenset = frozenset()
    doses: frozenset = frozenset()
    timepoints: frozenset = frozenset()   # A's TIMEPOINT norms ("P4W", "08:00")
    measure: frozenset | None = None      # set when a table cell was split by measure
    kind: str = "text"                    # "text" or "table" (a table cell)
    section_idx: int | None = None
    start: int | None = None
    end: int | None = None

    def ref(self) -> str:
        loc = f" {self.where}" if self.where else ""
        span = f" [{self.start}:{self.end}]" if self.start is not None else ""
        return f"{self.doc_id}{loc}{span}"


_PERIOD = re.compile(r"\bperiod\s*([12])\b", re.I)
# Crossover wording: "after 4 weeks with first medication" = Period 1 (HN-10, HN-13)
_PERIOD_WORDS = (
    (re.compile(r"\bfirst (?:medication|treatment|period)\b", re.I), "period 1"),
    (re.compile(r"\bsecond (?:medication|treatment|period)\b", re.I), "period 2"),
    (re.compile(r"(?<!from )\bbaseline\b", re.I), "baseline"),   # not "change from baseline"
)


def _periods(text: str) -> frozenset:
    found = {f"period {n}" for n in _PERIOD.findall(text)}
    found |= {label for rx, label in _PERIOD_WORDS if rx.search(text)}
    return frozenset(found)

_POPULATION = (
    (re.compile(r"\bmodified intent(?:ion)?[- ]to[- ]treat\b|\bmITT\b", re.I), "mITT"),
    (re.compile(r"\bintent(?:ion)?[- ]to[- ]treat\b|\bITT\b"), "ITT"),
    (re.compile(r"\bper[- ]protocol\b|\bPP population\b", re.I), "per protocol"),
    (re.compile(r"\bsafety (?:population|set|analysis)\b", re.I), "safety set"),
    (re.compile(r"\bat risk\b", re.I), "at risk"),
    (re.compile(r"\bper (?:sequence )?group\b|\bsequence group\b", re.I), "per group"),
    (re.compile(r"\bsub(?:set|group)\b|\bpost[- ]hoc\b", re.I), "subset"),
    (re.compile(r"\benrol(?:l)?(?:ment|led)\b", re.I), "all enrolled"),
)
_MEASURE = (
    (re.compile(r"\bsystolic\b", re.I), "systolic"),
    (re.compile(r"\bdiastolic\b", re.I), "diastolic"),
    (re.compile(r"\bstudy start\b|\bstart date\b|\bstartDateStruct\b", re.I), "study start"),
    (re.compile(r"\brecruit", re.I), "recruitment"),
    (re.compile(r"\b(?:percent(?:age)?|%) change\b", re.I), "percent change"),
    (re.compile(r"\bfinal values?\b", re.I), "final value"),
    (re.compile(r"\bmean diurnal\b", re.I), "mean diurnal"),
    (re.compile(r"\bSD\b|\b(?i:standard deviation)\b"), "SD"),   # "SD" case-sensitive, words not
    (re.compile(r"\bSE\b|\b(?i:standard error)\b"), "SE"),
    (re.compile(r"\bone[- ]sided\b", re.I), "one-sided"),
    (re.compile(r"\btwo[- ]sided\b|\b2[- ]sided\b", re.I), "two-sided"),
)
# What is measured. Used as a gate in cross_check: two statements about
# different quantities (IOP vs heart rate) are not about the same thing.
_QUANTITY = (
    (re.compile(r"\bdiastolic ocular perfusion pressure\b|\bDOPP\b", re.I), "DOPP"),
    (re.compile(r"(?<!diastolic )\bocular perfusion pressure\b|\bOPP\b", re.I), "OPP"),
    (re.compile(r"\bintraocular pressure\b|\bIOP\b", re.I), "IOP"),
    (re.compile(r"\bblood pressure\b|\bBP\b", re.I), "BP"),
    (re.compile(r"\bheart rate\b|\bpulse rate\b|\bHR\b", re.I), "HR"),
)

# Fallback timepoints, same norms as A (used only when A's entities are absent)
_DURATION = re.compile(r"\b(?:week|wk)\s*(\d+)\b|\b(\d+)[- ]?weeks?\b", re.I)
_DURATION_LONG = re.compile(r"\b(?:month)\s*(\d+)\b|\b(\d+)[- ]?months?\b|\b(\d+)[- ]?years?\b", re.I)
_AGE = re.compile(r"\bage[ds]?\b|\byears? old\b", re.I)
_CLOCK = re.compile(r"\b(\d{1,2})(?::(\d\d))?\s*(am|pm)\b", re.I)

_MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december".split(), 1)}
_DATE_ISO = re.compile(r"\b(19|20)(\d\d)-(\d\d)(?:-(\d\d))?\b")
_DATE_TEXT = re.compile(
    r"\b(" + "|".join(_MONTHS) + r"),?\s+(?:(\d{1,2})(?:st|nd|rd|th)?,?\s+)?((?:19|20)\d\d)\b", re.I)

# Spans that look like numbers but are not values (removed before reading values)
_NOT_VALUES = re.compile(
    r"\bNCT\d{8}\b"
    r"|\bperiod\s*\d\b"
    r"|\b\d{1,2}(?::\d\d)?\s*(?:am|pm)\b"
    r"|\b\d{1,2}:\d\d\b"
    r"|\b(?:week|wk|day|month|year)s?\s*\d+\b"
    r"|\b\d+[- ]?(?:weeks?|days?|months?|years?|hours?|h)\b"
    r"|(?<![\d.])0?\.\d+\s*%"                          # decimal < 1% = concentration (as A, D20)
    r"|\b\d+(?:\.\d+)?\s*(?:µg|μg|mcg|mg/ml|mg)(?!\w)"
    r"|\b\d+(?:\.\d+)?\s*%\s*CI\b"
    r"|\b[pP]\s*[=<>≤]\s*0?\.\d+"
    r"|\[\d+(?:\s*[,\u2013-]\s*\d+)*\]"                # citations "[12,13]"
    r"|\b(?:Tables?|Fig(?:ure)?s?)\.?\s*S?\d+(?:\s*(?:and|,)\s*S?\d+)*"   # "Table 3", "Tables 5 and 6"
    r"|\b\d+/\d+\b"                                     # fractions in formulas "1/3", "20/30" (Snellen)
    r"|\b\d{1,2}\.(?=\s+[a-z])|\(\d{1,2}\)(?=\s+[a-z])"   # list numbers "1. age", "(1) an age"
    r"|\bArm\s*\d+\b|\bgroup\s*[A-Z]\b|\b[12][- ]sided\b",
    re.I,
)
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")


def extract_values(text: str) -> tuple:
    """Numbers and dates in text order, each with its written precision."""
    text = text.replace("−", "-").replace("–", "-")   # minus sign, en dash
    found = []
    for m in _DATE_ISO.finditer(text):
        parts = (int(m.group(1) + m.group(2)), int(m.group(3))) + ((int(m.group(4)),) if m.group(4) else ())
        found.append((m.start(), Value("date", m.group(0), date=parts)))
    for m in _DATE_TEXT.finditer(text):
        parts = (int(m.group(3)), _MONTHS[m.group(1).lower()]) + ((int(m.group(2)),) if m.group(2) else ())
        found.append((m.start(), Value("date", m.group(0), date=parts)))
    masked = text
    for _, v in found:                                   # dates are not also numbers
        masked = masked.replace(v.raw, " " * len(v.raw), 1)
    masked = _NOT_VALUES.sub(lambda m: " " * len(m.group(0)), masked)
    for m in _NUMBER.finditer(masked):
        raw = m.group(0)
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        found.append((m.start(), Value("num", raw, number=Decimal(raw), decimals=decimals)))
    return tuple(v for _, v in sorted(found, key=lambda t: t[0]))


def _labels(patterns, text: str) -> frozenset:
    return frozenset(label for rx, label in patterns if rx.search(text))


def _fallback_timepoints(text: str) -> tuple[frozenset, frozenset]:
    durations = {f"P{a or b}W" for a, b in _DURATION.findall(text)}
    if not _AGE.search(text):                     # "45 to 75 years" is an age, not a timepoint
        for mo, mo2, yr in _DURATION_LONG.findall(text):
            durations.add(f"P{int(yr) * 12}M" if yr else f"P{mo or mo2}M")   # 5 years = P60M
    durations = frozenset(durations)
    clock = set()
    for h, mnt, ap in _CLOCK.findall(text):
        hour = int(h) % 12 + (12 if ap.lower() == "pm" else 0)
        clock.add(f"{hour:02d}:{mnt or '00'}")
    return durations, frozenset(clock)


def _cell_value(s: Statement) -> str:
    """For a table cell "Latanoprost, Period 1 (n=22): 74.77 (11.45)" the values are
    after the column label; "(n=22)" belongs to the label."""
    if s.kind == "table":
        m = _CELL_LABEL.match(s.text)
        if m:
            return s.text[m.end():]
    return s.text


def attributes_of(s: Statement) -> Attributes:
    """Attributes from A's entities on the statement + regexes over text and context.

    Values come from ``text`` only (context headers hold no evidence values).
    """
    both = f"{s.context} {s.text}"
    fb_dur, fb_clock = _fallback_timepoints(both)   # also reads headers ("Time frame: 4 weeks")
    durations = frozenset(t for t in s.timepoints if t.startswith("P")) | fb_dur
    clock = frozenset(t for t in s.timepoints if ":" in t) | fb_clock
    return Attributes(
        trials=s.trials,
        drugs=s.drugs,
        doses=s.doses,
        durations=durations,
        clock=clock,
        period=_periods(both),
        population=_labels(_POPULATION, both),
        measure=s.measure if s.measure is not None else _labels(_MEASURE, both),
        quantity=_labels(_QUANTITY, both),
        values=extract_values(_cell_value(s)),
        surface_drugs=s.surface_drugs,
    )


# ---------------------------------------------------------------------------
# From A's Document / Chunk to statements
# ---------------------------------------------------------------------------
_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z(])|\n+")
_ROW_LABEL = re.compile(r"\s*([^:;|]+?):\s+")          # "At baseline 8am: " at the start of a row
_CELL_LABEL = re.compile(r"\s*([^:;|]+?):\s+")         # "Latanoprost → Dorzolamide/Timolol: "
_ARROW = re.compile(r"\s*(?:→|->)\s*")
_P_VALUE = re.compile(r"\bp[- ]?value", re.I)


def _sentences(text: str):
    """(offset, piece, extra_context) for running text."""
    pos = 0
    for piece in _SPLIT.split(text):
        i = text.find(piece, pos)
        if i < 0 or not piece.strip():
            continue
        pos = i + len(piece)
        yield i, piece, ("", None), "", None


def _measures_in_order(text: str) -> list:
    hits = []
    for rx, label in _MEASURE:
        m = rx.search(text)
        if m:
            hits.append((m.start(), label))
    return [label for _, label in sorted(hits)]


# Registry result tables start with metadata rows that qualify every cell
_TABLE_META = re.compile(r"^(Type|Time frame|Measure|Dispersion|Unit|Description):\s", re.I)


def _table_cells(text: str, caption: str = "", header: str = ""):
    """(offset, cell, extra_context, column_label, column_offset) for a flattened table chunk.

    Format (JATS tables and registry results, D15): "Caption | Row label: Column: values;
    Column: values | ...". ``caption`` is the first part of the SECTION text, so a chunk
    that continues a table (no caption of its own) keeps every row (smoke run 21:26).
    Each cell becomes one statement; its row label and column label become context.
    A cell "a ± b / c ± d" under a caption naming two measures ("Systolic BP and
    diastolic BP") is split into one statement per measure, in caption order.
    P-value cells are statistics about a comparison, not findings: skipped.
    """
    rows, pos = [], 0
    for part in text.split(" | "):
        rows.append((pos, part))
        pos += len(part) + 3
    caption_measures = _measures_in_order(caption)
    for r_off, row in rows:
        if row.strip() == caption.strip() or _TABLE_META.match(row):
            continue                       # caption and metadata rows: context, not statements
        m = _ROW_LABEL.match(row)
        row_label, body_off = (m.group(1), m.end()) if m else ("", 0)
        c_pos = body_off
        for cell in row[body_off:].split("; "):
            in_row = row.find(cell, c_pos)
            c_off = r_off + in_row
            c_pos = in_row + len(cell)
            cm = _CELL_LABEL.match(cell)
            col = cm.group(1) if cm else ""
            col_off = c_off + cm.start(1) if cm else None
            if not cell.strip() or _P_VALUE.search(col) or _P_VALUE.search(row_label):
                continue
            ctx = " | ".join(x for x in (caption, header, row_label, col) if x)
            parts = cell[cm.end():].split(" / ") if cm else [cell]
            if len(parts) > 1 and len(parts) == len(caption_measures):
                v_pos = cm.end()
                for measure, part in zip(caption_measures, parts):
                    i = cell.find(part, v_pos)
                    v_pos = i + len(part)
                    yield c_off + i, part, (ctx, measure), col, col_off
            else:
                yield c_off, cell, (ctx, None), col, col_off


def _drugs_in_effect(col: str, period: frozenset, ents, col_lo: int) -> frozenset | None:
    """Crossover column "A → B": period 2 = drug B; period 1, baseline or no period
    stated = the group that started on A (as the registry names its groups, HN-08).

    Returns None when the column is not a sequence label (keep all entities).
    """
    pieces = _ARROW.split(col)
    if len(pieces) != 2:
        return None
    # No period stated (e.g. baseline characteristics table): the column is a
    # sequence GROUP, which the registry names after its first treatment (HN-08).
    which = 1 if "period 2" in period else 0
    lo = col_lo + col.find(pieces[which])
    hi = lo + len(pieces[which])
    return frozenset(e.norm for e in ents if e.label == "DRUG" and lo <= e.start and e.end <= hi)


def statements_from_chunk(doc, chunk) -> list[Statement]:
    """Split a chunk into statements (sentences, or table cells), attaching A's
    entities by offset.

    Uses only fields documented in the manual and seen in Store.search output:
    Document.entities / sections / subject_nct_ids, Entity(label, text, norm,
    section_idx, start, end), Section(name, path), Chunk(doc_id, section_idx,
    start, end, text, prefix).
    """
    section = doc.sections[chunk.section_idx]
    ents = [e for e in getattr(doc, "entities", ()) or ()
            if e.section_idx == chunk.section_idx and chunk.start <= e.start and e.end <= chunk.end]
    doc_trials = frozenset(getattr(doc, "subject_nct_ids", ()) or ()) \
        or frozenset(re.findall(r"NCT\d{8}", doc.doc_id))
    is_table = " | " in section.text
    if is_table:
        parts = section.text.split(" | ")
        caption = parts[0]
        # metadata rows qualify every cell; "Description" is free text naming several
        # measures ("systolic and diastolic BP"), so it is skipped, not copied into context
        header = "; ".join(x for x in parts[1:8]
                           if _TABLE_META.match(x) and not x.lower().startswith("description"))
        pieces = _table_cells(chunk.text, caption, header)
    else:
        pieces = _sentences(chunk.text)
    out = []
    for i, piece, (extra, measure), col, col_off in pieces:
        stripped = piece.strip()
        i += len(piece) - len(piece.lstrip())
        lo, hi = chunk.start + i, chunk.start + i + len(stripped)
        mine = [e for e in ents if lo <= e.start and e.end <= hi]
        pick = lambda *labels: frozenset(e.norm for e in mine if e.label in labels)
        context = f"{section.name} | {extra}" if extra else section.name
        drugs = pick("DRUG")
        if col:
            col_lo = chunk.start + col_off
            col_ents = [e for e in ents if col_lo <= e.start and e.end <= col_lo + len(col)]
            in_effect = _drugs_in_effect(col, _periods(context), col_ents, col_lo)
            if in_effect is not None:
                drugs = in_effect
            elif not drugs:
                drugs = frozenset(e.norm for e in col_ents if e.label == "DRUG")
        out.append(Statement(
            text=stripped, doc_id=doc.doc_id, where=getattr(section, "path", "") or section.name,
            context=context, trials=pick("NCT", "NCT_ID") or doc_trials, drugs=drugs,
            surface_drugs=frozenset(e.text.lower() for e in mine if e.label == "DRUG"),
            doses=pick("CONC", "CONCENTRATION"), timepoints=pick("TIMEPOINT"),
            measure=frozenset({measure}) if measure else None,
            kind="table" if is_table else "text",
            section_idx=chunk.section_idx, start=lo, end=hi,
        ))
    return out


# ---------------------------------------------------------------------------
# Pairing and report
# ---------------------------------------------------------------------------
_WORD = re.compile(r"[a-z][a-z/\-]+")
_STOP = frozenset("the and of in with for was were a an to at by on from or vs as is are".split())


def token_overlap(a: str, b: str) -> float:
    """Default topic gate: Jaccard of content words (numbers ignored)."""
    wa = {w for w in _WORD.findall(a.lower()) if w not in _STOP}
    wb = {w for w in _WORD.findall(b.lower()) if w not in _STOP}
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0


def focus(statements: Iterable[Statement], query: str) -> list[Statement]:
    """Keep statements that do not contradict what the query states.

    The query's attributes are read with the same extractors (quantity, measure,
    clock, period, drugs). A statement is kept if, for every attribute the query
    states, the statement either states the same or does not state it. So
    APPARENT pairs are look-alikes for THIS query, not every 8am-vs-12pm pair.
    Drugs: a statement's drug norm counts as named by the query if it occurs in
    the query text (the norms are A's, e.g. "dorzolamide/timolol").
    Durations are not used: "after 4 weeks" does not say which crossover period.
    Quantity is strict: if the query names one (BP), statements must name it (smoke
    run 21:32: eligibility criteria and recruitment dates passed a lenient filter).
    """
    stmts = list(statements)
    known = {d for s in stmts for d in s.drugs}
    ql = query.lower()
    q = attributes_of(Statement(query, doc_id="query"))
    q_drugs = frozenset(d for d in known if d in ql)
    checks = (("quantity", q.quantity), ("clock", q.clock), ("period", q.period))
    kept = []
    for s in stmts:
        a = attributes_of(s)
        if q.quantity and not a.quantity:
            continue        # the query names what is measured; the statement must name it too
        if any(qv and getattr(a, name) and not (qv & getattr(a, name)) for name, qv in checks):
            continue
        if _measure_clash(q.measure, a.measure):
            continue
        if q_drugs and a.drugs and not (q_drugs & a.drugs):
            continue
        kept.append(s)
    return kept


@dataclass(frozen=True)
class PairResult:
    a: Statement
    b: Statement
    verdict: Verdict


def compare(a: Statement, b: Statement, nli: NLIFn | None = None) -> PairResult:
    """One pair through the rule; NLI only if the pair has no comparable values."""
    aa, ab = attributes_of(a), attributes_of(b)
    nli_label, prob = None, 1.0
    # NLI is asked only when the numbers cannot settle it: no comparable values,
    # or values equal (words may still contradict). Differing values never go to NLI.
    if nli is not None and not _values_disagree(aa, ab)[0]:
        probs = nli(a.text, b.text)
        nli_label = max(probs, key=probs.get)
        prob = float(probs[nli_label])
    return PairResult(a, b, decide(aa, ab, nli_label, prob))


def cross_check(statements: Iterable[Statement], nli: NLIFn | None = None,
                topic: TopicFn = token_overlap, min_topic: float = 0.3) -> list[PairResult]:
    """Compare every pair that passes four gates:

    1. different document, or same document but a different field/section;
    2. not two table cells of the same document from different tables (a paper
       reports a quantity in one table; Table 2 vs Table 5 compares different
       quantities: smoke run 14 Dec, 24 false CONFLICTING);
    3. shares a trial or a drug;
    4. same quantity if both name one (IOP vs heart rate is not the same thing),
       and the topic score is at least ``min_topic``.

    ``min_topic`` is fixed before evaluation; change it only on the dev split.
    ``topic`` can be MiniLM cosine (C's semantic-similarity task) instead of
    token overlap.
    """
    stmts, seen = [], set()
    for s in statements:                     # overlapping chunks repeat the same span
        key = (s.doc_id, s.section_idx, s.start, s.end, s.text)
        if key not in seen:
            seen.add(key)
            stmts.append(s)
    results = []
    for a, b in itertools.combinations(stmts, 2):
        if a.doc_id == b.doc_id and a.where == b.where:
            continue
        if a.doc_id == b.doc_id and a.kind == b.kind == "table":
            continue
        if not ((a.trials & b.trials) or (a.drugs & b.drugs)):
            continue
        qa, qb = _labels(_QUANTITY, f"{a.context} {a.text}"), _labels(_QUANTITY, f"{b.context} {b.text}")
        if qa and qb and not (qa & qb):
            continue
        if topic(f"{a.context} {a.text}", f"{b.context} {b.text}") < min_topic:
            continue
        r = compare(a, b, nli)
        if r.verdict.label != NO_COMPARISON:
            results.append(r)
    return results


_QSTOP = frozenset("what which when where how were was did does the and for with from that this "
                   "trial trials study".split())


def query_overlap(query: str, text: str) -> int:
    """Shared content words, compared by their first 4 letters ("masked" ~ "masking")."""
    stems = lambda t: {w[:4] for w in re.findall(r"[a-z]{4,}", t.lower()) if w not in _QSTOP}
    return len(stems(query) & stems(text))


def find_missing(kept: list, query: str) -> list[str]:
    """MISSING (annotation rules §4): the query asks for a value no kept statement gives.

    1. The query names a quantity or measure, and no kept statement states a value.
    2. The query names a timepoint (weeks/months/years), statements with values
       state timepoints, and none matches (unanswerable queries: "at 5 years").
    """
    q = attributes_of(Statement(query, doc_id="query"))
    asked = sorted(q.quantity | q.measure)
    valued = [(s, attributes_of(s)) for s in kept]
    valued = [(s, a) for s, a in valued if a.values]
    if asked and not valued:
        return [f"No source states a value for {', '.join(asked)} matching this query."]
    if q.durations and valued:
        stated = set().union(*(a.durations for _, a in valued))
        if stated and not (stated & q.durations):
            return [f"No value at {', '.join(sorted(q.durations))}; the sources report "
                    f"{', '.join(sorted(stated))}."]
    return []


def examine(statements: Iterable[Statement], query: str, nli: NLIFn | None = None,
            missing: Iterable[str] = (), nli_candidates: int = 20) -> "EvidenceReport":
    """E for one query: focus, compare, find what is missing, sort into buckets.

    * Values: every pair of kept statements, decided by rule. No topic gate
      (min_topic = 0): after ``focus`` the query defines the topic (smoke run
      21:32: the token-overlap gate blocked every registry-vs-paper cell pair).
    * NLI (if given, and only if the query asks no value: for value questions NLI
      on method sentences produced false contradictions): only among the ``nli_candidates`` statements that share the
      most content words with the query, so a text-only query (HN-09 "masked?")
      costs at most 20*19/2 = 190 NLI calls, not one per pair of 600 statements.
    """
    kept = focus(statements, query)
    q = attributes_of(Statement(query, doc_id="query"))
    by_key = {}
    # Numbers are compared only if the query asks for a value, and only between
    # result statements: table cells (registry results, paper tables) or prose
    # reporting "mean ± spread". Prose numbers are mostly formulas, durations and
    # list items ("5-minute rest" vs "Table 4": smoke run 22:28).
    if q.quantity or q.measure:
        results = [s for s in kept if s.kind == "table" or "\u00b1" in s.text]
        for p in cross_check(results, nli=None, min_topic=0.0):
            by_key[(p.a.ref(), p.b.ref())] = p
    if nli is not None and not (q.quantity or q.measure):   # value questions: numbers decide (smoke 23:33)
        scored = sorted(((query_overlap(query, f"{s.context} {s.text}"), i, s) for i, s in enumerate(kept)),
                        key=lambda t: (-t[0], t[1]))
        cands = [s for score, _, s in scored[:nli_candidates] if score > 0]
        for p in cross_check(cands, nli=nli, min_topic=0.0):
            if p.verdict.basis == "nli":                # text pairs only; numbers were handled above
                by_key[(p.a.ref(), p.b.ref())] = p
    return EvidenceReport.from_pairs(list(by_key.values()), [*missing, *find_missing(kept, query)])


@dataclass
class EvidenceReport:
    """The brief's separation (§4E): supported, conflicting, apparent, inference, missing.

    Every item carries source references (doc id + field/section + span).
    """
    supported: list = field(default_factory=list)     # PairResult with AGREE, or (Statement, note)
    conflicting: list = field(default_factory=list)
    apparent: list = field(default_factory=list)
    inference: list = field(default_factory=list)
    missing: list = field(default_factory=list)       # str: what was asked and not found

    @classmethod
    def from_pairs(cls, pairs: Iterable[PairResult], missing: Iterable[str] = ()) -> "EvidenceReport":
        rep = cls(missing=list(missing))
        bucket = {AGREE: rep.supported, CONFLICTING: rep.conflicting,
                  APPARENT: rep.apparent, INFERENCE: rep.inference}
        for p in pairs:
            if p.verdict.label in bucket:
                bucket[p.verdict.label].append(p)
        return rep

    def to_markdown(self) -> str:
        from parallax.reasoning.uncertainty import assess   # D5; imported here to avoid a cycle

        def pair_lines(items):
            lines = []
            for p in items:
                v = p.verdict
                unc = f"rule (check {v.check})" if v.basis == "values" else f"NLI p = {v.confidence:.2f}"
                term = " · names resolved (TERM)" if v.term_resolved else ""
                u = assess(p)
                lines.append(f"- **{v.full_label}**: {v.note} · decided by {unc}{term} · "
                             f"uncertainty **{u.level}**\n"
                             f"  - \"{p.a.text}\" — {p.a.ref()}\n"
                             f"  - \"{p.b.text}\" — {p.b.ref()}")
            return lines or ["- none"]

        out = ["### Supported (sources agree)", *pair_lines(self.supported),
               "### Conflicting evidence", *pair_lines(self.conflicting),
               "### Apparent differences (explained)", *pair_lines(self.apparent),
               "### Inferences (a needed detail is not stated)", *pair_lines(self.inference),
               "### Missing", *([f"- {m}" for m in self.missing] or ["- none"]),
               "### Uncertainty", *self._uncertainty_lines(assess)]
        return "\n".join(out)

    def all_pairs(self) -> list:
        return [*self.supported, *self.conflicting, *self.apparent, *self.inference]

    def _uncertainty_lines(self, assess) -> list:
        """Counts per level, then the reasons for every medium/high item."""
        assessed = [(p, assess(p)) for p in self.all_pairs()]
        if not assessed:
            return ["- nothing compared"]
        counts = {lvl: sum(u.level == lvl for _, u in assessed) for lvl in ("low", "medium", "high")}
        lines = [f"- low {counts['low']} · medium {counts['medium']} · high {counts['high']}"]
        for p, u in assessed:
            if u.level != "low":
                lines.append(f"- {u.level}: {p.verdict.full_label} {p.a.doc_id} vs {p.b.doc_id}: "
                             f"{'; '.join(u.reasons)}")
        return lines
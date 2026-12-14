"""Rule-based entity extraction: drugs (gazetteer), concentrations, NCT IDs, timepoints.

Why rules, not a model: every entity here has a closed vocabulary (drug names)
or a fixed surface pattern (NCT IDs, "0.005%", "week 12", "8am"). Rules are
exact, explainable and checkable against independent lists (registry
interventions, openFDA brand/generic names). Transformer tasks are in C.

Every entity is an exact span: doc.sections[i].text[start:end] == entity.text,
enforced by Document.validate().
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from parallax.schema import Document, Entity

# ---------- gazetteer ----------

@dataclass
class Gazetteer:
    """surface form (lower case) -> canonical generic name, plus where it came from."""
    norm: dict[str, str] = field(default_factory=dict)
    source: dict[str, str] = field(default_factory=dict)

    def add(self, surface: str, canonical: str, source: str) -> None:
        s = _clean_name(surface)
        c = _clean_name(canonical)
        if len(s) < 4 or not c:      # too short to match safely ("PQ", "BAK")
            return
        self.norm.setdefault(s, c)    # first source wins; seeds are added first
        self.source.setdefault(s, source)

    def pattern(self) -> re.Pattern:
        # Longest names first, so "dorzolamide/timolol" wins over "dorzolamide".
        names = sorted(self.norm, key=len, reverse=True)
        alternation = "|".join(re.escape(n) for n in names)
        return re.compile(rf"(?<![\w-])(?:{alternation})(?![\w-])", re.IGNORECASE)


_DOSE_WORDS = re.compile(
    r"\b(ophthalmic|solution|suspension|emulsion|eye ?drops?|gel|ointment|tablets?|"
    r"implant|intracameral|preservative[- ]free|sterile|hydrochloride|maleate|tartrate)\b", re.I)
_CONC = re.compile(r"\d+(?:\.\d+)?\s?(?:%|mg/ml|mg|µg|μg|mcg)", re.I)


def _clean_name(name: str) -> str:
    """'Timolol Maleate 0.5% Ophthalmic Solution' -> 'timolol'."""
    name = _CONC.sub(" ", name)
    name = _DOSE_WORDS.sub(" ", name)
    name = re.sub(r"\s*/\s*", "/", name)          # "dorzolamide / timolol" -> "dorzolamide/timolol"
    name = re.sub(r"\s+and\s+", "/", name, flags=re.I)
    return re.sub(r"\s+", " ", name).strip(" ,.;()").lower()


NON_DRUGS = {"placebo", "vehicle", "artificial tears", "saline", "lubricant", "no treatment"}


def build_gazetteer(seed_generics: list[str], registry_docs: list[Document] = (),
                    openfda_dir: str | Path | None = None) -> Gazetteer:
    """Three sources, in priority order:
    1. seed generics (the feasibility target list): each maps to itself
    2. openFDA labels: every brand_name maps to its generic_name
    3. registry interventions: name and otherNames map to the intervention name
    """
    g = Gazetteer()
    for name in seed_generics:
        g.add(name, name, "seed")

    if openfda_dir:
        for path in Path(openfda_dir).glob("*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            labels = data.get("results", [data]) if isinstance(data, dict) else data
            for label in labels:
                ofda = label.get("openfda", {})
                generics = ofda.get("generic_name", [])
                if len(generics) != 1:
                    continue  # ambiguous label: skip rather than guess
                generic = generics[0]
                g.add(generic, generic, "openfda")
                for brand in ofda.get("brand_name", []):
                    g.add(brand, generic, "openfda")

    for d in registry_docs:
        for iv in d.meta.get("interventions", []):
            if iv.get("type") not in ("DRUG", "COMBINATION_PRODUCT", "BIOLOGICAL"):
                continue
            canonical = iv.get("name", "")
            if _clean_name(canonical) in NON_DRUGS:
                continue
            g.add(canonical, canonical, f"registry:{d.doc_id}")
            for other in iv.get("other_names", []):
                g.add(other, canonical, f"registry:{d.doc_id}")
    for nd in NON_DRUGS:
        g.norm.pop(nd, None)
        g.source.pop(nd, None)
    return g


# ---------- patterns ----------

NCT_RE = re.compile(r"\bNCT\d{8}\b")
# 0.005%, 2 %, 10 µg, 10 μg (Greek mu and micro sign both occur), 0.1 mg/mL
CONC_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s?(?:%|mg/m[lL]|µg|μg|mcg|mg)(?![\w])")
# Durations: "week 12", "12 weeks", "4-week", "month 3", "day 1"; clock: "8am", "8:00 AM", "16pm"
_UNIT = r"(day|week|month|year)s?"
DUR_AFTER = re.compile(r"\b(day|week|month)s?\s?(\d+)\b", re.I)  # week 12 ("year 2" too rare/ambiguous)
DUR_BEFORE = re.compile(rf"\b(\d+)[\s-]{_UNIT}\b", re.I)        # 12 weeks, 4-week
CLOCK = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s?([ap])(?:m|\.m\.)(?![\w])", re.I)

_ISO_UNIT = {"day": "D", "week": "W", "month": "M", "year": "Y"}


def _clock_norm(h: int, m: int, ampm: str) -> str:
    """'8am' -> '08:00'; '4 PM' -> '16:00'; '16pm' (source typo) -> '16:00'."""
    if ampm.lower() == "p" and h < 12:
        h += 12
    if ampm.lower() == "a" and h == 12:
        h = 0
    return f"{h:02d}:{m:02d}"


def _conc_norm(text: str) -> str:
    t = text.replace(" ", "").replace("μ", "µ").replace("mcg", "µg")
    return t.replace("mg/mL", "mg/ml")


def _spans(pattern: re.Pattern, text: str):
    for m in pattern.finditer(text):
        yield m


_SALT_GAP = re.compile(r"\s*(?:maleate|tartrate|hydrochloride|hcl|sodium|phosphate)?\s*", re.I)


def _is_concentration(m: re.Match, text: str, drug_ends: list[int]) -> bool:
    """A mass unit is always a dose. A percentage is a concentration only when it
    follows a drug name closely ("latanoprost 0.005%", "dorzolamide 2%/timolol")
    or is below 1% (eye-drop strengths); "80% power" or "13.1% reduction" are not."""
    if not m.group().rstrip().endswith("%"):
        return True
    number = re.match(r"\d+(?:\.\d+)?", m.group()).group()
    # directly after a drug name, allowing only a salt word in between
    right_after_drug = any(0 <= m.start() - end <= 25 and _SALT_GAP.fullmatch(text[end:m.start()])
                           for end in drug_ends)
    return right_after_drug or ("." in number and float(number) < 1)


def _is_age(m: re.Match, text: str) -> bool:
    """'Minimum age: 45 Years', 'aged 60 years', '45 years old' are ages, not timepoints."""
    before = text[max(0, m.start() - 30):m.start()].lower()
    after = text[m.end():m.end() + 4].lower()
    return "age" in before or after.startswith(" old")


# ---------- extraction ----------

def extract_section(text: str, idx: int, gaz_pattern: re.Pattern | None, gaz: Gazetteer | None) -> list[Entity]:
    found: list[Entity] = []
    taken: list[tuple[int, int]] = []   # no two entities overlap

    def add(label: str, start: int, end: int, norm: str) -> None:
        if any(s < end and start < e for s, e in taken):
            return
        taken.append((start, end))
        found.append(Entity(label, text[start:end], norm, idx, start, end))

    for m in _spans(NCT_RE, text):
        add("NCT_ID", m.start(), m.end(), m.group())
    if gaz_pattern is not None:
        for m in gaz_pattern.finditer(text):
            add("DRUG", m.start(), m.end(), gaz.norm[_clean_name(m.group())] if _clean_name(m.group()) in gaz.norm else m.group().lower())
    drug_ends = [e.end for e in found if e.label == "DRUG"]
    for m in _spans(CONC_RE, text):
        if _is_concentration(m, text, drug_ends):
            add("CONCENTRATION", m.start(), m.end(), _conc_norm(m.group()))
    for m in _spans(DUR_AFTER, text):
        add("TIMEPOINT", m.start(), m.end(), f"P{m.group(2)}{_ISO_UNIT[m.group(1).lower()]}")
    for m in _spans(DUR_BEFORE, text):
        if not _is_age(m, text):
            add("TIMEPOINT", m.start(), m.end(), f"P{m.group(1)}{_ISO_UNIT[m.group(2).lower()]}")
    for m in _spans(CLOCK, text):
        h, mins = int(m.group(1)), int(m.group(2) or 0)
        if h <= 24 and mins < 60:
            add("TIMEPOINT", m.start(), m.end(), _clock_norm(h, mins, m.group(3)))
    return sorted(found, key=lambda e: e.start)


def extract_entities(doc: Document, gaz: Gazetteer | None = None) -> Document:
    """Fill doc.entities in place and re-validate every span."""
    pattern = gaz.pattern() if gaz and gaz.norm else None
    doc.entities = [e for i, s in enumerate(doc.sections) for e in extract_section(s.text, i, pattern, gaz)]
    doc.validate()
    return doc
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
    # Audit trail for registry forms (D20 revised, failure log F-ENT):
    rejected: dict[str, str] = field(default_factory=dict)   # form -> registry doc that listed it
    synonyms: dict[str, str] = field(default_factory=dict)   # forms kept by rule (c) -> canonical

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
    """'Timolol Maleate 0.5% Ophthalmic Solution' -> 'timolol'; 'Xalatan®' -> 'xalatan'."""
    name = re.sub(r"[®™©]", "", name)              # trademark signs split one brand into several forms (F-18)
    name = _CONC.sub(" ", name)
    name = _DOSE_WORDS.sub(" ", name)
    name = re.sub(r"\s*/\s*", "/", name)          # "dorzolamide / timolol" -> "dorzolamide/timolol"
    name = re.sub(r"\s+and\s+", "/", name, flags=re.I)
    return re.sub(r"\s+", " ", name).strip(" ,.;()").lower()


NON_DRUGS = {"placebo", "vehicle", "artificial tears", "saline", "lubricant", "no treatment"}

# Registry free text is not a controlled vocabulary (failure log: "glaucoma", "drops",
# "group" were entered as drug names). A registry form must pass one of three rules:
#   (a) it contains a KNOWN generic (the 11 seed generics) as a whole word
#   (b) it is a product code: letters then digits ("ar-13324", "de-117")
#   (c) it is listed as a synonym in an intervention that passes (a) or (b),
#       and it is not on this stop-list. Every (c) form is printed for audit.
REGISTRY_STOP = {"group", "control", "fixed combination", "combination", "standard of care",
                 "treatment", "drops", "glaucoma", "oral",
                 # added from the rule-(c) audit of 14 Dec: generic, a drug class, or mapped wrongly
                 "glaucoma drops", "habitual prostaglandin monotherapy", "prostaglandin analogue",
                 "rho-kinase inhibitor", "timol", "gen teal mild"}
_PRODUCT_CODE = re.compile(r"[a-z]{1,5}-?\d{2,6}[a-z]?")


def _known_generic_pattern(g: Gazetteer) -> re.Pattern | None:
    """Whole-word pattern for the known generics = the seed list (the 11 target generics).
    openFDA generic names are NOT used: they carry salts, dosage forms and typos
    ('timolol forming', 'travoprost usp', 'tafluprost opthalmic'), which then counted
    as generics of their own and were never reduced (F-19). openFDA was fetched for
    the seed generics only (D19), so every openFDA name contains one of them.
    Without seeds (unit tests), fall back to openFDA generics."""
    sources = ("seed",) if any(v == "seed" for v in g.source.values()) else ("openfda",)
    parts = {p.strip() for s, c in g.norm.items() if g.source[s] in sources
             for p in re.split(r"[/,;]", c) if p.strip()}   # openFDA lists combos with commas (F-18)
    if not parts:
        return None
    alternation = "|".join(re.escape(p) for p in sorted(parts, key=len, reverse=True))
    return re.compile(rf"\b(?:{alternation})\b")


_KEEP_OWN_NORM = re.compile(r"\b(vehicle|placebo)\b")


def _reduce_to_generics(name: str, known: re.Pattern | None) -> str:
    """Norm = the known generics a name contains, sorted and joined with '/' (F-18):
    'latanoprost (xalatan' -> 'latanoprost'; 'fixed combination of brimonidine timolol'
    -> 'brimonidine/timolol'. Names with no known generic (product codes) stay as they are.
    A vehicle or placebo is not the drug it carries: 'latanoprost vehicle' keeps its own norm."""
    if known is None or _KEEP_OWN_NORM.search(name):
        return name
    found = sorted({m.group() for m in known.finditer(name)})
    return "/".join(found) if found else name


def _names_a_drug(form: str, known: re.Pattern | None) -> bool:
    """Rules (a) and (b) on a cleaned form."""
    return bool(_PRODUCT_CODE.fullmatch(form) or (known is not None and known.search(form)))


def build_gazetteer(seed_generics: list[str], registry_docs: list[Document] = (),
                    openfda_dir: str | Path | None = None) -> Gazetteer:
    """Three sources, in priority order:
    1. seed generics (the feasibility target list): each maps to itself
    2. openFDA labels: every brand_name maps to its generic_name
    3. registry interventions, filtered by rules (a)-(c) above.
    Every norm is then reduced to the known generics it names (F-18), so brand,
    salt, dosing and combination spellings of one drug share one norm. A registry
    intervention's norm is the union of known generics over all its drug names
    (so "AR-13324" listed with "Netarsudil" -> netarsudil), else its first anchor.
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

    known = _known_generic_pattern(g)   # built BEFORE registry forms, so they cannot vouch for themselves
    for s_ in g.norm:                   # one spelling per combination: 'brinzolamide/brimonidine' -> sorted
        g.norm[s_] = _reduce_to_generics(g.norm[s_], known)
    for d in registry_docs:
        for iv in d.meta.get("interventions", []):
            if iv.get("type") not in ("DRUG", "COMBINATION_PRODUCT", "BIOLOGICAL"):
                continue
            forms = [_clean_name(n) for n in [iv.get("name", "")] + list(iv.get("other_names", []))]
            forms = [f for f in forms if f and f not in NON_DRUGS]
            anchors = [f for f in forms if _names_a_drug(f, known)]
            src = f"registry:{d.doc_id}"
            if not anchors:                       # no known drug anywhere: reject every form
                for f in forms:
                    g.rejected.setdefault(f, d.doc_id)
                continue
            # Norm = UNION of known generics over all the intervention's drug names: PRO-122
            # lists "timolol 0.5%", "brimonidine 0.2%", "dorzolamide 2%" as separate names (F-18).
            # A vehicle/placebo intervention keeps its own name (it is not the drug it carries).
            own = [a for a in anchors if _KEEP_OWN_NORM.search(a)]
            found = sorted({m.group() for a in anchors for m in known.finditer(a)}) if known else []
            canonical = own[0] if own else ("/".join(found) if found else anchors[0])
            for f in forms:
                if _names_a_drug(f, known):       # rules (a), (b)
                    g.add(f, canonical, src)
                elif f in REGISTRY_STOP:
                    g.rejected.setdefault(f, d.doc_id)
                else:                             # rule (c): synonym of a real drug
                    is_new = f not in g.norm
                    g.add(f, canonical, src)
                    if is_new and f in g.norm:
                        g.synonyms[f] = g.norm[f]
    for nd in NON_DRUGS:
        g.norm.pop(nd, None)
        g.source.pop(nd, None)
    for f in [f for f in g.rejected if f in g.norm]:   # rejected in one record, kept in another
        del g.rejected[f]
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
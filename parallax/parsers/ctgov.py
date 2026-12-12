"""Parse one ClinicalTrials.gov API v2 study record (JSON) into a Document.

Design rules
- One Section per addressable unit, with its exact JSON path, so any gold number
  can be checked by script against the field it came from.
- Values are kept as the strings the registry stores ("13.50" stays "13.50"):
  annotation rule 6 needs the original precision.
- Text is kept as written, including Markdown escapes ("\\>5 dB") and typos
  ("16pm"): evidence spans must match the source.
- Personal contact data (pointOfContact email/phone, site zip codes, coordinates)
  is never parsed: the brief forbids identifiable personal data.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from parallax.schema import Document, Section, normalize_text

NCT_IN_TEXT = re.compile(r"\bNCT\d{8}\b")
LICENSE = "ClinicalTrials.gov terms and conditions"  # TODO: confirm exact wording for the report


# ---------- small helpers ----------

def _str(value) -> str:
    """Registry values are mostly strings, but some are ints (enrollment count) or bools."""
    return "" if value is None else str(value)


def _join(*parts: str, sep: str = " | ") -> str:
    """Join the non-empty parts. Keeps templates free of dangling separators."""
    return sep.join(p for p in parts if p)


def _labelled(label: str, value) -> str:
    """'Label: value', or '' when the value is missing, so _join drops it."""
    v = _str(value)
    return f"{label}: {v}" if v else ""


def _add(sections: list[Section], name: str, path: str, kind: str, text: str) -> None:
    """Normalise once and add the section; empty fields produce no section."""
    text = normalize_text(text)
    if text:
        sections.append(Section(name=name, path=path, kind=kind, text=text))


# ---------- results tables ----------

def flatten_measure(m: dict, groups: list[dict], denoms: list[dict]) -> str:
    """Turn one outcome or baseline measure (a nested table) into one line of text.

    groups and denoms are passed in because their location differs: outcome
    measures carry their own, baseline measures share the module-level ones.
    Measurements refer to arms only by groupId, so both lookups are needed to
    write "Latanoprost, Period 1 (n=22): 13.72 (2.93)".
    """
    arm = {g["id"]: g.get("title", g["id"]) for g in groups}

    # n per arm from the first denominator row (normally units = "Participants").
    n, n_units = {}, ""
    if denoms:
        n_units = denoms[0].get("units", "")
        n = {c["groupId"]: _str(c.get("value")) for c in denoms[0].get("counts", [])}

    header = _join(
        m.get("title", ""),
        _labelled("Type", m.get("type")),
        _labelled("Time frame", m.get("timeFrame")),
        _labelled("Measure", m.get("paramType")),
        _labelled("Dispersion", m.get("dispersionType")),
        _labelled("Unit", m.get("unitOfMeasure")),
        _labelled("Description", m.get("description")),
        _labelled("Population", m.get("populationDescription")),
        _labelled("Denominator units", n_units if n_units != "Participants" else ""),
    )

    rows = []
    for cls in m.get("classes", []):
        for cat in cls.get("categories", []):
            # Either level may carry the label: outcome classes hold timepoints
            # ("IOP at 8am"), baseline categories hold values ("Female").
            label = _join(cls.get("title", ""), cat.get("title", ""), sep=" ")
            cells = []
            for meas in cat.get("measurements", []):
                gid = meas.get("groupId", "")
                cell = arm.get(gid, gid)
                if n.get(gid):
                    cell += f" (n={n[gid]})"
                cell += f": {_str(meas.get('value'))}"
                if meas.get("spread"):
                    cell += f" ({meas['spread']})"
                if meas.get("lowerLimit") or meas.get("upperLimit"):
                    cell += f" [{_str(meas.get('lowerLimit'))} to {_str(meas.get('upperLimit'))}]"
                cells.append(cell)
            rows.append(f"{label}: " + "; ".join(cells) if label else "; ".join(cells))

    analyses = []
    for a in m.get("analyses", []):
        compared = " vs ".join(arm.get(g, g) for g in a.get("groupIds", []))
        ci = ""
        if a.get("ciLowerLimit") or a.get("ciUpperLimit"):
            pct = a.get("ciPctValue", "")
            ci = f"{pct + '% ' if pct else ''}CI {_str(a.get('ciLowerLimit'))} to {_str(a.get('ciUpperLimit'))}"
        estimate = _join(_str(a.get("paramType")), _str(a.get("paramValue")), sep=" ")
        analyses.append("Analysis: " + _join(
            compared,
            _str(a.get("statisticalMethod")),
            estimate,
            ci,
            _labelled("p", a.get("pValue")).replace("p: ", "p="),
            _labelled("Non-inferiority", a.get("nonInferiorityComment")),
            sep=", ",
        ))

    return _join(header, *rows, *analyses)


def _flatten_flow(module: dict) -> str:
    """Participant flow milestones: 'Overall Study: STARTED: Latanoprost 22; ...'."""
    arm = {g["id"]: g.get("title", g["id"]) for g in module.get("groups", [])}
    parts = []
    for period in module.get("periods", []):
        for ms in period.get("milestones", []):
            counts = "; ".join(
                f"{arm.get(a['groupId'], a['groupId'])} {_str(a.get('numSubjects'))}"
                for a in ms.get("achievements", [])
            )
            parts.append(f"{period.get('title', '')}: {ms.get('type', '')}: {counts}")
    return _join(*parts)


def _flatten_adverse(module: dict) -> str:
    """Adverse-event totals per group, then each event term with per-group counts.

    NOTE: the event-list structure (seriousEvents/otherEvents) is not present in
    the NCT01175902 test record; verify on a record that has events.
    """
    arm = {g["id"]: g.get("title", g["id"]) for g in module.get("eventGroups", [])}
    totals = [
        f"{g.get('title', g['id'])}: serious {_str(g.get('seriousNumAffected'))}/{_str(g.get('seriousNumAtRisk'))}, "
        f"other {_str(g.get('otherNumAffected'))}/{_str(g.get('otherNumAtRisk'))}"
        for g in module.get("eventGroups", [])
    ]
    events = []
    for key, kind in (("seriousEvents", "Serious"), ("otherEvents", "Other")):
        for ev in module.get(key, []):
            stats = "; ".join(
                f"{arm.get(s.get('groupId'), s.get('groupId'))} {_str(s.get('numAffected'))}/{_str(s.get('numAtRisk'))}"
                for s in ev.get("stats", [])
            )
            events.append(f"{kind} event: {ev.get('term', '')} ({ev.get('organSystem', '')}): {stats}")
    return _join(_labelled("Time frame", module.get("timeFrame")), *totals, *events)


# ---------- main entry point ----------

def parse_ctgov(data: dict, source_path: str = "") -> Document:
    ps = data.get("protocolSection", {})
    rs = data.get("resultsSection", {})

    ident = ps.get("identificationModule", {})
    nct = ident.get("nctId")
    if not nct:
        raise ValueError(f"{source_path or 'record'}: no protocolSection.identificationModule.nctId")

    P = "protocolSection"
    R = "resultsSection"
    sections: list[Section] = []

    # Identification: puts the NCT ID itself into searchable text, so an exact
    # ID query can match the registry record lexically.
    _add(sections, "Identification", f"{P}.identificationModule", "registry_field", _join(
        nct,
        _labelled("Acronym", ident.get("acronym")),
        _labelled("Org study ID", ident.get("orgStudyIdInfo", {}).get("id")),
        _labelled("Organization", ident.get("organization", {}).get("fullName")),
    ))
    _add(sections, "Brief title", f"{P}.identificationModule.briefTitle", "title", ident.get("briefTitle", ""))
    _add(sections, "Official title", f"{P}.identificationModule.officialTitle", "title", ident.get("officialTitle", ""))

    # Status and dates. Several different "dates" live here; keeping their names
    # in the text is what lets PERIOD questions be answered correctly (HN-02).
    status = ps.get("statusModule", {})

    def _date(key: str) -> str:
        struct = status.get(key, {})
        d, t = struct.get("date", ""), struct.get("type", "")
        return f"{d} ({t})" if d and t else d

    _add(sections, "Status and dates", f"{P}.statusModule", "registry_field", _join(
        _labelled("Overall status", status.get("overallStatus")),
        _labelled("Study start", _date("startDateStruct")),
        _labelled("Primary completion", _date("primaryCompletionDateStruct")),
        _labelled("Study completion", _date("completionDateStruct")),
        _labelled("First posted", _date("studyFirstPostDateStruct")),
        _labelled("Results first posted", _date("resultsFirstPostDateStruct")),
    ))

    sponsor = ps.get("sponsorCollaboratorsModule", {})
    _add(sections, "Sponsor", f"{P}.sponsorCollaboratorsModule", "registry_field", _join(
        _labelled("Lead sponsor", sponsor.get("leadSponsor", {}).get("name")),
        _labelled("Collaborators", ", ".join(c.get("name", "") for c in sponsor.get("collaborators", []))),
    ))

    desc = ps.get("descriptionModule", {})
    _add(sections, "Brief summary", f"{P}.descriptionModule.briefSummary", "body", desc.get("briefSummary", ""))
    _add(sections, "Detailed description", f"{P}.descriptionModule.detailedDescription", "body",
         desc.get("detailedDescription", ""))

    cond = ps.get("conditionsModule", {})
    _add(sections, "Conditions", f"{P}.conditionsModule", "registry_field", _join(
        _labelled("Conditions", "; ".join(cond.get("conditions", []))),
        _labelled("Keywords", "; ".join(cond.get("keywords", []))),
    ))

    design = ps.get("designModule", {})
    info = design.get("designInfo", {})
    enrol = design.get("enrollmentInfo", {})
    enrol_text = _str(enrol.get("count")) + (f" ({enrol['type']})" if enrol.get("type") else "")
    _add(sections, "Design", f"{P}.designModule", "registry_field", _join(
        _labelled("Study type", design.get("studyType")),
        _labelled("Phases", ", ".join(design.get("phases", []))),
        _labelled("Allocation", info.get("allocation")),
        _labelled("Intervention model", info.get("interventionModel")),
        _labelled("Primary purpose", info.get("primaryPurpose")),
        _labelled("Masking", info.get("maskingInfo", {}).get("masking")),
        _labelled("Enrollment", enrol_text),
    ))

    arms = ps.get("armsInterventionsModule", {})
    for i, g in enumerate(arms.get("armGroups", [])):
        _add(sections, f"Arm: {g.get('label', '')}", f"{P}.armsInterventionsModule.armGroups[{i}]",
             "registry_field", _join(
                 g.get("label", "") + (f" ({g['type']})" if g.get("type") else ""),
                 g.get("description", ""),
                 _labelled("Interventions", ", ".join(g.get("interventionNames", []))),
             ))
    for i, iv in enumerate(arms.get("interventions", [])):
        _add(sections, f"Intervention: {iv.get('name', '')}", f"{P}.armsInterventionsModule.interventions[{i}]",
             "registry_field", _join(
                 f"{iv.get('type', '')}: {iv.get('name', '')}",
                 _labelled("Other names", ", ".join(iv.get("otherNames", []))),
                 iv.get("description", ""),
                 _labelled("Arms", ", ".join(iv.get("armGroupLabels", []))),
             ))

    # Registered (planned) outcomes: compared with reported outcomes in multi-hop queries.
    outcomes = ps.get("outcomesModule", {})
    for key, label in (("primaryOutcomes", "Primary"), ("secondaryOutcomes", "Secondary"), ("otherOutcomes", "Other")):
        for i, o in enumerate(outcomes.get(key, [])):
            _add(sections, f"Registered {label.lower()} outcome", f"{P}.outcomesModule.{key}[{i}]",
                 "registry_field", _join(
                     f"Registered {label.lower()} outcome: {o.get('measure', '')}",
                     o.get("description", ""),
                     _labelled("Time frame", o.get("timeFrame")),
                 ))

    elig = ps.get("eligibilityModule", {})
    _add(sections, "Eligibility criteria", f"{P}.eligibilityModule.eligibilityCriteria", "registry_field",
         elig.get("eligibilityCriteria", ""))
    _add(sections, "Eligibility summary", f"{P}.eligibilityModule", "registry_field", _join(
        _labelled("Sex", elig.get("sex")),
        _labelled("Minimum age", elig.get("minimumAge")),
        _labelled("Maximum age", elig.get("maximumAge")),
        _labelled("Healthy volunteers", elig.get("healthyVolunteers")),
    ))

    # Locations: facility, city, country only (no zip, no coordinates, no contacts).
    locs = ps.get("contactsLocationsModule", {}).get("locations", [])
    _add(sections, "Locations", f"{P}.contactsLocationsModule.locations", "registry_field", "; ".join(
        _join(l.get("facility", ""), l.get("city", ""), l.get("country", ""), sep=", ") for l in locs
    ))

    # ----- results -----
    flow = rs.get("participantFlowModule", {})
    _add(sections, "Recruitment details", f"{R}.participantFlowModule.recruitmentDetails", "registry_field",
         flow.get("recruitmentDetails", ""))
    _add(sections, "Pre-assignment details", f"{R}.participantFlowModule.preAssignmentDetails", "registry_field",
         flow.get("preAssignmentDetails", ""))
    _add(sections, "Participant flow", f"{R}.participantFlowModule.periods", "registry_field", _flatten_flow(flow))

    base = rs.get("baselineCharacteristicsModule", {})
    for i, m in enumerate(base.get("measures", [])):
        _add(sections, f"Baseline: {m.get('title', '')}", f"{R}.baselineCharacteristicsModule.measures[{i}]",
             "baseline_measure", flatten_measure(m, base.get("groups", []), base.get("denoms", [])))

    for i, m in enumerate(rs.get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])):
        _add(sections, m.get("title", f"Outcome measure {i}"), f"{R}.outcomeMeasuresModule.outcomeMeasures[{i}]",
             "outcome_measure", flatten_measure(m, m.get("groups", []), m.get("denoms", [])))

    ae = rs.get("adverseEventsModule", {})
    if ae:
        _add(sections, "Adverse events", f"{R}.adverseEventsModule", "registry_field", _flatten_adverse(ae))

    # ----- metadata -----
    subject = [nct] + [a for a in ident.get("nctIdAliases", []) if a != nct]
    mentioned = sorted({m for s in sections for m in NCT_IN_TEXT.findall(s.text)})
    start = status.get("startDateStruct", {})

    return Document(
        doc_id=f"ctgov:{nct}",
        source_type="ctgov",
        title=ident.get("briefTitle", "") or ident.get("officialTitle", ""),
        date=start.get("date") or None,
        sections=sections,
        subject_nct_ids=subject,
        mentioned_nct_ids=mentioned,
        license=LICENSE,
        url=f"https://clinicaltrials.gov/study/{nct}",
        meta={
            # Source-specific structured data. Only registry-aware components
            # (relation extraction, the mechanical gold check) read these.
            "date_kind": "study_start",
            "start_date_type": start.get("type"),  # ACTUAL / ESTIMATED / missing
            "primary_completion": status.get("primaryCompletionDateStruct", {}).get("date"),
            "completion": status.get("completionDateStruct", {}).get("date"),
            "results_first_posted": status.get("resultsFirstPostDateStruct", {}).get("date"),
            "overall_status": status.get("overallStatus"),
            "has_results": bool(data.get("hasResults")),
            "enrollment": {"count": enrol.get("count"), "type": enrol.get("type")},
            "phases": design.get("phases", []),
            "interventions": [
                {"type": iv.get("type"), "name": iv.get("name"), "other_names": iv.get("otherNames", [])}
                for iv in arms.get("interventions", [])
            ],
            "references": [
                {"pmid": r.get("pmid"), "type": r.get("type")}
                for r in ps.get("referencesModule", {}).get("references", []) if r.get("pmid")
            ],
            "data_version": data.get("derivedSection", {}).get("miscInfoModule", {}).get("versionHolder"),
            "source_path": source_path,
        },
    )


def load_ctgov(path: str | Path) -> Document:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        return parse_ctgov(json.load(f), source_path=str(path))
"""Parse one openFDA drug label (JSON) into a Document.

An openFDA label is flat: identifiers (id, set_id, version, effective_time),
an "openfda" block of harmonised fields (brand_name, generic_name,
manufacturer_name, route), and one key per label section whose value is a
list of strings ("indications_and_usage": ["1 INDICATIONS AND USAGE ..."]).

Design rules
- One Section per label section key; the path is the JSON key.
- *_table keys (HTML copies of tables), packaging panels and product-data
  boilerplate are skipped: they duplicate text or carry no claims.
- doc_id uses the per-version `id`; `set_id` (shared by all versions of one
  label) goes to meta, so versions of one label stay separate documents and
  near-duplicate detection can find them (D12).
"""
from __future__ import annotations

import json
from pathlib import Path

from parallax.schema import Document, Section, normalize_text

SKIP_KEYS = {"package_label_principal_display_panel", "spl_product_data_elements",
             "set_id", "id", "version", "effective_time", "openfda"}
LICENSE = "openFDA (public domain / CC0)"  # TODO: confirm wording against open.fda.gov terms for the report


def _iso(effective_time: str | None) -> str | None:
    """'20230115' -> '2023-01-15'."""
    t = (effective_time or "").strip()
    if len(t) == 8 and t.isdigit():
        return f"{t[:4]}-{t[4:6]}-{t[6:]}"
    return None


def _first(values: list[str] | None) -> str:
    return values[0] if values else ""


def parse_openfda(label: dict, source_path: str = "") -> Document:
    if not label.get("id"):
        raise ValueError(f"{source_path or 'label'}: no id")
    ofda = label.get("openfda", {})
    brand = _first(ofda.get("brand_name"))
    generic = _first(ofda.get("generic_name"))
    maker = _first(ofda.get("manufacturer_name"))
    title = normalize_text(" - ".join(p for p in (brand, generic, maker) if p)) or label["id"]

    sections = [Section("Title", "openfda", "title", title)]
    for key, value in label.items():
        if key in SKIP_KEYS or key.endswith("_table") or not isinstance(value, list):
            continue
        text = normalize_text(" ".join(v for v in value if isinstance(v, str)))
        if text:
            sections.append(Section(key.replace("_", " ").capitalize(), key, "label_field", text))

    return Document(
        doc_id=f"openfda:{label['id']}",
        source_type="openfda",
        title=title,
        date=_iso(label.get("effective_time")),
        sections=sections,
        license=LICENSE,
        url=f"https://api.fda.gov/drug/label.json?search=id:{label['id']}",
        meta={
            "date_kind": "label_effective",
            "set_id": label.get("set_id"),
            "version": label.get("version"),
            "brand_names": ofda.get("brand_name", []),
            "generic_names": ofda.get("generic_name", []),
            "manufacturer": maker,
            "route": ofda.get("route", []),
            "source_path": source_path,
        },
    )


def load_openfda(path: str | Path) -> Document:
    path = Path(path)
    return parse_openfda(json.loads(path.read_text(encoding="utf-8")), source_path=str(path))
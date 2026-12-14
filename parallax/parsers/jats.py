"""Parse one PMC open-access article (JATS XML) into a Document.

Design rules (same as the registry parser)
- One Section per addressable unit: abstract part, body section text, figure
  caption, table. The path is the section-title trail ("body > Results > IOP").
- Text is kept as written, including source typos ("Backgroud", "16pm") and
  citation markers ("[1]").
- Tables are flattened by one template so every value keeps its row label and
  column header: "After 4 weeks with first medication 8am: Latanoprost →
  Dorzolamide/Timolol: 13.72 ± 2.93; ...".
- Not parsed: author notes and correspondence (emails), the data-availability
  note (emails), references, supplementary-file stubs, and formulas (MathML has
  no faithful plain-text form; the surrounding text is kept).
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from parallax.schema import Document, Section, normalize_text

XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
NCT_IN_TEXT = re.compile(r"\bNCT\d{8}\b")
SEP = " | "

# Elements whose content never becomes text. Their .tail (the text that
# follows them inside the parent) is still kept by _text().
SKIP = {"disp-formula", "inline-formula", "math", "fig", "table-wrap", "fig-group",
        "table-wrap-group", "supplementary-material", "graphic", "media", "alternatives"}
FLOATS = {"fig", "table-wrap"}


# ---------- small helpers ----------

def _local(tag: str) -> str:
    """'{http://www.w3.org/1998/Math/MathML}math' -> 'math'; 'p' -> 'p'."""
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _text(el: ET.Element | None) -> str:
    """All text inside el, skipping SKIP elements but keeping their tails.

    The tail trap: in <p>see [<xref>1</xref>] for details</p>, the text
    "] for details" belongs to the xref element's .tail, not to the p.
    itertext() would include formula garbage; a plain .text would lose tails.
    """
    if el is None:
        return ""
    parts = [el.text or ""]
    for child in el:
        if _local(child.tag) not in SKIP:
            parts.append(_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _clean(el: ET.Element | None) -> str:
    return normalize_text(_text(el))


def _is_bold(cell: ET.Element) -> bool:
    """True when all of a cell's text sits inside <bold> elements."""
    def bold_text(el):
        out = []
        for child in el:
            if _local(child.tag) == "bold":
                out.append(_text(child))
            else:
                out.append(bold_text(child))
        return "".join(out)
    full = _clean(cell)
    return bool(full) and normalize_text(bold_text(cell)) == full


def _join(*parts: str, sep: str = SEP) -> str:
    return sep.join(p for p in parts if p)


class _Sections:
    """Collects sections; normalises once and keeps paths unique."""

    def __init__(self):
        self.items: list[Section] = []
        self._paths: set[str] = set()

    def add(self, name: str, path: str, kind: str, text: str) -> None:
        text = normalize_text(text)
        if not text:
            return
        unique, n = path, 2
        while unique in self._paths:
            unique, n = f"{path} ({n})", n + 1
        self._paths.add(unique)
        self.items.append(Section(name=name, path=unique, kind=kind, text=text))


# ---------- tables and figures ----------

def _row_cells(tr: ET.Element) -> list[ET.Element | None]:
    """Cells of a row, with colspan expanded (extra columns get None)."""
    cells: list[ET.Element | None] = []
    for c in tr:
        if _local(c.tag) in ("td", "th"):
            cells.append(c)
            cells.extend([None] * (int(c.get("colspan", "1") or 1) - 1))
    return cells


def flatten_table(tw: ET.Element) -> str:
    """Turn a JATS <table-wrap> into one line of text, row by row.

    Columns: header rows are merged per column ("Latanoprost" + "→ Dorzolamide/
    Timolol"). Rows inside the body are classified:
    - all non-empty cells bold, only the first filled -> group label
      ("At baseline"; consecutive label rows accumulate)
    - all non-empty cells bold, several filled -> a sub-header that REDEFINES
      the columns for the rows below (Table 2's "Differences of" block). Keeping
      the old headers there would mislabel a difference as a latanoprost value.
    - otherwise a data row; a bold first cell is its own label and becomes the
      group for indented rows below ("Eye irritation" > "Mild").
    """
    label = _clean(tw.find("label"))
    caption = tw.find("caption")
    title = _clean(caption.find("title")) if caption is not None else ""
    caption_ps = [_clean(p) for p in caption.findall("p")] if caption is not None else []

    table = tw.find(".//table")
    rows_out: list[str] = []
    if table is not None:
        head_rows = [_row_cells(tr) for tr in table.findall("./thead/tr")]
        n_cols = max([len(r) for r in head_rows] + [0])
        columns = [""] * n_cols
        for cells in head_rows:
            for i, c in enumerate(cells):
                columns[i] = _join(columns[i], _clean(c), sep=" ")

        group: list[str] = []
        prev = "data"  # kind of the previous body row
        body_rows = table.findall("./tbody/tr") or [tr for tr in table.findall("./tr")]
        for tr in body_rows:
            cells = _row_cells(tr)
            texts = [_clean(c) if c is not None else "" for c in cells]
            filled = [i for i, t in enumerate(texts) if t]
            if not filled:
                continue
            all_bold = all(cells[i] is not None and _is_bold(cells[i]) for i in filled)

            if all_bold and filled == [0]:                       # group label row
                if prev not in ("label", "header"):
                    group = []
                group.append(texts[0])
                prev = "label"
                continue
            if all_bold:                                          # sub-header row
                if prev != "header":
                    if prev != "label":
                        group = []
                    new = [""] * max(len(texts) - 1, 0)
                else:
                    new = columns[1:] + [""] * max(len(texts) - len(columns), 0)
                for i, t in enumerate(texts[1:]):
                    new[i] = _join(new[i], t, sep=" ")
                columns = [""] + new
                if texts[0]:
                    group.append(texts[0])
                prev = "header"
                continue

            # data row
            first_bold = cells[0] is not None and _is_bold(cells[0]) if texts[0] else False
            if first_bold:
                row_label = texts[0]
                group = [texts[0]]
            else:
                row_label = _join(*group, texts[0], sep=" ")
            values = []
            for i, t in enumerate(texts[1:], start=1):
                if t:
                    head = columns[i] if i < len(columns) else ""
                    values.append(f"{head}: {t}" if head else t)
            line = "; ".join(values)
            rows_out.append(f"{row_label}: {line}" if row_label and line else (row_label or line))
            prev = "data"

    notes = [_clean(fn) for fn in tw.findall("./table-wrap-foot//fn")]
    notes_text = "Notes: " + " ".join(n for n in notes if n) if any(notes) else ""
    return _join(_join(label, title, sep=": "), *caption_ps, *rows_out, notes_text)


def _figure_text(fig: ET.Element) -> str:
    label = _clean(fig.find("label"))
    caption = fig.find("caption")
    if caption is None:
        return ""
    return _join(_join(label, _clean(caption.find("title")), sep=": "),
                 *[_clean(p) for p in caption.findall("p")], sep=" ")


def _add_float(out: _Sections, el: ET.Element, trail: list[str]) -> None:
    kind = _local(el.tag)
    label = _clean(el.find("label")) or kind
    path = " > ".join(trail + [label])
    if kind == "table-wrap":
        out.add(label, path, "table", flatten_table(el))
    else:
        out.add(label, path, "body", _figure_text(el))


# ---------- body walk ----------

def _walk_sec(sec: ET.Element, trail: list[str], out: _Sections, name_prefix: str = "",
              kind: str = "body") -> None:
    if "supplementary-material" in (sec.get("sec-type") or ""):
        return
    title = _clean(sec.find("title")) or sec.get("sec-type") or "Untitled"
    here = trail + [title]
    paras, floats, subs = [], [], []
    for child in sec:
        tag = _local(child.tag)
        if tag == "p":
            paras.append(_text(child))
            floats.extend(e for e in child.iter() if _local(e.tag) in FLOATS)  # floats nested in a paragraph
        elif tag in ("list", "disp-quote", "boxed-text", "def-list"):
            paras.append(_text(child))
        elif tag in FLOATS:
            floats.append(child)
        elif tag in ("fig-group", "table-wrap-group"):
            floats.extend(e for e in child if _local(e.tag) in FLOATS)
        elif tag == "sec":
            subs.append(child)
    # The name carries the full trail ("Materials and Methods > Patients"):
    # papers reuse titles like "Patients" under Methods and Results, and the
    # name goes into each chunk's prefix.
    out.add(f"{name_prefix}{' > '.join(here[1:])}", " > ".join(here), kind, " ".join(paras))
    for f in floats:
        _add_float(out, f, here)
    for s in subs:
        _walk_sec(s, here, out, name_prefix, kind)


def _pub_date(meta: ET.Element) -> str | None:
    """ISO date of the electronic publication, falling back to print, then any."""
    dates = meta.findall("pub-date")

    def rank(d):
        t = d.get("pub-type") or d.get("date-type") or ""
        fmt = d.get("publication-format") or ""
        if t == "epub" or (t == "pub" and fmt == "electronic"):
            return 0
        if t in ("ppub", "pub"):
            return 1
        return 2

    for d in sorted(dates, key=rank):
        y = (d.findtext("year") or "").strip()
        if not y:
            continue
        m = (d.findtext("month") or "").strip()
        day = (d.findtext("day") or "").strip()
        if m.isdigit():
            if day.isdigit():
                return f"{y}-{int(m):02d}-{int(day):02d}"
            return f"{y}-{int(m):02d}"
        return y
    return None


# ---------- main entry point ----------

def parse_jats(root: ET.Element, source_path: str = "") -> Document:
    article = root if _local(root.tag) == "article" else root.find(".//article")
    if article is None:
        raise ValueError(f"{source_path or 'record'}: no <article> element")
    meta = article.find("./front/article-meta")
    if meta is None:
        raise ValueError(f"{source_path or 'record'}: no front/article-meta")

    ids = {i.get("pub-id-type"): (i.text or "").strip() for i in meta.findall("article-id")}
    pmcid = ids.get("pmcid") or ids.get("pmc")
    if not pmcid:
        raise ValueError(f"{source_path or 'record'}: no PMCID")
    if not pmcid.startswith("PMC"):
        pmcid = f"PMC{pmcid}"

    out = _Sections()
    title = _clean(meta.find("./title-group/article-title"))
    out.add("Title", "front > article-title", "title", title)

    # Abstract: the plain one (no abstract-type), else the first.
    abstracts = meta.findall("abstract")
    abstract = next((a for a in abstracts if not a.get("abstract-type")), abstracts[0] if abstracts else None)
    subject: set[str] = set()
    if abstract is not None:
        secs = abstract.findall("sec")
        if secs:
            for s in secs:
                _walk_sec(s, ["abstract"], out, name_prefix="Abstract: ", kind="abstract")
                if re.search(r"trial\s+regist", _clean(s.find("title")), re.I):
                    subject.update(NCT_IN_TEXT.findall(_clean(s)))
        else:
            out.add("Abstract", "abstract", "abstract", " ".join(_text(p) for p in abstract.findall("p")))

    out.add("Funding", "front > funding-statement", "body",
            _clean(meta.find("./funding-group/funding-statement")))

    body = article.find("body")
    if body is not None:
        loose = [c for c in body if _local(c.tag) != "sec"]
        if loose:  # paragraphs placed directly in <body>, before any section
            wrapper = ET.Element("sec")
            ET.SubElement(wrapper, "title").text = "Body"
            wrapper.extend(loose)
            _walk_sec(wrapper, ["body"], out)
        for sec in body.findall("sec"):
            _walk_sec(sec, ["body"], out)

    sections = out.items
    mentioned = sorted({m for s in sections for m in NCT_IN_TEXT.findall(s.text)})
    licence_el = meta.find("./permissions/license")
    licence = licence_el.get(XLINK_HREF, "") if licence_el is not None else ""
    custom = {(cm.findtext("meta-name") or "").strip(): (cm.findtext("meta-value") or "").strip()
              for cm in meta.findall("./custom-meta-group/custom-meta")}
    trial_links = sorted({e.get(XLINK_HREF, "") for e in article.iter()
                          if _local(e.tag) == "ext-link" and "clinical-trial" in (e.get("ext-link-type") or "")})

    return Document(
        doc_id=f"pmc:{pmcid}",
        source_type="pmc",
        title=title,
        date=_pub_date(meta),
        sections=sections,
        subject_nct_ids=sorted(subject),   # only the authors' own trial registration
        mentioned_nct_ids=mentioned,
        license=licence or custom.get("pmc-license-ref", ""),
        url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
        meta={
            "date_kind": "publication",
            "article_type": article.get("article-type"),    # D11 training label
            "pmid": ids.get("pmid"),
            "doi": ids.get("doi"),
            "journal": article.findtext("./front/journal-meta/journal-id[@journal-id-type='nlm-ta']"),
            "license_ref": custom.get("pmc-license-ref"),
            "clinical_trial_links": [t for t in trial_links if t],
            "source_path": source_path,
        },
    )


def load_jats(path: str | Path) -> Document:
    path = Path(path)
    return parse_jats(ET.parse(path).getroot(), source_path=str(path))
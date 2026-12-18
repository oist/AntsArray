"""Curated tables of the single-ant catalog and the per-round record files they point to.

Curated (``_records/catalog/``): rounds.tsv, round_notes.tsv, blocks.tsv, groups.tsv,
lights.tsv, events.tsv, statuses.tsv, earlier.tsv, figures.tsv. Record files (``_records/<round>/``): the
layout ``.xlsx`` (or ``.tsv``, round 5) and the ant table of the round, either a tag census per block
(``cup_tag_ids_<date>.tsv``, census ``per_block``) or one table for the whole round with one row
per stay of an ant in a cup and the times it entered and left (census ``stays``), and for a block
after a manipulation the table that maps each ant's cup after to its cup before (``moves``).
"""
from __future__ import annotations

import csv
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

EVENT_KINDS = {
    "setup": "ants placed in the cups (a round starts, or ants are put back)",
    "manipulation": "something done to the ants on purpose (perturbation, deprivation)",
    "light": "change of the light regime",
    "death": "the README says the ant is dead or most likely dead",
    "stopped": "the ant stops moving or its tag stops being read; dead, lost or hidden not known",
    "tag": "the tag cannot be read while the ant is (most likely) alive",
    "escape": "the ant leaves its cup",
    "replacement": "an ant is replaced by another ant",
    "exchange": "two ants change cups",
    "disturbance": "something in the video that is not the ants (people in view)",
    "observation": "other notes on the ants that do not end their use",
    "housing": "a change to the cups or the rig (covers, lids) that moves no ant",
    "weak": "the ant moves far less than normal but is alive; use with care",
    "recording": "a recording problem (a PC stops, cameras lose frames)",
    "novideo": "no camera sees the cups named, from start to end: missing data, the ants stay in the analysis",
}
# events.tsv may also have ``tag_id``: the event is of this ant only, not of every ant in the cup (a cup may hold two).
EVENT_COLUMNS = ["id", "start", "end", "time_note", "round", "block", "kind", "cups",
                 "description", "exclude", "source"]
FIGURE_COLUMNS = ["id", "round", "block", "path", "title", "shows", "measure", "per_cup", "made", "source"]
FIGURE_REQUIRED = ("id", "round", "path", "title", "shows", "measure", "made", "source")
# A .png below _records: at least one folder, no '..', no leading '/', no drive, scheme or backslash
# (.png is the one image type the page's record links know, see RECORD_LINK in build_catalog.py).
FIGURE_PATH = re.compile(r"(\w[\w.-]*/)+\w[\w.-]*\.png")
TIME_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M")
N_CUPS = 41
# What a cup's ant-table status means for its use. "mixed": another cup's ant is in the cup.
STATUS_STATES = ("ok", "weak", "notag", "mixed")
CENSUS_KINDS = ("per_block", "stays")
XLSX_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


class RecordError(ValueError):
    """A curated table or record file does not have the expected content."""


def spelled_path(root, rel):
    """True when the file or folder ``rel`` ('a/b/c.png') is below ``root`` under exactly this spelling. A Windows
    drive ignores the case of a name; the bucket's Linux mount, where others open the page, does not."""
    here = Path(root)
    for part in rel.split("/"):
        if not here.is_dir() or part not in os.listdir(here):
            return False
        here = here / part
    return True


def read_tsv(path):
    """Rows of a tab-separated file as dicts; a BOM is allowed and quotes are plain characters."""
    out = []
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE), start=2):
            if None in row:
                raise RecordError(f"{Path(path).name} line {i}: more cells than columns")
            out.append({k: (v or "").strip() for k, v in row.items()})
    return out


def parse_time(text, where):
    for fmt in TIME_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    raise RecordError(f"{where}: bad time {text!r} (want YYYY-MM-DD HH:MM[:SS], JST)")


def parse_cups(text, where):
    """'all' -> 'all'; '3;4;12' -> [3, 4, 12]; '' -> []."""
    if text in ("", "all"):
        return text or []
    try:
        cups = [int(c) for c in text.split(";")]
    except ValueError as exc:
        raise RecordError(f"{where}: bad cup list {text!r}") from exc
    if any(not 1 <= c <= N_CUPS for c in cups):
        raise RecordError(f"{where}: cup out of range in {text!r}")
    return cups


def event_tag(row, where):
    """The tag ID of an event of one ant ('' = the event is of every ant of its cups)."""
    tag = row.get("tag_id", "")
    if not tag:
        return ""
    if not re.fullmatch(r"[0-9]+", tag):
        raise RecordError(f"{where}: bad tag_id {tag!r} (want the number alone)")
    if row["cups"] == "all" or len(parse_cups(row["cups"], where)) != 1:
        raise RecordError(f"{where}: an event of one ant (tag_id {tag}) names one cup")
    return tag


def block_key(block):
    """'20261118/block01' -> '20261118_b01' (the id used in the page and in URL hashes)."""
    m = re.fullmatch(r"(\d{8}[^/]*)/block(\d+)", block)
    return f"{m.group(1)}_b{m.group(2)}" if m else block.replace("/", "_")


def load_events(path, rounds, blocks):
    events = []
    for i, row in enumerate(read_tsv(path), start=2):
        where = f"{Path(path).name} line {i} ({row.get('id')})"
        missing = [c for c in EVENT_COLUMNS if c not in row]
        if missing:
            raise RecordError(f"{where}: missing columns {missing}")
        if row["kind"] not in EVENT_KINDS:
            raise RecordError(f"{where}: unknown kind {row['kind']!r}")
        if row["round"] not in rounds:
            raise RecordError(f"{where}: unknown round {row['round']!r}")
        if row["block"] and row["block"] not in blocks:
            raise RecordError(f"{where}: unknown block {row['block']!r}")
        if row["exclude"] not in ("0", "1"):
            raise RecordError(f"{where}: exclude must be 0 or 1")
        if row["exclude"] == "1" and not row["cups"]:
            raise RecordError(f"{where}: a window to leave out must name its cups (or 'all')")
        if row["kind"] == "novideo" and not (row["cups"] and row["end"]):
            raise RecordError(f"{where}: a window without video must name its cups and its end")
        if not row["source"]:
            raise RecordError(f"{where}: no source")
        start = parse_time(row["start"], where)
        end = parse_time(row["end"], where) if row["end"] else None
        if end and end < start:
            raise RecordError(f"{where}: end before start")
        events.append({**row, "start": start.strftime("%Y-%m-%d %H:%M:%S"),
                       "end": end.strftime("%Y-%m-%d %H:%M:%S") if end else "",
                       "cups": parse_cups(row["cups"], where), "tag_id": event_tag(row, where),
                       "exclude": row["exclude"] == "1",
                       "block": block_key(row["block"]) if row["block"] else ""})
    ids = [e["id"] for e in events]
    if len(ids) != len(set(ids)):
        raise RecordError(f"{Path(path).name}: duplicate event ids")
    return events


def _figure(row, rounds, block_rounds, where):
    """One checked row of figures.tsv in the form the page uses."""
    for col in FIGURE_REQUIRED:
        if not row[col]:
            raise RecordError(f"{where}: no {col}")
    of_rounds = row["round"].split(";")
    unknown = [r for r in of_rounds if r not in rounds]
    if unknown:
        raise RecordError(f"{where}: unknown round {unknown}")
    of_blocks = [b for b in row["block"].split(";") if b]
    for what, names in (("round", of_rounds), ("block", of_blocks)):
        if len(set(names)) != len(names):
            raise RecordError(f"{where}: names a {what} twice")
    for b in of_blocks:
        if b not in block_rounds:
            raise RecordError(f"{where}: unknown block {b!r}")
        if block_rounds[b] not in of_rounds:
            raise RecordError(f"{where}: {b} is not a block of round {row['round']}")
    if not FIGURE_PATH.fullmatch(row["path"]):
        raise RecordError(f"{where}: bad path {row['path']!r} (want folder/file.png, relative to _records)")
    if row["per_cup"] not in ("0", "1"):
        raise RecordError(f"{where}: per_cup must be 0 or 1")
    try:
        written = datetime.strptime(row["made"], "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError as exc:
        raise RecordError(f"{where}: bad date {row['made']!r} (want YYYY-MM-DD)") from exc
    if written != row["made"]:
        raise RecordError(f"{where}: bad date {row['made']!r} (want YYYY-MM-DD)")
    return {"id": row["id"], "rounds": of_rounds, "blocks": [block_key(b) for b in of_blocks],
            "path": row["path"], "title": row["title"], "shows": row["shows"], "measure": row["measure"],
            "per_cup": row["per_cup"] == "1", "made": row["made"], "source": row["source"]}


def load_figures(path, rounds, block_rounds):
    """figures.tsv: the quick-look figures the page shows for a round or a block.

    ``round`` and ``block`` may each name several, separated by ';'. No block = a figure of the
    whole round. ``block_rounds`` maps every block of blocks.tsv to its round. ``per_cup`` = 1
    when the figure shows every cup on its own (it is then offered in the cup's panel too).
    """
    figures = []
    for i, row in enumerate(read_tsv(path), start=2):
        where = f"{Path(path).name} line {i} ({row.get('id')})"
        missing = [c for c in FIGURE_COLUMNS if c not in row]
        if missing:
            raise RecordError(f"{where}: missing columns {missing}")
        figures.append(_figure(row, rounds, block_rounds, where))
    ids = [f["id"] for f in figures]
    if len(ids) != len(set(ids)):
        raise RecordError(f"{Path(path).name}: duplicate figure ids")
    return figures


def load_lights(path):
    out = []
    for i, row in enumerate(read_tsv(path), start=2):
        where = f"{Path(path).name} line {i}"
        if row.get("mode") not in ("LD", "DD", "LL"):
            raise RecordError(f"{where}: mode must be LD, DD or LL")
        if row["mode"] == "LD" and not all(re.fullmatch(r"\d{2}:\d{2}", row.get(k) or "")
                                           for k in ("lights_on", "lights_off")):
            raise RecordError(f"{where}: an LD row needs lights_on and lights_off as HH:MM")
        if row["mode"] == "LD" and row["lights_off"] <= row["lights_on"]:
            raise RecordError(f"{where}: lights_off must be later in the day than lights_on")
        out.append({**row, "from": parse_time(row["from"], where).strftime("%Y-%m-%d %H:%M:%S"),
                    "until": parse_time(row["until"], where).strftime("%Y-%m-%d %H:%M:%S")})
    return out


def load_groups(path):
    out = []
    for i, row in enumerate(read_tsv(path), start=2):
        out.append({**row, "cups": parse_cups(row["cups"], f"{Path(path).name} line {i}")})
    return out


def check_groups(groups):
    """Within one grouping of a round, every cup is in at most one group."""
    seen = {}
    for g in groups:
        for cup in g["cups"]:
            key = (g["round"], g["grouping"], cup)
            if key in seen:
                raise RecordError(f"groups.tsv: cup {cup} in {seen[key]!r} and {g['group']!r}")
            seen[key] = g["group"]


REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _sheet_part(z, sheet):
    """Zip member of a sheet given by number (1 = sheet1.xml) or by its name in the workbook."""
    if isinstance(sheet, int):
        return f"xl/worksheets/sheet{sheet}.xml"
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    targets = {r.get("Id"): r.get("Target") for r in rels.iter(f"{{{PKG_REL_NS}}}Relationship")}
    for s in wb.iter(f"{{{XLSX_NS['m']}}}sheet"):
        if s.get("name") == sheet:
            target = targets[s.get(f"{{{REL_NS}}}id")].lstrip("/")
            return target if target.startswith("xl/") else f"xl/{target}"
    raise RecordError(f"{Path(z.filename).name}: no sheet named {sheet!r}")


def _cell_text(node):
    """Text of a shared or inline string: its <t> and rich-text <r><t> runs, not phonetic <rPh>."""
    m = XLSX_NS["m"]
    return "".join(t.text or "" for t in node.findall(f"{{{m}}}t") + node.findall(f"{{{m}}}r/{{{m}}}t"))


def read_xlsx(path, sheet=1):
    """Rows of one sheet (number, or name) as dicts keyed by the header row (stdlib only; values as text)."""
    with zipfile.ZipFile(path) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            strings = [_cell_text(si) for si in root.findall("m:si", XLSX_NS)]
        sheet_xml = ET.fromstring(z.read(_sheet_part(z, sheet)))
    rows = []
    for row in sheet_xml.iter(f"{{{XLSX_NS['m']}}}row"):
        cells = {}
        for c in row.findall("m:c", XLSX_NS):
            col = re.match(r"[A-Z]+", c.get("r")).group(0)
            v, kind = c.find("m:v", XLSX_NS), c.get("t")
            if kind == "s" and v is not None:
                cells[col] = strings[int(v.text)]
            elif kind == "inlineStr":
                inline = c.find("m:is", XLSX_NS)
                cells[col] = _cell_text(inline) if inline is not None else ""
            else:
                cells[col] = v.text if v is not None else ""
        rows.append(cells)
    if not rows:
        return []
    header = rows[0]
    return [{header[k]: _int_text(v) for k, v in r.items() if k in header} for r in rows[1:]]


def _int_text(v):
    v = (v or "").strip()
    return v[:-2] if re.fullmatch(r"-?\d+\.0", v) else v


def check_rounds(rounds):
    """rounds.tsv: a known census kind and no round id that would break a URL hash."""
    for rid, r in rounds.items():
        if not re.fullmatch(r"[A-Za-z0-9-]+", rid):
            raise RecordError(f"rounds.tsv: round id {rid!r} must be letters, digits or '-'")
        if r.get("census") not in CENSUS_KINDS:
            raise RecordError(f"rounds.tsv: round {rid}: census must be one of {CENSUS_KINDS}")


def layout_path(r):
    """The layout sheet of a round, relative to ``_records``: a bare name is in the round's folder."""
    return r["layout"] if "/" in r["layout"] else f"{r['records_dir']}/{r['layout']}"


def load_statuses(path):
    """status -> {state, meaning, source}: what each status in the ant tables means."""
    out = {}
    for i, row in enumerate(read_tsv(path), start=2):
        where = f"{Path(path).name} line {i}"
        if row["state"] not in STATUS_STATES:
            raise RecordError(f"{where}: state must be one of {STATUS_STATES}")
        if not row["meaning"] or not row["source"]:
            raise RecordError(f"{where}: a status needs its meaning and source")
        if row["status"] in out:
            raise RecordError(f"{where}: status {row['status']!r} twice")
        out[row["status"]] = {"state": row["state"], "meaning": row["meaning"], "source": row["source"]}
    return out


def load_earlier(path):
    """The earlier tests: folder, label, what the records say, and where that comes from."""
    rows = read_tsv(path)
    for i, row in enumerate(rows, start=2):
        if not row["folder"] or not row["source"]:
            raise RecordError(f"{Path(path).name} line {i}: folder and source are required")
    return rows


# The round-1 cup history workbook: sheet "by cup", one row per stay of an ant in a cup.
HISTORY_TIME = re.compile(r"^(\d{2})-(\d{2}) (\d{2}):(\d{2})")
HISTORY_STATUS = {"resident": "resident", "escaped in": "escaped_in"}


def _history_time(text, year, where):
    if not text.strip():
        return ""   # no end time: the ant is still in the cup at the end of the history
    m = HISTORY_TIME.match(text)
    if not m:
        raise RecordError(f"{where}: bad time {text!r} (want MM-DD HH:MM)")
    return f"{year}-{m[1]}-{m[2]} {m[3]}:{m[4]}:00"


def load_history_xlsx(path, year):
    """Rows of the "by cup" sheet in the form of a stays table (times 'YYYY-MM-DD HH:MM:SS').

    The sheet gives the ANT's colony and role (it may hold "unknown" or "#14 or #10-2"), the
    times as 'MM-DD HH:MM' (the year is not written; it is the round's), how the ant came and
    left, and its state from image activity.
    """
    out = []
    for i, r in enumerate(read_xlsx(path, "by cup"), start=2):
        where = f"{Path(path).name} by cup row {i}"
        if not r.get("Cup"):
            continue
        how = r.get("In cup as", "")
        if how not in HISTORY_STATUS:
            raise RecordError(f"{where}: unknown 'In cup as' {how!r}")
        own = r.get("Ant's own cup (10-26)", "")
        origin = r.get("How it came", "")
        if own and own != f"cup {r['Cup']}":
            origin = f"{origin} (own cup on 10-26: {own})" if own.startswith("cup ") else f"{origin} ({own})"
        note = "; ".join(x for x in (f"left: {r['How it left']}" if r.get("How it left") else "",
                                     f"state: {r['State (from image activity)']}"
                                     if r.get("State (from image activity)") else "") if x)
        out.append({"cup": r["Cup"], "colony": r.get("Ant colony", ""), "role": r.get("Ant role", ""),
                    "tag_id": r.get("Ant ID", ""), "status": HISTORY_STATUS[how],
                    "in_cup_from": _history_time(r.get("From", ""), year, where),
                    "in_cup_until": _history_time(r.get("To", ""), year, where),
                    "origin": origin, "note": note})
    return out


# Columns of a layout table (.tsv, round 5 on) -> the column names of the layout workbooks.
LAYOUT_TSV = {"cup": "Well #", "row": "row", "col": "col", "colony": "Colony #", "role": "Broods",
              "tag_id": "Tag ID", "group": "Group", "note": "Note", "n_ants": "Ants"}
LAYOUT_TSV_REQUIRED = ("cup", "row", "col", "colony", "role")


def _ant_count(text, where):
    """Ants put into a cup; a layout sheet without the column is of a round with one ant per cup."""
    if not text:
        return 1
    if not re.fullmatch(r"[1-9][0-9]*", text):
        raise RecordError(f"{where}: n_ants must be a whole number from 1, not {text!r}")
    return int(text)


def load_layout(path):
    """cup -> grid row/col, colony, role, group, note and number of ants from a ``single_ant_layout_*.xlsx``,
    or from a layout table ``.tsv`` (round 5: cup, row, col, colony, role, tag_id, note; round 6 also n_ants)."""
    if Path(path).suffix.lower() == ".tsv":
        table = read_tsv(path)
        missing = [c for c in LAYOUT_TSV_REQUIRED if table and c not in table[0]]
        if missing:
            raise RecordError(f"{Path(path).name}: missing columns {missing}")
        rows = [{xl: r.get(col, "") for col, xl in LAYOUT_TSV.items()} for r in table]
    else:
        rows = read_xlsx(path)
    out = {}
    for r in rows:
        if not r.get("Well #"):
            continue
        cup = int(r["Well #"])
        out[cup] = {"cup": cup, "row": int(r["row"]), "col": int(r["col"]),
                    "colony": r.get("Colony #", ""), "role": r.get("Broods", ""),
                    "tag_id": r.get("Tag ID", ""), "group": r.get("Group", ""),
                    "note": r.get("Note", ""),
                    "n_ants": _ant_count(r.get("Ants", ""), f"{Path(path).name} cup {cup}")}
    if len(out) != N_CUPS:
        raise RecordError(f"{path}: {len(out)} cups, expected {N_CUPS}")
    return out

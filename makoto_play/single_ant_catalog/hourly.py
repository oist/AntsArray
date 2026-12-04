"""Hourly rest of each cup's ant from an ArUco rest series, for the strips under a cup's usable time.

The catalog table ``rest_series.tsv`` names what to show, one row per view of a series: ``folder`` (below
_records), ``view`` (round1 ...) and ``source``. A view has ``series_<view>_hourly.tsv`` (one row per ant and clock
hour) and its ants in ``series_ants.tsv`` of the same folder (cup, tag ID, blocks, estimated cut-off). Only views
with one row per cup belong here: a view that follows ants across cups (``cup_last`` differs from ``cup``) is
refused, because the strip is drawn under a cup.

Each ant becomes one entry: its hours from the first to the last row, with per hour a flag (``FLAGS``), the rest
and the time without a tag read in whole minutes per hour (None when the hour is not used), and its cut-off.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from pathlib import Path

from records import N_CUPS, RecordError, block_key, read_tsv

TABLE_COLUMNS = ["folder", "view", "source"]
ANT_COLUMNS = ("round", "ant", "cup", "cup_last", "tag_id", "blocks", "left_out_after", "reason", "motionless_from")
HOURLY_COLUMNS = ("round", "ant", "cup", "tag_id", "hour", "use", "after_cut_off", "rec", "seen", "rest_min_h",
                  "unseen_min_h")
HOUR_FORMAT = "%Y-%m-%d %H:%M"
# Thresholds of the series (rest_series.py): an hour is used when at least MIN_COVER_S of it is recorded and the
# tag is seen in at least MIN_SEEN_SHARE of that. Here they only name why an unused hour was not used.
MIN_COVER_S = 1800
MIN_SEEN_SHARE = 0.1
# One character per hour. "-" = no row: the hour is not recorded.
FLAGS = {"u": "used", "c": "after the estimated cut-off", "p": "less than half of the hour recorded",
         "f": "tag read in less than 10 % of the hour", "n": "not used", "-": "not recorded"}
CUT_KINDS = {"dead: tag read, no movement to the end": "dead", "tag not read to the end": "not_read"}
FOLDER = re.compile(r"\w[\w.-]*(/\w[\w.-]*)*")
EMPTY = {"views": [], "entries": []}


def _hour(text, where):
    try:
        t = datetime.strptime(text, HOUR_FORMAT)
    except ValueError as exc:
        raise RecordError(f"{where}: bad hour {text!r} (want YYYY-MM-DD HH:MM)") from exc
    if t.minute:
        raise RecordError(f"{where}: hour {text!r} is not a whole hour")
    return t


def _number(row, col, where):
    """A finite number of the series, or the build stops (an empty cell is not a number either)."""
    try:
        x = float(row[col])
    except ValueError:
        x = math.nan
    if not math.isfinite(x):
        raise RecordError(f"{where}: bad number in {col}: {row[col]!r}")
    return x


def _flag(row, where):
    if row["use"] not in ("0", "1"):
        raise RecordError(f"{where}: use must be 0 or 1, not {row['use']!r}")
    if row["use"] == "1":
        return "u"
    if row["after_cut_off"] == "1":
        return "c"
    rec = _number(row, "rec", where)
    if rec < MIN_COVER_S:
        return "p"
    if _number(row, "seen", where) < MIN_SEEN_SHARE * rec:
        return "f"
    return "n"


def _minutes(row, col, flag, where):
    """Whole minutes per hour of a used hour; None for an hour that is not used."""
    return round(_number(row, col, where)) if flag == "u" else None


def _columns(rows, need, name):
    if rows and any(c not in rows[0] for c in need):
        raise RecordError(f"{name}: missing columns {[c for c in need if c not in rows[0]]}")


def _ants(folder, view, blocks):
    """name -> ant of ``view`` in series_ants.tsv, checked against the catalog's blocks."""
    rows = [a for a in read_tsv(folder / "series_ants.tsv") if a.get("round") == view]
    _columns(rows, ANT_COLUMNS, f"{folder.name}/series_ants.tsv")
    out = {}
    for a in rows:
        where = f"{folder.name}/series_ants.tsv, {view} {a['ant']}"
        if a["cup_last"] and a["cup_last"] != a["cup"]:
            raise RecordError(f"{where}: the view follows ants across cups; only views with one row per cup belong here")
        if not a["cup"].isdigit() or not 1 <= int(a["cup"]) <= N_CUPS:
            raise RecordError(f"{where}: cup out of range")
        keys = [block_key(b) if "/" in b else b for b in a["blocks"].split(",") if b]
        unknown = [k for k in keys if k not in blocks]
        if unknown:
            raise RecordError(f"{where}: unknown block {unknown}")
        if a["ant"] in out:
            raise RecordError(f"{where}: twice in series_ants.tsv")
        cut = None
        if a["left_out_after"]:
            if a["reason"] not in CUT_KINDS:
                raise RecordError(f"{where}: unknown cut-off reason {a['reason']!r}")
            cut = {"after": a["left_out_after"], "kind": CUT_KINDS[a["reason"]], "still_from": a["motionless_from"]}
        out[a["ant"]] = {"cup": int(a["cup"]), "tag_id": a["tag_id"], "blocks": keys, "cut": cut}
    return out


def _entry(view, name, ant, rows, where):
    """One ant's hours from its first to its last row; a missing hour is not recorded ("-")."""
    first = _hour(rows[0]["hour"], where)
    flags, rest, unseen = [], [], []
    for row in rows:
        at = f"{where}, {name} {row['hour']}"
        i = (_hour(row["hour"], at) - first) // timedelta(hours=1)
        if i < len(flags):
            raise RecordError(f"{at}: {'the hour twice' if i == len(flags) - 1 else 'hours not in time order'}")
        while len(flags) < i:
            flags.append("-"), rest.append(None), unseen.append(None)
        flag = _flag(row, at)
        flags.append(flag)
        rest.append(_minutes(row, "rest_min_h", flag, at)), unseen.append(_minutes(row, "unseen_min_h", flag, at))
    return {"view": view, "ant": name, **ant, "h0": rows[0]["hour"], "flags": "".join(flags), "rest": rest,
            "unseen": unseen}


def _view(records, row, blocks, where):
    if not FOLDER.fullmatch(row["folder"]) or ".." in row["folder"].split("/"):
        raise RecordError(f"{where}: bad folder {row['folder']!r} (want a folder below _records)")
    if not row["view"] or not row["source"]:
        raise RecordError(f"{where}: no view" if not row["view"] else f"{where}: no source")
    folder = Path(records) / row["folder"]
    hourly = folder / f"series_{row['view']}_hourly.tsv"
    for p in (hourly, folder / "series_ants.tsv"):
        if not p.is_file():
            raise RecordError(f"{where}: file not found: {row['folder']}/{p.name}")
    ants = _ants(folder, row["view"], blocks)
    rows = read_tsv(hourly)
    _columns(rows, HOURLY_COLUMNS, hourly.name)
    by_ant = {}
    for r in rows:
        a = ants.get(r["ant"])
        if a is None:
            raise RecordError(f"{hourly.name}: ant {r['ant']!r} is not in series_ants.tsv")
        if (r["cup"], r["tag_id"]) != (str(a["cup"]), a["tag_id"]):
            raise RecordError(f"{hourly.name}: {r['ant']}: cup or tag ID differs from series_ants.tsv")
        by_ant.setdefault(r["ant"], []).append(r)
    entries = sorted((_entry(row["view"], name, ants[name], rs, hourly.name) for name, rs in by_ant.items()),
                     key=lambda e: (e["cup"], e["h0"]))
    covered = sorted({k for a in ants.values() for k in a["blocks"]})
    return {"folder": row["folder"], "view": row["view"], "source": row["source"], "blocks": covered}, entries


def load_rest_series(table, records, blocks):
    """{"views", "entries"} of every view named in ``table``; ``blocks`` = the catalog's block keys."""
    out = {"views": [], "entries": []}
    for i, row in enumerate(read_tsv(table), start=2):
        where = f"{Path(table).name} line {i}"
        missing = [c for c in TABLE_COLUMNS if c not in row]
        if missing:
            raise RecordError(f"{where}: missing columns {missing}")
        view, entries = _view(records, row, set(blocks), where)
        out["views"].append(view)
        out["entries"] += entries
    return out


def rest_of(rest, keep):
    """Only the blocks in ``keep`` (a page of some rounds): views and entries cut to them, empty ones dropped."""
    views = [{**v, "blocks": [b for b in v["blocks"] if b in keep]} for v in rest["views"]]
    entries = [{**e, "blocks": [b for b in e["blocks"] if b in keep]} for e in rest["entries"]]
    return {"views": [v for v in views if v["blocks"]], "entries": [e for e in entries if e["blocks"]]}

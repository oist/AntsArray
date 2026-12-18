"""The video clips of single cups that the page plays.

Catalog table ``clips.tsv`` (optional) is the clip list that ``makoto_play/single_ant_clips/cut_clips.py`` cut the
clips from, one row per clip: ``id``, ``round``, ``block``, ``cup``, ``tags`` (';'-separated), ``group``, ``kind``,
``light``, ``start`` (JST), ``seconds``, ``wells``, ``why``, ``source``.

Every clip must be below _records as ``clips/<id>.mp4`` with its record ``clips/<id>.json``, and the record must be of
this very row: the page then says truly what the film shows. A changed row needs the clip cut again.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from records import N_CUPS, RecordError, block_key, read_tsv, spelled_path

COLUMNS = ["id", "round", "block", "cup", "tags", "group", "kind", "light", "start", "seconds", "wells", "why",
           "source"]
FOLDER = "clips"


def _record(records, row, where):
    """The record of the clip's film; both files must be there and the record must be of this row."""
    film, record = f"{FOLDER}/{row['id']}.mp4", f"{FOLDER}/{row['id']}.json"
    missing = [path for path in (film, record) if not spelled_path(records, path)]
    if missing:
        raise RecordError(f"{where}: not found below _records: {missing} (cut the clip with cut_clips.py)")
    try:
        known = json.loads((Path(records) / record).read_text(encoding="utf-8"))
        same = known["row"] == {column: row[column] for column in COLUMNS}
        cameras, notes, made = known["cameras"], known["notes"], str(known["made"])[:10]
        if not (isinstance(cameras, list) and cameras and all(type(c) is int for c in cameras)):
            raise ValueError("cameras must be a list of camera numbers")
        if not (isinstance(notes, list) and all(isinstance(n, str) for n in notes)):
            raise ValueError("notes must be a list of texts")
    except (ValueError, KeyError, TypeError) as error:
        raise RecordError(f"{where}: {record} cannot be read as the record of a clip ({error})") from None
    if not same:
        raise RecordError(f"{where}: {film} was cut from another row of the list: cut it again")
    return film, cameras, notes, made


def _clip(row, records, block_rounds, where):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", row["id"]):
        raise RecordError(f"{where}: id {row['id']!r} must be letters, digits, _ and - only")
    if row["block"] not in block_rounds:
        raise RecordError(f"{where}: unknown block {row['block']!r}")
    if block_rounds[row["block"]] != row["round"]:
        raise RecordError(f"{where}: block {row['block']} is of round {block_rounds[row['block']]}, not {row['round']}")
    if not re.fullmatch(r"[0-9]+", row["cup"]) or not 1 <= int(row["cup"]) <= N_CUPS:
        raise RecordError(f"{where}: cup {row['cup']!r} is not a cup number (1 to {N_CUPS})")
    try:
        seconds = float(row["seconds"])
    except ValueError:
        seconds = math.nan
    if not math.isfinite(seconds) or seconds <= 0:
        raise RecordError(f"{where}: seconds {row['seconds']!r} is not a length in seconds")
    film, cameras, notes, made = _record(records, row, where)
    return {"id": row["id"], "round": row["round"], "block": row["block"], "key": block_key(row["block"]),
            "cup": int(row["cup"]), "tags": [tag for tag in row["tags"].split(";") if tag], "group": row["group"],
            "kind": row["kind"], "light": row["light"], "start": row["start"], "seconds": seconds, "why": row["why"],
            "source": row["source"], "path": film, "cameras": cameras, "notes": notes, "made": made}


def load_clips(catalog, records, block_rounds, kept):
    """The clips of the kept rounds, in the order of the list; [] without a list.

    block_rounds: {block: round} of every block of the catalog; kept: the rounds the page shows.
    """
    path = Path(catalog) / "clips.tsv"
    if not path.is_file():
        return []
    rows = read_tsv(path)
    if rows and any(column not in rows[0] for column in COLUMNS):
        raise RecordError(f"clips.tsv: needs the columns {COLUMNS}")
    clips, seen = [], set()
    for line, row in enumerate(rows, start=2):
        where = f"clips.tsv line {line} ({row['id']})"
        if row["id"] in seen:
            raise RecordError(f"{where}: this id is there twice")
        seen.add(row["id"])
        clip = _clip(row, records, block_rounds, where)
        if clip["round"] in kept:
            clips.append(clip)
    return clips

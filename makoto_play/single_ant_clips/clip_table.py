"""The list of clips and the block facts of the catalog page.

clips table (tab-separated, one row per clip):
  id       name of the clip and of its file (letters, digits, _ and -)
  round    round of the catalog
  block    recording block, e.g. 20261211/block01
  cup      cup number
  tags     tag IDs of the ants in the cup, ';' between them (empty if not known)
  group    the condition the cup stands for
  kind     what the clip shows
  light    light or dark at that time
  start    first frame, JST, YYYY-MM-DD HH:MM:SS
  seconds  length
  wells    file with the cup centres, under the records folder
  why      why this ant and this moment
  source   where the choice comes from
"""
import csv
import datetime as dt
import json
import re
import sys
from collections import namedtuple
from pathlib import Path

COLUMNS = ["id", "round", "block", "cup", "tags", "group", "kind", "light", "start", "seconds", "wells", "why",
           "source"]
TIME = "%Y-%m-%d %H:%M:%S"
LIGHTS = ("light", "dark")
MAX_SECONDS = 600

Clip = namedtuple("Clip", COLUMNS)
Block = namedtuple("Block", "name folder frame0 ms_per_frame frames hmats problem")


class Tee:
    """Copy everything printed to a log file as well."""

    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("w", encoding="utf-8")
        self.stdout, sys.stdout = sys.stdout, self
        return self

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def __exit__(self, *error):
        sys.stdout = self.stdout
        self.file.close()


def load_page(path):
    """The data of the built catalog page."""
    text = Path(path).read_text(encoding="utf-8")
    found = re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.S)
    if not found:
        raise ValueError(f"{path} is not a catalog page: it holds no data")
    return json.loads(found.group(1))


def blocks_of(data, root):
    """{block name: Block} from the page data; root is the folder that holds the recording days."""
    found = {}
    for entry in data["blocks"]:
        facts = entry.get("facts") or {}
        if not facts.get("frame0") or not facts.get("ms_per_frame") or not facts.get("frames"):
            found[entry["block"]] = Block(entry["block"], Path(root) / entry["block"], None, None, None,
                                          entry.get("hmats", ""), "the page has no start time for this block")
            continue
        problem = ""
        if facts.get("missed_frames") or facts.get("lost_pulses"):
            problem = "frames were missed in this block, so after the first missed frame file frames are not trigger pulses"
        frame0 = dt.datetime.strptime(facts["frame0"], TIME + ".%f")
        found[entry["block"]] = Block(entry["block"], Path(root) / entry["block"], frame0,
                                      float(facts["ms_per_frame"]), int(min(facts["frames"])),
                                      entry.get("hmats", ""), problem)
    return found


def usable_frames(block):
    """How many file frames from the start of the block are trigger pulses: all, or those before the first missed one.

    A block in which frames were missed has FRAME_DROPS.json in its folder (drops[].file_frame); without that file
    nothing of such a block is taken.
    """
    if not block.problem:
        return block.frames
    if block.frame0 is None:
        return 0
    try:
        drops = json.loads((block.folder / "FRAME_DROPS.json").read_text(encoding="utf-8"))["drops"]
        return max(0, min(block.frames, min(int(drop["file_frame"]) for drop in drops)))
    except (OSError, ValueError, KeyError, TypeError):
        return 0        # no file, or one that names no missed frame: where the block is good is not known


def frame_at(block, when):
    return int(round((when - block.frame0).total_seconds() * 1000 / block.ms_per_frame))


def time_of(block, frame):
    return block.frame0 + dt.timedelta(milliseconds=frame * block.ms_per_frame)


def _clip(row):
    """One row as a Clip; raises ValueError naming the column."""
    def fail(column, wanted):
        raise ValueError(f"{column} '{row[column]}' {wanted}")

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", row["id"]):
        fail("id", "must be letters, digits, _ and - only")
    if not row["cup"].isdigit() or int(row["cup"]) < 1:
        fail("cup", "is not a cup number")
    if row["tags"] and not all(tag.isdigit() for tag in row["tags"].split(";")):
        fail("tags", "must be tag IDs with ';' between them")
    if row["light"] not in LIGHTS:
        fail("light", f"must be one of {', '.join(LIGHTS)}")
    try:
        start = dt.datetime.strptime(row["start"], TIME)
    except ValueError:
        fail("start", "is not YYYY-MM-DD HH:MM:SS")
    try:
        seconds = float(row["seconds"])
    except ValueError:
        fail("seconds", "is not a number")
    if not 1 <= seconds <= MAX_SECONDS:
        fail("seconds", f"must be 1 to {MAX_SECONDS}")
    if not row["wells"]:
        fail("wells", "is empty: the file with the cup centres is needed")
    tags = tuple(int(tag) for tag in row["tags"].split(";")) if row["tags"] else ()
    return Clip(**{**row, "cup": int(row["cup"]), "tags": tags, "start": start, "seconds": seconds})


def read_clips(path):
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path.name}: the columns must be {', '.join(COLUMNS)}")
        clips = []
        for number, row in enumerate(reader, 2):
            try:
                clips.append(_clip(row))
            except ValueError as error:
                raise ValueError(f"{path.name} row {number}: {error}") from None
            if any(clip.id == clips[-1].id for clip in clips[:-1]):
                raise ValueError(f"{path.name} row {number}: id '{row['id']}' is there twice")
    return clips


def write_clips(path, rows):
    """rows: dicts of text, one per clip, with the keys of COLUMNS."""
    for row in rows:
        for column in COLUMNS:
            if re.search(r"[\t\r\n]", str(row[column])):
                raise ValueError(f"clip {row['id']}: {column} holds a tab or a line break")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, COLUMNS, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def placed(clip, blocks):
    """(Block, first frame, number of frames) of a clip; raises ValueError if it cannot be cut."""
    block = blocks.get(clip.block)
    if block is None:
        raise ValueError(f"clip {clip.id}: '{clip.block}' is not a block of the catalog page")
    if block.frame0 is None:
        raise ValueError(f"clip {clip.id}: {block.problem} ({clip.block})")
    first = frame_at(block, clip.start)
    count = int(round(clip.seconds * 1000 / block.ms_per_frame))
    usable = usable_frames(block)
    if 0 <= first and first + count <= block.frames and first + count > usable:
        until = f"; only the time before {time_of(block, usable):{TIME}} can be cut" if usable else ""
        raise ValueError(f"clip {clip.id}: {block.problem}{until} ({clip.block})")
    if first < 0 or first + count > block.frames:
        raise ValueError(f"clip {clip.id}: {clip.start:{TIME}} + {clip.seconds:g} s is outside {clip.block} "
                         f"({time_of(block, 0):{TIME}} to {time_of(block, block.frames - 1):{TIME}})")
    return block, first, count

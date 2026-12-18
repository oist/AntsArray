"""Rounds 1 to 5 for pick_clips.py: rest per ant and window, and 10-min activity, from the per-second tag positions.

These rounds have no rest table by window as round 6 has. Their analyses kept, per block, the place of every
cup's own tag for every second (tagsec_<block>.npz: xy in mm from the cup centre, NaN where the tag was not
read) and the tag ID of every cup (ids_<block>.tsv). From these the same two tables are made that
pick_clips.py reads for round 6, so that the same rules choose the cups:

- rest (min per h) = the seconds in which the tag is read in this second and the one before and has moved
  2 mm or less ("rest on the floor"), per hour of the window;
- an ant is a candidate when its cup holds the same sure tag in every block used, its tag is read in half
  of every window or more, and it is not marked dead or lost before the last window ends. Tag IDs that the
  round's README lists as read from the cup itself where no ant is ("avoid_tags") are not taken either.
"""
import csv
import datetime as dt
import re
from collections import Counter, namedtuple
from pathlib import Path

import numpy as np

REF = dt.datetime(2026, 10, 1)       # the files count seconds from here (local time)
STILL_MM = 2.0
BIN_S = 600
RAW = "summary_20261212_revised/raw"
TIME = "%Y-%m-%d %H:%M:%S"

Window = namedtuple("Window", "kind block start end light wanted")


def window(kind, block, start, end, light):
    return Window(kind, block, dt.datetime.strptime(start, TIME), dt.datetime.strptime(end, TIME), light,
                  kind.rsplit(" ", 1)[-1])


SERIES = "rest_series_20261127/series_ants.tsv"
ROUNDS = {
    "1": dict(
        folder=f"{RAW}/tagsec14", wells=f"{RAW}/tagsec14/wells_r1.json", group="all ants",
        cut_offs=("series", SERIES, "round1"), moves=None, before=(), min_read=0.5, avoid_tags=(21, 49),
        windows=[window("LD day, active", "20261028/block01", "2026-10-28 10:41:00", "2026-10-28 19:32:00", "light"),
                 window("LD night, rest", "20261028/block01", "2026-10-28 19:32:00", "2026-10-29 05:32:00", "dark")]),
    "2": dict(
        folder=f"{RAW}/tagsec14", wells=f"{RAW}/tagsec14/wells_r2.json", group="all ants",
        cut_offs=("series", SERIES, "round2"), moves=None, before=(), min_read=0.5,
        windows=[window("LD night, rest", "20261105/block02", "2026-11-05 19:32:00", "2026-11-06 05:33:00", "dark"),
                 window("LD day, active", "20261106/block01", "2026-11-06 09:42:00", "2026-11-06 19:32:00", "light"),
                 window("DD former night, rest", "20261106/block01", "2026-11-06 19:32:00", "2026-11-07 05:32:00",
                        "dark"),
                 window("DD former day, active", "20261106/block01", "2026-11-07 05:32:00", "2026-11-07 19:32:00",
                        "dark")]),
    "2p": dict(
        folder=f"{RAW}/tagsec14", wells=f"{RAW}/tagsec14/wells_r2p.json", group="all ants",
        cut_offs=("series", SERIES, "round2"), moves=None, before=(), min_read=0.5,
        windows=[window("night before the airflow, rest", "20261112/block01", "2026-11-12 00:06:00",
                        "2026-11-12 05:32:00", "dark"),
                 window("day before the airflow, active", "20261112/block01", "2026-11-12 05:32:00",
                        "2026-11-12 14:48:00", "light"),
                 window("first hours after the airflow, rest", "20261113/block01", "2026-11-13 03:02:00",
                        "2026-11-13 05:32:00", "dark"),
                 window("day after the airflow, active", "20261113/block01", "2026-11-13 05:32:00",
                        "2026-11-13 19:32:00", "light")]),
    "3": dict(
        folder=f"{RAW}/tagsec14", wells=f"{RAW}/tagsec14/wells_r3a.json", group="perturbation 1",
        cut_offs=("series", SERIES, "round3"), moves=None, before=(), min_read=0.5,
        windows=[window("baseline day, active", "20261116/block01", "2026-11-17 05:33:00", "2026-11-17 19:32:00",
                        "light"),
                 window("baseline night, rest", "20261116/block01", "2026-11-17 19:32:00", "2026-11-18 05:33:00",
                        "dark"),
                 window("night after the perturbation, rest", "20261118/block01", "2026-11-18 20:45:00",
                        "2026-11-19 05:33:00", "dark")]),
    "4": dict(
        folder=f"{RAW}/tagsec14", wells=f"{RAW}/tagsec14/wells_r4a.json", group="sleep deprivation",
        cut_offs=("series", SERIES, "round3_4"), moves="round4_20261124/aruco/before_after_20261125_b01_ants.tsv",
        before=("20261124/block01",), min_read=0.5,
        windows=[window("day before the tubes, active", "20261124/block01", "2026-11-24 09:44:00",
                        "2026-11-24 18:06:00", "light"),
                 window("first night after the tubes, rest", "20261125/block01", "2026-11-25 19:32:00",
                        "2026-11-26 05:33:00", "dark"),
                 window("day after the tubes, active", "20261125/block01", "2026-11-26 05:33:00",
                        "2026-11-26 12:11:00", "light")]),
    "5": dict(
        folder=f"{RAW}/tagsec5", wells=f"{RAW}/tagsec5/wells_round5.json", group="manipulation",
        cut_offs=("summary", "summary_20261212_revised/tables/period_cuts.tsv", "round5"), moves=None, before=(),
        min_read=0.5, avoid_tags=(4, 7, 21, 47, 49, 54),
        windows=[window("day before, active", "20261205/block01", "2026-12-06 05:32:00", "2026-12-06 19:32:00",
                        "light"),
                 window("night before, rest", "20261205/block01", "2026-12-06 19:32:00", "2026-12-07 05:32:00",
                        "dark"),
                 window("day after, active", "20261208/block01", "2026-12-08 08:35:00", "2026-12-08 19:32:00",
                        "light"),
                 window("first night after, rest", "20261208/block01", "2026-12-08 19:32:00", "2026-12-09 05:32:00",
                        "dark")]),
}


def label_of(block):
    """'20261118/block01' -> '20261118_b01', as the files are named."""
    day, number = re.fullmatch(r"(\d{8})/block(\d+)", block).groups()
    return f"{day}_b{number}"


def read_tsv(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def _slice(xy, sec0, start, end):
    """The seconds of [start, end) of one cup's track, or None if they are not all in the file."""
    first = int((start - REF).total_seconds()) - sec0
    last = int((end - REF).total_seconds()) - sec0
    return xy[first:last].astype(float) if 0 <= first < last <= len(xy) else None


def _pairs(track):
    """(still, moving): per second after the first, whether the tag is read in both and has stayed or moved."""
    seen = np.isfinite(track[:, 0])
    both = seen[1:] & seen[:-1]
    step = np.hypot(*np.nan_to_num(np.diff(track, axis=0)).T)
    return both & (step <= STILL_MM), both & (step > STILL_MM)


def measures(xy, sec0, start, end):
    """rest_min_h, read (share of the seconds) and moving_s of one cup in a window; None if it is not in the file."""
    track = _slice(xy, sec0, start, end)
    if track is None:
        return None
    still, moving = _pairs(track)
    return dict(rest_min_h=float(still.sum()) / len(track) * 60, read=float(np.isfinite(track[:, 0]).mean()),
                moving_s=int(moving.sum()))


def bins(xy, sec0, start, end):
    """[{start, moving (min per h), read}] for the whole 10-min bins of a window."""
    track = _slice(xy, sec0, start, end)
    found = []
    for at in range(0, (len(track) if track is not None else 0) - BIN_S + 1, BIN_S):
        piece = track[at:at + BIN_S]
        found.append(dict(start=start + dt.timedelta(seconds=at), moving=float(_pairs(piece)[1].sum()) / BIN_S * 60,
                          read=float(np.isfinite(piece[:, 0]).mean())))
    return found


def ok_tags(path):
    """{cup: tag ID} of the cups that have one row, with status ok and a tag."""
    rows = read_tsv(path)
    once = {cup for cup, n in Counter(row["cup"] for row in rows).items() if n == 1}
    return {int(row["cup"]): int(row["tag_id"]) for row in rows
            if row["cup"] in once and row["status"] == "ok" and row["tag_id"].isdigit()}


def ants(config, records):
    """[{key, tag, cups: {block: cup}}]: the ants that can be followed through every block of the windows.

    key is the cup of the ant (in a round where ants change cups: its cup before the move).
    """
    folder = Path(records) / config["folder"]
    blocks = sorted({w.block for w in config["windows"]})
    tags = {block: ok_tags(folder / f"ids_{label_of(block)}.tsv") for block in blocks}
    if config["moves"]:
        moved = [(int(row["cup_before"]), int(row["cup_after"]), int(row["tag_id"]))
                 for row in read_tsv(Path(records) / config["moves"]) if row["use"] == "1"]
        wanted = [dict(key=before, tag=tag, cups={b: before if b in config["before"] else after for b in blocks})
                  for before, after, tag in moved]
    else:
        wanted = [dict(key=cup, tag=tag, cups={b: cup for b in blocks}) for cup, tag in tags[blocks[0]].items()]
    return sorted((ant for ant in wanted if ant["tag"] not in config.get("avoid_tags", ())
                   and all(tags[b].get(cup) == ant["tag"] for b, cup in ant["cups"].items())),
                  key=lambda ant: ant["key"])


def cut_offs(config, records):
    """{key: time}: when an ant was left out of the analyses (dead, or its tag no longer read)."""
    if not config["cut_offs"]:
        return {}
    kind, path, view = config["cut_offs"]
    rows = [row for row in read_tsv(Path(records) / path) if row["round"] == view]
    if kind == "series":
        return {int(row["cup"]): dt.datetime.strptime(row["left_out_after"], "%Y-%m-%d %H:%M")
                for row in rows if row["left_out_after"]}
    found = {}
    for row in rows:
        named = re.match(r"cup (\d+)", row["ant"])
        if not named:
            raise ValueError(f"{path}: '{row['ant']}' does not name an ant as 'cup N ...'")
        if row["stop_s"]:
            found[int(named.group(1))] = REF + dt.timedelta(seconds=float(row["stop_s"]))
    return found


def tables(config, records, groups):
    """The rest table and the 10-min table of a round, as pick_clips.py reads them, and who was left out.

    groups: {group: cups} of the catalog (keys of the ants), or None when the round has one group only.
    Returns rest_rows, bin_rows, ants {key: ant} of the candidates, left_out {reason: number of ants}.
    """
    folder, windows = Path(records) / config["folder"], config["windows"]
    seconds = {}
    for block in {w.block for w in windows}:
        with np.load(folder / f"tagsec_{label_of(block)}.npz") as file:
            seconds[block] = (list(file["cups"]), int(file["sec0"]), file["xy"])
    gone, last = cut_offs(config, records), max(w.end for w in windows)
    rest_rows, bin_rows, kept, left_out = [], [], {}, Counter()
    for ant in ants(config, records):
        group = config["group"] if groups is None else next((g for g, cups in groups.items() if ant["key"] in cups), None)
        if group is None:
            left_out["in no group of the catalog"] += 1
            continue
        if ant["key"] in gone and gone[ant["key"]] < last:
            left_out["dead or tag lost before the last window ends"] += 1
            continue
        if any(ant["cups"][w.block] not in seconds[w.block][0] for w in windows):
            left_out["its cup is not in the per-second file"] += 1
            continue
        tracks = []
        for w in windows:
            cups, sec0, xy = seconds[w.block]
            tracks.append((xy[cups.index(ant["cups"][w.block])], sec0))
        found = [measures(track, sec0, w.start, w.end) for (track, sec0), w in zip(tracks, windows)]
        if any(m is None for m in found):
            left_out["a window is not in the per-second file"] += 1
            continue
        if any(m["read"] < config["min_read"] for m in found):
            left_out[f"tag read in less than {config['min_read']:.0%} of a window".replace("%", " %")] += 1
            continue
        kept[ant["key"]] = ant
        name = dict(cup=str(ant["key"]), tag=str(ant["tag"]))
        for (track, sec0), w, m in zip(tracks, windows, found):
            rest_rows.append({**name, "group": group, "window": w.kind, "rest_min_h": f"{m['rest_min_h']:.3f}"})
            bin_rows += [{**name, "bin_start": f"{b['start']:%Y-%m-%d %H:%M}", "moving_min_h": f"{b['moving']:.1f}",
                          "tag_read_share": f"{b['read']:.3f}"} for b in bins(track, sec0, w.start, w.end)]
    return dict(rest_rows=rest_rows, bin_rows=bin_rows, ants=kept, left_out=dict(left_out))

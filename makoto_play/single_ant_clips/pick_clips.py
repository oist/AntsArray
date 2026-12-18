#!/usr/bin/env python3
"""Propose the representative ants and moments of a round as rows of the clip list.

  python pick_clips.py --records Z:/.../single_ants/_records --root Z:/.../single_ants \
      --page Z:/.../_records/index.html --round 6 --out OUT/clips_round6.tsv

Rules (the result is a proposal: edit the rows, or add rows by hand, before cutting):
- Per group, the cup whose ants rest (min per h) nearest to the group's median in every day and night
  window: the mean over the windows of |rest - median| / interquartile range. Only ants that belong
  to the group in every window are candidates, and a cup only if all of its ants are.
- A cup that one camera sees whole is taken if it is within 10 % of the nearest cup.
- Per moment, a 10-min bin of the round's activity table in which the tags are read well (in 80 %
  of the seconds for "active", 90 % for "rest"; if there is none, the next lower step of READ): for
  "active" the bin nearest to the upper quartile of the time moving, for "rest" the bin with the
  least moving, nearest to the middle of the window. Within the bin, the stretch with the longest
  ("active") or the shortest ("rest") path of the tags, among the stretches in which every tag is
  read in half of the frames or more.
Round 6 is chosen from its own rest table by window; rounds 1 to 5 have none, so there the same two tables
are made from the per-second tag positions (tagsec_rounds.py holds their windows and files).
A log is written next to the output, in logs/.
"""
import argparse
import csv
import datetime as dt
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import clip_table
import stitch
import tag_tracks
import tagsec_rounds
import video

SLACK = 0.10             # a one-camera cup this close to the nearest cup is taken instead
MIN_SPREAD = 1.0         # min per h: floor of the interquartile range
READ = {"active": (0.8, 0.6), "rest": (0.9, 0.7, 0.5)}     # share of the seconds with the tags read: tried in turn
READ_STRETCH = 0.5       # share of the frames of the chosen stretch in which every tag must be read
BIN_MIN = 10

ROUNDS = {
    "6": dict(
        rest="round6_20261211/ld_dd_20261217/tables/rest_by_window.tsv",
        bins="round6_20261211/ld_dd_20261217/tables/actogram_10min.tsv",
        wells="round6_20261211/one_vs_two_ants_20261215/inputs/wells_round6.json",
        source="round6_20261211/ld_dd_20261217/tables/rest_by_window.tsv + actogram_10min.tsv",
        # group of the clip list, its name in the rest table, ants per cup
        groups=[("one ant", "one ant", 1), ("two ants", "two living ants", 2)],
        # what the clip shows, light, wanted, block, from, until
        moments=[
            ("LD day, active", "light", "active", "20261211/block01", "2026-12-13 05:32:00", "2026-12-13 19:32:00"),
            ("LD night, rest", "dark", "rest", "20261211/block01", "2026-12-12 19:32:00", "2026-12-13 05:32:00"),
            ("DD former day, active", "dark", "active", "20261214/block01", "2026-12-15 05:32:00",
             "2026-12-15 19:32:00"),
            ("DD former night, rest", "dark", "rest", "20261214/block01", "2026-12-14 19:32:00",
             "2026-12-15 05:32:00"),
        ],
    ),
}


def read_tsv(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def distances(rows, group, per_cup):
    """{cup: how far its ants rest from the group's median, in interquartile ranges, mean over the windows}."""
    by_ant = defaultdict(dict)
    for row in rows:
        try:
            rest = float(row["rest_min_h"])
        except ValueError:
            rest = None
        by_ant[(int(row["cup"]), int(row["tag"]))][row["window"]] = (row["group"], rest)
    windows = sorted({row["window"] for row in rows})
    cups = defaultdict(list)
    for ant, seen in by_ant.items():
        if len(seen) == len(windows) and all(g == group and rest is not None for g, rest in seen.values()):
            cups[ant[0]].append(ant)
    whole = {cup: members for cup, members in cups.items() if len(members) == per_cup}
    if not whole:
        raise ValueError(f"no cup of the group '{group}' has {per_cup} ant(s) that belong to it in every window")
    members = [ant for found in whole.values() for ant in found]
    far = defaultdict(list)
    for window in windows:
        rests = {ant: by_ant[ant][window][1] for ant in members}
        low, middle, high = np.percentile(list(rests.values()), [25, 50, 75])
        for ant, rest in rests.items():
            far[ant].append(abs(rest - middle) / max(high - low, MIN_SPREAD))
    return {cup: float(np.mean([np.mean(far[ant]) for ant in found])) for cup, found in whole.items()}


def representative(found, one_camera, slack=SLACK):
    """(cup, note): the nearest cup, or a one-camera cup that is nearly as near."""
    order = sorted(found, key=lambda cup: (found[cup], cup))
    near = [cup for cup in order if found[cup] <= found[order[0]] * (1 + slack)]
    cup = next((c for c in near if c in one_camera), order[0])
    note = (f"rest nearest to the group median over all day and night windows: distance {found[cup]:.2f}, "
            f"rank {order.index(cup) + 1} of {len(order)} cups; ")
    note += "one camera sees the whole cup" if cup in one_camera else "stitched from several cameras"
    if cup != order[0]:
        note += f" (cup {order[0]} is nearer at {found[order[0]]:.2f} but needs stitching)"
    return cup, note


def pick_bin(bins, wanted):
    """The 10-min bin for a moment; bins: [{start, moving (min per h), read (share of the seconds)}]."""
    for read in READ[wanted]:
        usable = [b for b in bins if b["read"] >= read and (wanted == "rest" or b["moving"] > 0)]
        if usable and wanted == "active":
            target = float(np.percentile([b["moving"] for b in usable], 75))
            return min(usable, key=lambda b: (abs(b["moving"] - target), b["start"]))
        if usable:
            least = min(b["moving"] for b in usable)
            middle = bins[0]["start"] + (bins[-1]["start"] - bins[0]["start"]) / 2
            return min((b for b in usable if b["moving"] == least), key=lambda b: (abs(b["start"] - middle), b["start"]))
    raise ValueError(f"no 10-min bin with the tags read well enough for '{wanted}'")


def pick_stretch(walked, read, wanted):
    """Index of the stretch with the longest ("active") or shortest ("rest") path, among those read well enough.

    walked: path per stretch; read: share of its frames in which every tag was read.
    """
    walked, read = np.asarray(walked, float), np.asarray(read, float)
    usable = np.flatnonzero(read >= min(READ_STRETCH, read.max()))
    best = np.argmax(walked[usable]) if wanted == "active" else np.argmin(walked[usable])
    return int(usable[best])


def clip_id(round_id, group, cup, kind):
    def slug(text):
        return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return f"r{slug(round_id)}_{slug(group)}_cup{cup:02d}_{slug(kind)}"


def bins_of(rows, cup, tags, start, end):
    """The cup's bins in [start, end): time moving summed over its ants, tag reading of the worst ant."""
    by_bin = defaultdict(dict)
    for row in rows:
        if int(row["cup"]) == cup and int(row["tag"]) in tags:
            when = dt.datetime.strptime(row["bin_start"], "%Y-%m-%d %H:%M")
            if start <= when < end:
                by_bin[when][int(row["tag"])] = (float(row["moving_min_h"]), float(row["tag_read_share"]))
    return [dict(start=when, moving=sum(v[0] for v in seen.values()), read=min(v[1] for v in seen.values()))
            for when, seen in sorted(by_bin.items()) if len(seen) == len(tags)]


def refine(block, matrices, well, radius, px_per_mm, tags, bin_start, wanted, seconds):
    """(start, how): the stretch of the bin with the longest or the shortest path of the tags."""
    centre = (well["x"], well["y"])
    first = max(0, clip_table.frame_at(block, bin_start))
    count = min(int(round(BIN_MIN * 60000 / block.ms_per_frame)), clip_table.usable_frames(block) - first)
    data = block.folder / "data"
    reads = [tag_tracks.tag_reads(data, video.find_video(block.folder, number)[2], matrices[number - 1], first, count,
                            tag_tracks.chunk_frames(data))
             for number, _ in stitch.needed_cameras(stitch.Window(centre, radius, 160, px_per_mm), matrices)]
    found = tag_tracks.tracks(np.vstack(reads), tags, centre, radius, count)
    seen = [track for track in found.values() if track]
    if not seen:
        return bin_start, "the start of the bin (no tag read in it)"
    total = np.sum([tag_tracks.paths(track.xy / px_per_mm, video.FPS, int(seconds)) for track in seen], axis=0)
    if not len(total):
        return bin_start, "the start of the bin (what is left of the block is shorter than the clip)"
    frames = int(seconds) * video.FPS
    read = [min(track.read[s * video.FPS:s * video.FPS + frames].mean() for track in seen) for s in range(len(total))]
    second = pick_stretch(total, read, wanted)
    start = clip_table.time_of(block, first + second * video.FPS) + dt.timedelta(milliseconds=500)
    which = "longest" if wanted == "active" else "shortest"
    return start.replace(microsecond=0), (f"the {seconds:g} s with the {which} path of the tags "
                                          f"({total[second]:.0f} mm; tags read in {read[second]:.0%} of the frames)")


def table_plan(config, records):
    """Round 6: the choice is made from the round's own rest table and its 10-min table."""
    rest_rows = read_tsv(records / config["rest"])
    labels = {label for _, label, _ in config["groups"]}
    tags = defaultdict(set)
    for row in rest_rows:
        if row["group"] in labels:
            tags[int(row["cup"])].add(int(row["tag"]))
    moments = [(kind, light, wanted, block, *(dt.datetime.strptime(t, clip_table.TIME) for t in (start, end)))
               for kind, light, wanted, block, start, end in config["moments"]]
    return dict(rest_rows=rest_rows, bin_rows=read_tsv(records / config["bins"]), wells=config["wells"],
                source=config["source"], groups=config["groups"], moments=moments,
                cup_at=lambda key, block: key, tags_of=lambda key: sorted(tags[key]), about=lambda key: "")


def tagsec_plan(round_id, records, page):
    """Rounds 1 to 5: the same two tables, made from the per-second tag positions (see tagsec_rounds.py)."""
    config = tagsec_rounds.ROUNDS[round_id]
    entry = next((r for r in page["rounds"] if r["round"] == round_id), None)
    if entry is None:
        raise ValueError(f"round {round_id} is not on the catalog page")
    grouping = entry["groupings"].get(config["group"])
    groups = {name: set(entry["cups"]) for name, entry in grouping.items()} if grouping else None
    found = tagsec_rounds.tables(config, records, groups)
    print(f"candidates: {len(found['ants'])} ants read and alive in every window; left out: {found['left_out'] or 'none'}")
    ants = found["ants"]
    moved = "cup {} before the ants changed cups; " if config["moves"] else ""
    source = (f"{config['folder']} (tagsec_<block>.npz, ids_<block>.tsv: the tag of every cup per second)"
              + (f" + {config['cut_offs'][1]}" if config["cut_offs"] else "")
              + (f" + {config['moves']}" if config["moves"] else ""))
    return dict(rest_rows=found["rest_rows"], bin_rows=found["bin_rows"], wells=config["wells"], source=source,
                groups=[(name, name, 1) for name in (sorted(groups) if groups else [config["group"]])],
                moments=[(w.kind, w.light, w.wanted, w.block, w.start, w.end) for w in config["windows"]],
                cup_at=lambda key, block: ants[key]["cups"][block], tags_of=lambda key: [ants[key]["tag"]],
                about=lambda key: moved.format(key))


def propose(plan, round_id, records, blocks, seconds):
    wells = json.loads((records / plan["wells"]).read_text())
    by_cup = {well["well"]: well for well in wells["wells"]}
    radius, px_per_mm = wells["cup_radius_px"], wells["board_px_per_mm"]
    names = sorted({moment[3] for moment in plan["moments"]})
    for name in names:
        if name not in blocks:
            raise ValueError(f"{name}: not a block of the catalog page")
        if not clip_table.usable_frames(blocks[name]):
            raise ValueError(f"{name}: {blocks[name].problem}")
        if not blocks[name].hmats:
            raise ValueError(f"{name}: the catalog page names no homographies for this block")
    matrices = {name: np.load(records / blocks[name].hmats)["H"] for name in names}
    whole = {name: {cup for cup, well in by_cup.items() if len(stitch.needed_cameras(
        stitch.Window((well["x"], well["y"]), radius, 160, px_per_mm), matrices[name])) == 1} for name in names}
    rows = []
    for group, label, per_cup in plan["groups"]:
        found = distances(plan["rest_rows"], label, per_cup)
        one_camera = {key for key in found if all(plan["cup_at"](key, name) in whole[name] for name in names)}
        key, note = representative(found, one_camera)
        tags = plan["tags_of"](key)
        print(f"{group}: cup {key}, IDs {tags}; {plan['about'](key)}{note}")
        for kind, light, wanted, block_name, start, end in plan["moments"]:
            cup = plan["cup_at"](key, block_name)
            block = blocks[block_name]
            limit = clip_table.time_of(block, clip_table.usable_frames(block))      # no bin after a missed frame
            usable = [b for b in bins_of(plan["bin_rows"], key, set(tags), start, end)
                      if b["start"] + dt.timedelta(minutes=BIN_MIN) <= limit]
            chosen = pick_bin(usable, wanted)
            begin, how = refine(blocks[block_name], matrices[block_name], by_cup[cup], radius, px_per_mm, tags,
                                chosen["start"], wanted, seconds)
            added = ", the ants added up" if len(tags) > 1 else ""
            why = (f"{plan['about'](key)}{note}; 10-min bin {chosen['start']:%m-%d %H:%M} (moving "
                   f"{chosen['moving']:.0f} min per h{added}, tags read {chosen['read']:.0%}); {how}")
            rows.append(dict(id=clip_id(round_id, group, cup, kind), round=round_id, block=block_name, cup=cup,
                             tags=";".join(map(str, tags)), group=group, kind=kind, light=light,
                             start=f"{begin:{clip_table.TIME}}", seconds=f"{seconds:g}", wells=plan["wells"],
                             why=why, source=plan["source"]))
            print(f"  {kind}: cup {cup}, {begin:{clip_table.TIME}} for {seconds:g} s; {how}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("records", "root", "page", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--round", required=True, choices=sorted({*ROUNDS, *tagsec_rounds.ROUNDS}))
    parser.add_argument("--seconds", type=float, default=30)
    args = parser.parse_args()
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    with clip_table.Tee(args.out.parent / "logs" / f"pick_clips_log_{stamp}.txt"):
        print(f"pick_clips.py {stamp}: round {args.round}, page {args.page}")
        try:
            page = clip_table.load_page(args.page)
            blocks = clip_table.blocks_of(page, args.root)
            plan = table_plan(ROUNDS[args.round], args.records) if args.round in ROUNDS \
                else tagsec_plan(args.round, args.records, page)
            rows = propose(plan, args.round, args.records, blocks, args.seconds)
            clip_table.write_clips(args.out, rows)
            for clip in clip_table.read_clips(args.out):
                clip_table.placed(clip, blocks)
        except (ValueError, OSError, KeyError) as error:
            args.out.unlink(missing_ok=True)        # a list with a row that cannot be cut is not left behind
            print(f"FAILED, no list written: {type(error).__name__}: {error}")
            return 1
        print(f"wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

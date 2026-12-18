"""Count the ants each analysis used: writes the catalog tables samples.tsv and sample_ants.tsv (read by samples.py).

    python makoto_play/single_ant_catalog/count_samples.py \
        --records Z:/ReiterU/Ants/basler/single_ants/_records \
        --page    Z:/ReiterU/Ants/basler/single_ants/_records/index.html \
        --out     <folder>          (then copy samples.tsv and sample_ants.tsv to <records>/catalog/)

ANALYSES lists the analyses in the records that have a per-ant table: the tables an analysis is counted from, what
makes an ant count as used there, and the numbers its documents state (the count stops if it gets another one).
Figures without a per-ant table (the round-2 actogram, the round-3 heat maps of every cup) are not counted.

The census of the built page (its occupants, blocks and groupings) gives
- the individual, one name of an ant in every analysis and round. Round 2 and its airflow set 2p share their cups, so
  cup + tag ID name the ant in both. In round 3 an ant that changed cups (swapped_in) keeps the cup it came from. A
  round-4 ant, named by its cup before the tubes, is the round-3 ant read with that tag in that cup, or else an ant of
  round 4; an ant found only after the tubes and not matched is "new", an ant of its own.
- the group: the round's grouping by the cup (round 4: the cup before the tubes); none in rounds 1, 2 and 2p.
Every run logs to <out>/logs/.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import namedtuple
from datetime import datetime, timedelta
from pathlib import Path

from build_catalog import TeeLog
from records import read_tsv
from samples import ANALYSIS_COLUMNS, ANT_COLUMNS, load_samples

# cup_before: the cup before a manipulation, where the ant is identified and grouped (round 4 after the tubes)
Hit = namedtuple("Hit", "round ant cup tag cup_before new", defaults=(None, False))
Analysis = namedtuple("Analysis", "id title made folder tables counted source read expect", defaults=({},))
NAME = re.compile(r"(?:(new):? )?cup (\d+) ID (\S+?)(?: \((\d{8})\))?")
SHORT = re.compile(r"(\d+):(\S+)")          # round-3 perturbation table: "cup:tag ID"
TIME = "%Y-%m-%d %H:%M:%S"
AIRFLOW_END = datetime(2026, 11, 13, 3, 0)  # the 2p tables name the cup; its ant is the one in it then
BEFORE_TUBES = "20261124"                   # rest series round 4: the block before the tubes
NOT_FOLLOWED = "seen only after the tubes"     # a round-4 ant not matched to an ant before the tubes


def parse_ant(text):
    """(cup, tag ID, block day or None, new) of an analysis's ant name."""
    m = NAME.fullmatch(text)
    if m:
        return int(m.group(2)), m.group(3), m.group(4), bool(m.group(1))
    m = SHORT.fullmatch(text)
    if m:
        return int(m.group(1)), m.group(2), None, False
    raise ValueError(f"not an ant name: {text!r}")


class Census:
    """Who was in which cup (the built page's occupants), the rounds' groupings and the start of 2p."""

    def __init__(self, data):
        self.pairs, out_cup = {}, {}
        for o in data["occupants"]:
            if o["tag_id"]:
                self.pairs.setdefault(o["round"], set()).add((o["cup"], o["tag_id"]))
            if o["status"] == "swapped_out":
                out_cup[(o["round"], o["block"], o["tag_id"])] = o["cup"]
        self.came_from = {}
        for o in data["occupants"]:
            if o["status"] == "swapped_in":
                key = (o["round"], o["block"], o["tag_id"])
                if key not in out_cup:
                    raise ValueError(f"round {o['round']} {o['block']} cup {o['cup']}: swapped_in ID {o['tag_id']} "
                                     "has no swapped_out row")
                self.came_from[(o["round"], o["cup"], o["tag_id"])] = out_cup[key]
        self.groups = {}
        for r in data["rounds"]:
            if r["groupings"]:
                first = next(iter(r["groupings"].values()))
                self.groups[r["round"]] = {cup: g for g, v in first.items() for cup in v["cups"]}
        starts = [b["facts"]["frame0"] for b in data["blocks"] if b["round"] == "2p" and (b.get("facts") or {}).get("frame0")]
        self.start_2p = datetime.strptime(min(starts)[:19], TIME) if starts else None

    def individual(self, rid, cup, tag, new=False):
        """One name of the ant over all analyses and rounds."""
        if new:
            return f"{rid}/new cup {cup} ID {tag}"
        name = f"cup {cup} ID {tag}" if tag else f"cup {cup} (no tag)"
        if rid == "4":
            if (cup, tag) not in self.pairs.get("3", set()):
                return f"4/{name}"
            # A matched ant may have changed cups in round 3. Trace that swap below so both rounds use its original cup.
            rid = "3"
        if rid == "3" and (rid, cup, tag) in self.came_from:
            return f"3/cup {self.came_from[(rid, cup, tag)]} ID {tag}"
        return f"{'2' if rid == '2p' else rid}/{name}"

    def group(self, rid, cup, new=False):
        if rid not in self.groups:
            return ""
        if new:
            return NOT_FOLLOWED
        if cup not in self.groups[rid]:
            raise ValueError(f"round {rid} cup {cup}: no group")
        return self.groups[rid][cup]

    def round_of_hour(self, hour):
        """Round 2 or its airflow set 2p for a clock hour of the rest series: where the middle of the hour lies.
        Both the hour and the block's frame 0 are JST wall-clock times without a zone."""
        if self.start_2p is None:
            raise ValueError("the page has no block of round 2p with a frame 0: build it with every round")
        middle = datetime.strptime(hour, "%Y-%m-%d %H:%M") + timedelta(minutes=30)
        return "2p" if middle >= self.start_2p else "2"


def rows_of(aid, hits, census):
    """sample_ants.tsv rows of one analysis: one per round and ant name (an ant named twice is one row)."""
    out, seen = [], {}
    for h in hits:
        at = h.cup if h.cup_before is None else h.cup_before
        ind = census.individual(h.round, at, h.tag, h.new)
        key = (h.round, h.ant)
        if key in seen:
            if seen[key] != ind:
                raise ValueError(f"{aid} round {h.round}: {h.ant!r} names two ants ({seen[key]}, {ind})")
            continue
        seen[key] = ind
        out.append([aid, h.round, census.group(h.round, at, h.new), h.ant, ind])
    return out


def tube_hit(name, cup, tag, matched):
    """A round-4 row of the rest series, a cup in one block: before the tubes the cup is the cup before; after them the
    ant is found by (cup after, tag ID) in the before/after table, or else it is new."""
    if parse_ant(name)[2] == BEFORE_TUBES:
        return Hit("4", name, cup, tag)
    if (cup, tag) in matched:
        return Hit("4", name, cup, tag, matched[(cup, tag)])
    return Hit("4", name, cup, tag, new=True)


# ---------- the analyses' own tables ----------
def _value(text):
    return text not in ("", "nan", "NaN")


def _tags_at(rows, when):
    """cup -> tag ID of the stay that holds at ``when`` (an ant table with in_cup_from / in_cup_until)."""
    out = {}
    for r in rows:
        a = datetime.strptime(r["in_cup_from"][:19], TIME) if r["in_cup_from"] else datetime.min
        z = datetime.strptime(r["in_cup_until"][:19], TIME) if r["in_cup_until"] else datetime.max
        if a <= when < z:
            if int(r["cup"]) in out:
                raise ValueError(f"cup {r['cup']}: two ants at {when}")
            out[int(r["cup"])] = r["tag_id"]
    return out


def read_2p_activity(rec, census):
    base = rec / "round2_perturbation_20261112"
    cups = {int(r["cup"]) for r in read_tsv(base / "activity" / "perturb_activity_20261112_per_ant.tsv") if _value(r["diff_pp"])}
    cups |= {int(r["cup"]) for r in read_tsv(base / "activity" / "perturb_night_window_20261112_per_ant.tsv")
             if _value(r["moving_pct"])}
    tags = _tags_at(read_tsv(base / "cup_tag_ids_perturb_20261112.tsv"), AIRFLOW_END)
    missing = sorted(cups - set(tags))
    if missing:
        raise ValueError(f"2p activity: no ant in the ant table at {AIRFLOW_END} for cups {missing}")
    return [Hit("2p", f"cup {c}", c, tags[c]) for c in sorted(cups)]


def read_perturbation1(rec, census):
    hits = []
    for r in read_tsv(rec / "round3_20261116" / "aruco" / "perturb1_ants.tsv"):
        if _value(r["log2_ratio"]):
            cup, tag, _, _ = parse_ant(r["ant"])
            hits.append(Hit("3", r["ant"], cup, tag))
    return hits


def tubes_reader(day):
    def read(rec, census):
        rows = read_tsv(rec / "round4_20261124" / "aruco" / f"before_after_{day}_b01_ants.tsv")
        return [Hit("4", f"cup {r['cup_before']} ID {r['tag_id']}", int(r["cup_before"]), r["tag_id"])
                for r in rows if r["use"] == "1"]
    return read


def _found_after_tubes(rec):
    rows = read_tsv(rec / "round4_20261124" / "aruco" / "before_after_20261125_b01_ants.tsv")
    return {(int(r["cup_after"]), r["tag_id"]): int(r["cup_before"]) for r in rows if r["cup_after"] and r["tag_id"]}


REST_JOINED_VIEWS = {"round3_4", "round3_4_role"}   # the same ants as rounds 3 and 4, followed as one record


def read_rest_series(rec, census):
    folder = rec / "rest_series_20261127"
    parts = {}
    for r in read_tsv(folder / "series_round2_hourly.tsv"):
        if r["use"] == "1":
            parts.setdefault(r["ant"], set()).add(census.round_of_hour(r["hour"]))
    matched, hits = _found_after_tubes(rec), []
    for r in read_tsv(folder / "series_ants.tsv"):
        if float(r["hours_used"] or 0) <= 0:
            continue
        view, cup, tag = r["round"], int(r["cup"]), r["tag_id"]
        if view in ("round1", "round3"):
            hits.append(Hit(view[-1], r["ant"], cup, tag))
        elif view == "round2":
            if r["ant"] not in parts:
                raise ValueError(f"rest series round2: {r['ant']} has used hours but none in the hourly table")
            hits += [Hit(rid, r["ant"], cup, tag) for rid in sorted(parts[r["ant"]])]
        elif view == "round4":
            hits.append(tube_hit(r["ant"], cup, tag, matched))
        elif view not in REST_JOINED_VIEWS:
            raise ValueError(f"rest series: unknown view {view!r} (add it to read_rest_series)")
    return hits


def read_airflow(rec, census):
    rows = read_tsv(rec / "rest_series_20261127" / "airflow" / "airflow_ants.tsv")
    return [Hit("2p", f"cup {r['cup']} ID {r['tag_id']}", int(r["cup"]), r["tag_id"]) for r in rows if _value(r["rest_min_h"])]


CLOCK_PERIODS = {"round1": {"LD": "1", "DD": "1"}, "round2": {"LD": "2", "DD": "2", "after airflow": "2p"},
                 "round3": {"before": "3", "after perturbation 1": "3"},
                 "round4": {"before the tubes": "4", "after the tubes": "4"}, "round5": {"before": "5", "after": "5"}}


def read_bout_clock(rec, census):
    hits = []
    for table in ("clock_phase.tsv", "clock_nights_ants.tsv"):
        for r in read_tsv(rec / "bout_clock_20261211" / table):
            rid = CLOCK_PERIODS.get(r["round"], {}).get(r["period"])
            if rid is None:
                raise ValueError(f"bout clock {table}: unknown period {r['round']} / {r['period']}")
            cup, tag, _, new = parse_ant(r["ant"])
            hits.append(Hit(rid, r["ant"], cup, tag, new=new))
    return hits


SUMMARY_ROUNDS = {"round2": "2", "round3": "3", "round5": "5"}
SUMMARY_MANIPS = {"R2p": "2p", "R3": "3", "R4": "4", "R4b": "4", "R5": "5"}
RHYTHM_PERIODS = {("round2", "LD"), ("round2", "DD"), ("round3", "before"), ("round5", "before")}


def _ant_hit(rounds, key, name):
    """A hit of the round ``rounds[key]`` (a table's own round or manipulation name)."""
    if key not in rounds:
        raise ValueError(f"unknown round or manipulation {key!r} (known: {sorted(rounds)})")
    cup, tag, _, new = parse_ant(name)
    return Hit(rounds[key], name, cup, tag, new=new)


def read_summary(rec, census):
    t = rec / "summary_20261212_revised" / "tables"
    hits = [_ant_hit(SUMMARY_ROUNDS, r["round"], r["ant"]) for r in read_tsv(t / "phase_ants.tsv")]
    return hits + [_ant_hit(SUMMARY_MANIPS, r["manip"], r["ant"]) for r in read_tsv(t / "window_ants.tsv")
                   if _value(r["change"])]


def read_rhythm(rec, census):
    rows = read_tsv(rec / "summary_20261212_revised" / "tables" / "phase_ants.tsv")
    return [_ant_hit(SUMMARY_ROUNDS, r["round"], r["ant"]) for r in rows if (r["round"], r["period"]) in RHYTHM_PERIODS]


def round6_reader(folder):
    def read(rec, census):
        rows = read_tsv(rec / "round6_20261211" / folder / "tables" / "ants.tsv")
        return [Hit("6", f"cup {r['cup']} ID {r['tag']}", int(r["cup"]), r["tag"]) for r in rows]
    return read


TUBES_RULE = ("use = 1 in the table: found again after the tubes by colony + tag ID, and not lying still (seen in half "
              "of the block with under 30 moving seconds).")
ANALYSES = [
    Analysis("S01", "Activity before and after the airflow night", "2026-11-14", "round2_perturbation_20261112/activity",
             ["round2_perturbation_20261112/activity/perturb_activity_20261112_per_ant.tsv",
              "round2_perturbation_20261112/activity/perturb_night_window_20261112_per_ant.tsv",
              "round2_perturbation_20261112/cup_tag_ids_perturb_20261112.tsv"],
             "The ant was in the same cup on every day compared. The tables name the cup; its ant is the one in the ant "
             "table at 03:00 on 11-13.", "round2_perturbation_20261112/README.md: Activity (ArUco)",
             read_2p_activity, {"2p": 29}),
    Analysis("S02", "Perturbation 1: each ant against its night before", "2026-11-19", "round3_20261116/aruco",
             ["round3_20261116/aruco/perturb1_ants.tsv"],
             "The ant has a value: it was in the cup the night before (11-17). The 5 ants new on 11-18 and cup 2 (no "
             "readable tag) have none; the two exchanged ants are followed by ant.",
             "round3_20261116/README.md: Perturbation 1", read_perturbation1, {"3": 35}),
    Analysis("S03", "Tubes: first night after, against earlier days", "2026-11-26", "round4_20261124/aruco",
             ["round4_20261124/aruco/before_after_20261125_b01_ants.tsv"], TUBES_RULE,
             "round4_20261124/README.md: First look: tag movement before and after", tubes_reader("20261125"), {"4": 35}),
    Analysis("S04", "Rest per ant and hour", "2026-11-27", "rest_series_20261127",
             ["rest_series_20261127/series_ants.tsv", "rest_series_20261127/series_round2_hourly.tsv",
              "round4_20261124/aruco/before_after_20261125_b01_ants.tsv"],
             "At least one used hour (1,800 s recorded, the tag seen in 10 % of them, before the ant's cut-off). Round 2 "
             "and its airflow set are one record here: an ant counts in the part with its used hours (an hour belongs "
             "where its middle lies). In round 4 a row is a cup in one block; after the tubes the ant is found by colony "
             "+ tag ID.", "rest_series_20261127/README.md: Measures; When an ant is left out", read_rest_series,
             {"1": 38}),
    Analysis("S05", "Airflow: the day after, against earlier days", "2026-11-27", "rest_series_20261127/airflow",
             ["rest_series_20261127/airflow/airflow_ants.tsv"],
             "A value in at least one window: the 29 cups of the first airflow analysis, with the tag worn on 11-13 (a "
             "value needs half of the window recorded and the tag seen in 10 % of it).",
             "rest_series_20261127/README.md: Airflow night", read_airflow, {"2p": 29}),
    Analysis("S06", "Tubes: second night after, against earlier days", "2026-12-01", "round4_20261124/aruco",
             ["round4_20261124/aruco/before_after_20261126_b01_ants.tsv"], TUBES_RULE,
             "round4_20261124/README.md: Second block after the manipulation", tubes_reader("20261126"), {"4": 30}),
    Analysis("S07", "Bout length by hour of the day", "2026-12-11", "bout_clock_20261211",
             ["bout_clock_20261211/clock_phase.tsv", "bout_clock_20261211/clock_nights_ants.tsv"],
             "The ant counts in a period: at least 6 recorded hours with the tag read in 20 % of them (a row needs 3 h "
             "in a light phase, or a whole night window). Round 2 = its light-dark and constant dark; 2p = after the "
             "airflow; round-4 ants are followed through the tubes by colony + tag ID.",
             "bout_clock_20261211/README.md: Ants and periods", read_bout_clock),
    Analysis("S08", "Summary of the bout lengths (reviewed)", "2026-12-12", "summary_20261212_revised",
             ["summary_20261212_revised/tables/phase_ants.tsv", "summary_20261212_revised/tables/window_ants.tsv"],
             "The ant counts in a baseline period (6 h recorded, 20 % seen), or has a change in a window after a "
             "manipulation (which needs an eligible baseline). R2p = after the airflow; round 4 = rounds 3 and 4 as one "
             "record.", "summary_20261212_revised/SUPPLEMENT.md: S1. Ants, light and coverage", read_summary),
    Analysis("S09", "Hidden levels, ultradian rhythm, constant dark", "2026-12-13", "rhythm_model_20261213",
             ["summary_20261212_revised/tables/phase_ants.tsv", "rhythm_model_20261213/tables/levels_scores.tsv"],
             "The ants of the summary's periods R2 LD, R2 DD, R3 before and R5 before: the model takes the ants of the "
             "reviewed summary.", "rhythm_model_20261213/REPORT.md: Data and words", read_rhythm,
             {"2": 40, "3": 45, "5": 36}),
    Analysis("S10", "One against two ants per cup", "2026-12-15", "round6_20261211/one_vs_two_ants_20261215",
             ["round6_20261211/one_vs_two_ants_20261215/tables/ants.tsv"],
             "The ant's own ID is read in its cup in at least 10 % of the block: 54 of 55 (the second ant of cup 13 "
             "never is). An ant whose tag is lost is used up to its last reading.",
             "round6_20261211/one_vs_two_ants_20261215/README.md: Data and words", round6_reader("one_vs_two_ants_20261215"),
             {"6": 54}),
    Analysis("S11", "Light-dark and constant dark as one record", "2026-12-17", "round6_20261211/ld_dd_20261217",
             ["round6_20261211/ld_dd_20261217/tables/ants.tsv"],
             "Every ant with its own tag read: the actograms show all 54; the comparison of light-dark with constant "
             "dark uses the 32 alive and read in every phase.",
             "round6_20261211/ld_dd_20261217/README.md: Main points; Data and words", round6_reader("ld_dd_20261217"),
             {"6": 54}),
]


# ---------- output ----------
def write_tables(out, analyses, rows):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    spec = [[a.id, a.title, a.made, a.folder, ";".join(a.tables), a.counted, a.source] for a in analyses]
    for name, header, body in (("samples.tsv", ANALYSIS_COLUMNS, spec), ("sample_ants.tsv", ANT_COLUMNS, rows)):
        if any("\t" in c or "\n" in c for r in body for c in map(str, r)):
            raise ValueError(f"{name}: a tab or line break in a cell")
        lines = ["\t".join(header)] + ["\t".join(map(str, r)) for r in body]
        (out / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def page_data(path):
    html = Path(path).read_text(encoding="utf-8")
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    if not m:
        raise ValueError(f"{path}: no page data")
    return json.loads(m.group(1))


def report(a, rows):
    """Print the count per round and group; stop when a number the analysis's documents state is not met."""
    per = {}
    for _, rid, group, _, ind in rows:
        per.setdefault(rid, {}).setdefault(ind, group)
    print(f"\n{a.id} {a.title} ({len(rows)} rows)")
    for rid, ants in per.items():
        groups = {}
        for g in ants.values():
            groups[g] = groups.get(g, 0) + 1
        want = a.expect.get(rid)
        by_group = ", ".join(f"{g or 'no group'} {n}" for g, n in groups.items())
        print(f"  round {rid}: {len(ants)} ants" + (f" ({by_group})" if set(groups) != {""} else "")
              + (f"; the documents: {want}" if want is not None else ""))
        if want is not None and want != len(ants):
            raise SystemExit(f"{a.id} round {rid}: {len(ants)} ants, the documents say {want}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--records", required=True, help="single_ants/_records folder")
    p.add_argument("--page", required=True, help="the built catalog page (its census)")
    p.add_argument("--out", required=True, help="folder for samples.tsv and sample_ants.tsv")
    args = p.parse_args(argv)
    rec, out = Path(args.records), Path(args.out)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with TeeLog(out / "logs" / f"count_samples_log_{stamp}.txt"):
        print(f"count_samples {stamp}: records={rec} page={args.page} out={out}")
        data = page_data(args.page)
        census, rows = Census(data), []
        for a in ANALYSES:
            a_rows = rows_of(a.id, a.read(rec, census), census)
            report(a, a_rows)
            rows += a_rows
        order, draft = [r["round"] for r in data["rounds"]], out / ".draft"
        write_tables(draft, ANALYSES, rows)
        s = load_samples(draft, rec, order, set(order))     # the build's own checks, before the tables replace any
        for name in ("samples.tsv", "sample_ants.tsv"):
            (draft / name).replace(out / name)
        draft.rmdir()
        print("\nper round, over all analyses: " + ", ".join(f"{rid} {v['n']}" + (f" (also in {v['also_in']})" if v["also_in"] else "")
                                                         for rid, v in s["rounds"].items()))
        print(f"all rounds: {s['total']['ants']} different ants (rounds add up to {s['total']['round_sum']})")
        print(f"wrote {out / 'samples.tsv'} and {out / 'sample_ants.tsv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()

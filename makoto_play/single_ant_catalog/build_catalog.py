"""Build the single-ant catalog page: one self-contained HTML file for collaborators.

    python makoto_play/single_ant_catalog/build_catalog.py \
        --records Z:/ReiterU/Ants/basler/single_ants/_records \
        --root    Z:/ReiterU/Ants/basler/single_ants \
        --out     Z:/ReiterU/Ants/basler/single_ants/_records/index.html

Inputs: the curated tables in ``<records>/catalog/`` (rounds, round_notes, blocks, groups,
lights, events, statuses, earlier, figures, rest_series, samples + sample_ants, clips), the round records they point to (layout
.xlsx, ant tables, moves tables, README.md, the figures, the hourly rest series), per block the camera sidecars (head only), the session log and the
file names in ``data/``, and for the earlier tests the video names and small tables. No video,
.h5 or .slp is opened. Every run logs to ``<catalog>/logs/``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from ants import at_a_time, occupants
from crosscheck import block_checks
from earlier import same_recordings, scan_earlier
from hourly import EMPTY, load_rest_series, rest_of
from page import write_page
from records import (EVENT_KINDS, N_CUPS, RecordError, block_key, check_groups, check_rounds, layout_path,
                     load_earlier, load_events, load_figures, load_groups, load_layout, load_lights,
                     load_statuses, read_tsv, spelled_path)
from clips import load_clips
from samples import load_samples
from scan import JST, scan_block

HERE = Path(__file__).resolve().parent
BUCKET_PREFIX = "/bucket/ReiterU/Ants/basler/single_ants"
WIN_PREFIX = "Z:\\ReiterU\\Ants\\basler\\single_ants"
AXIS_START = "2026-10-26 00:00:00"
# A cached scan is reused only if it was made by the same scan.py.
CACHE_VERSION = hashlib.sha256((HERE / "scan.py").read_bytes()).hexdigest()[:12]


class TeeLog:
    """Copy everything printed to a log file as well."""

    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("w", encoding="utf-8")
        self.stdout, sys.stdout = sys.stdout, self
        return self

    def write(self, text):
        self.stdout.write(text)
        self.fh.write(text)

    def flush(self):
        self.stdout.flush()
        self.fh.flush()

    def __exit__(self, *exc):
        sys.stdout = self.stdout
        self.fh.close()


def load_catalog(catalog_dir, only_rounds=None):
    """The curated tables, checked against each other over all rounds, then cut to ``only_rounds``."""
    d = Path(catalog_dir)
    all_rounds = {r["round"]: r for r in read_tsv(d / "rounds.tsv")}
    check_rounds(all_rounds)
    all_blocks = read_tsv(d / "blocks.tsv")
    for b in all_blocks:
        if b["round"] not in all_rounds:
            raise RecordError(f"blocks.tsv: {b['block']} names unknown round {b['round']}")
    events = load_events(d / "events.tsv", set(all_rounds), {b["block"] for b in all_blocks})
    groups = load_groups(d / "groups.tsv")
    check_groups(groups)
    notes = read_tsv(d / "round_notes.tsv")
    figures = []
    if (d / "figures.tsv").is_file():
        figures = load_figures(d / "figures.tsv", set(all_rounds), {b["block"]: b["round"] for b in all_blocks})
    keep = (lambda rid: rid in only_rounds) if only_rounds else (lambda rid: True)
    return {
        "rounds": {k: v for k, v in all_rounds.items() if keep(k)},
        "notes": [n for n in notes if keep(n["round"])],
        "blocks": [b for b in all_blocks if keep(b["round"])],
        "groups": [g for g in groups if keep(g["round"])],
        "lights": load_lights(d / "lights.tsv"),
        "events": [e for e in events if keep(e["round"])],
        "statuses": load_statuses(d / "statuses.tsv"),
        "earlier": load_earlier(d / "earlier.tsv") if (d / "earlier.tsv").is_file() else [],
        "figures": figures_of(figures, keep),
        "all_block_keys": {block_key(b["block"]) for b in all_blocks},
        "all_rounds": list(all_rounds),
        "block_rounds": {b["block"]: b["round"] for b in all_blocks},
    }


def figures_of(figures, keep):
    """The figures whose rounds are all kept (a figure of two rounds is not shown for one alone)."""
    return [f for f in figures if all(keep(rid) for rid in f["rounds"])]


def spelled_file(root, rel):
    """True when ``rel`` is a file below ``root`` under exactly this spelling (see spelled_path)."""
    return spelled_path(root, rel) and (Path(root) / rel).is_file()


def check_figures(figures, records):
    """Every figure of figures.tsv must be a file below ``records``: the page shows it as an image."""
    missing = [f"{f['id']}: {f['path']}" for f in figures if not spelled_file(records, f["path"])]
    if missing:
        raise RecordError(f"figures.tsv: file not found for {missing}")


def fingerprint(block_dir):
    """Changes when a sidecar, session log, REALIGN/FRAME_DROPS file or detection output changes."""
    items = []
    for p in sorted(block_dir.glob("*.json")) + sorted(block_dir.glob("sess_*.txt")):
        st = p.stat()
        items.append(f"{p.name}:{st.st_size}:{int(st.st_mtime)}")
    items += sorted(p.name for p in block_dir.glob("global_*.mkv"))
    data = block_dir / "data"
    n = sum(1 for _ in data.iterdir()) if data.is_dir() else 0
    state = data / "PIPELINE_STATE.json"
    mtime = int(state.stat().st_mtime) if state.is_file() else 0
    return f"v{CACHE_VERSION}|{'|'.join(items)}|data:{n}|state:{mtime}"


def scan_all(blocks, root, cache_path, force=False):
    cache = {}
    if cache_path.is_file() and not force:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    out = {}
    for b in blocks:
        block_dir = Path(root) / b["block"]
        if not block_dir.is_dir():
            print(f"  {b['block']}: folder not found")
            out[b["block"]] = None
            continue
        fp = fingerprint(block_dir)
        hit = cache.get(b["block"])
        if hit and hit["fingerprint"] == fp:
            out[b["block"]] = hit["facts"]
            print(f"  {b['block']}: cached")
            continue
        facts = scan_block(block_dir)
        cache[b["block"]] = {"fingerprint": fp, "facts": facts}
        out[b["block"]] = facts
        print(f"  {b['block']}: scanned ({facts['n_cameras']} cameras, frames {facts['frames']})")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return out


def git_version():
    try:
        sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", "."],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + (" + local changes" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def block_entry(b, facts, rel_readme, records_dir):
    rel = b["block"].replace("\\", "/")
    entry = {**b, "key": block_key(b["block"]), "shortcuts": [s for s in b["shortcuts"].split(";") if s],
             "bucket_path": f"{BUCKET_PREFIX}/{rel}", "win_path": WIN_PREFIX + "\\" + rel.replace("/", "\\"),
             "facts": facts, "checks": []}
    readme = Path(records_dir) / rel_readme
    if facts and readme.is_file():
        entry["checks"] = block_checks(readme.read_text(encoding="utf-8"), b["block"], facts)
    return entry


def round_entry(rid, r, notes, groups, layout, block_keys):
    groupings = {}
    for g in groups:
        if g["round"] == rid:
            groupings.setdefault(g["grouping"], {})[g["group"]] = {
                "cups": list(range(1, N_CUPS + 1)) if g["cups"] == "all" else g["cups"],
                "rule": g["rule"], "source": g["source"]}
    return {**r, "layout_path": layout_path(r), "notes": [n for n in notes if n["round"] == rid],
            "groupings": groupings, "cups": [layout[c] for c in sorted(layout)], "blocks": block_keys}


def block_span(facts):
    """Start and end of a block's recording (cam01 frames, else the session log), or Nones."""
    f = facts or {}
    s = f.get("session") or {}
    return f.get("frame0") or s.get("trigger"), f.get("last_frame") or s.get("stop")


# The page links a path with a folder to the record file (relative to _records); see srcHtml in page_core.js.
RECORD_LINK = re.compile(r"(_records/)?([\w.-]+/)+[\w.-]+\.(md|tsv|xlsx|png|npz|py)")


def record_links(data):
    """Paths the page will link to, relative to _records (block facts are not linked)."""
    texts = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k != "facts":
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            texts.append(x)

    for key in ("rounds", "blocks", "events", "lights", "figures"):
        walk(data.get(key, []))
    walk(data.get("rest", {}).get("views", []))      # not the entries: long arrays without paths
    walk(data.get("samples", {}).get("analyses", []))
    walk(data.get("clips", []))
    return sorted({re.sub(r"^_records/", "", m.group(0)) for t in texts for m in RECORD_LINK.finditer(t)})


def report_links(data, records):
    links = record_links(data)
    missing = [p for p in links if not (Path(records) / p).exists()]
    print(f"\nrecord links: {len(links)} checked, {len(missing)} missing" + (f": {missing}" if missing else ""))


def check_statuses(occ, statuses):
    unknown = sorted({o["status"] for o in occ} - set(statuses))
    if unknown:
        raise RecordError(f"statuses.tsv has no row for status {unknown} used in the ant tables")


def check_ant_counts(rounds, occ, statuses):
    """A cup's number of ants in the layout sheet (n_ants) against its ant table. The page shows the ants of a
    cup one by one only where n_ants says that there are several, so a wrong number would merge two ants. An ant
    of another cup (state "mixed") is not counted. One ant per cup is an upper limit: a cup may be empty.
    A round without any ant table yet is not checked."""
    stays = {}
    for o in occ:
        if statuses[o["status"]]["state"] != "mixed":
            stays.setdefault((o["round"], o["cup"]), {}).setdefault(o["block"], []).append(o)
    listed = {rid for rid, _ in stays}
    for r in rounds:
        for cup in r["cups"]:
            blocks, n = stays.get((r["round"], cup["cup"]), {}), cup["n_ants"]
            most = max((at_a_time(rows) for rows in blocks.values()), default=0)
            if most > n or (n > 1 and most < n and r["round"] in listed):
                raise RecordError(f"cup {cup['cup']} of round {r['round']} holds {n} ant{'s' * (n > 1)} in the layout sheet, "
                                  f"but the ant tables list {most} at a time")


def check_event_ants(events, occ):
    """An event of one ant (tag_id) must name an ant that the ant tables list in that cup, in the event's
    block if it names one: with a wrong ID the page would show the event for no ant at all."""
    for e in (e for e in events if e["tag_id"]):
        cup = e["cups"][0]
        if not any(o["round"] == e["round"] and o["cup"] == cup and o["tag_id"] == e["tag_id"]
                   and e["block"] in ("", o["block"]) for o in occ):
            raise RecordError(f"events.tsv: {e['id']} names ID {e['tag_id']}, which the ant tables do not list in cup {cup}")


def scan_earlier_all(rows, root):
    """Facts of each earlier-test folder in earlier.tsv (video names and small tables only)."""
    out = []
    for row in rows:
        folder = Path(root) / row["folder"]
        if not folder.is_dir():
            print(f"  {row['folder']}: folder not found")
            out.append({**row, "facts": None})
            continue
        facts = scan_earlier(folder, root)
        n = sum(len(r["videos"]) for r in facts["recordings"])
        print(f"  {row['folder']}: {len(facts['recordings'])} recordings, {n} videos")
        out.append({**row, "facts": facts})
    return out


def report_checks(blocks):
    print("\nREADME cross-check (page value vs the round README):")
    for b in blocks:
        for c in b["checks"]:
            mark = {True: "ok  ", False: "DIFF", None: "n/a "}[c["ok"]]
            print(f"  {mark} {b['block']:<18} {c['item']:<18} page: {c['page']}  |  README: {c['readme']}")


def order_key(block, facts):
    """Order of a block: its date folder and block number, then its frame 0 clock (or trigger)."""
    f = facts or {}
    t = f.get("frame0") or (f.get("session") or {}).get("trigger") or ""
    m = re.match(r"(\d{8})[^/]*/block(\d+)", block)
    return (m.group(1), int(m.group(2)), t, block) if m else ("99999999", 0, t, block)


def load_rest(catalog, records, all_keys, kept_keys):
    """The hourly rest series named in rest_series.tsv (optional), cut to the blocks on this page."""
    table = Path(catalog) / "rest_series.tsv"
    if not table.is_file():
        return EMPTY
    rest = rest_of(load_rest_series(table, records, all_keys), kept_keys)
    n_views, n_ants = len(rest["views"]), len(rest["entries"])
    print(f"rest series: {n_views} view{'s' * (n_views != 1)}, {n_ants} ant{'s' * (n_ants != 1)}, "
          f"{sum(e['flags'].count('u') for e in rest['entries'])} ant-hours")
    return rest


def round_groups(groups, rid):
    by_grouping = {}
    for g in groups:
        if g["round"] == rid:
            cups = range(1, N_CUPS + 1) if g["cups"] == "all" else g["cups"]
            by_grouping.setdefault(g["grouping"], {}).update({c: g["group"] for c in cups})
    return by_grouping


def round_parts(rid, r, cat, facts, records):
    """Block entries, occupant rows and the round entry of one round."""
    rb = sorted((b for b in cat["blocks"] if b["round"] == rid),
                key=lambda b: order_key(b["block"], facts.get(b["block"])))
    entries = [block_entry(b, facts.get(b["block"]), f"{r['records_dir']}/README.md", records) for b in rb]
    layout = load_layout(Path(records) / layout_path(r))
    year = re.match(r"\d{4}", rb[0]["block"]).group(0) if rb and re.match(r"\d{4}", rb[0]["block"]) else None
    spans = [block_span(e["facts"]) for e in entries]
    visitors = {s for s, v in cat["statuses"].items() if v["state"] == "mixed"}
    occ = occupants([{"key": e["key"], "cup_ids": e["cup_ids"], "moves": e["moves"], "t0": t0, "t1": t1}
                     for e, (t0, t1) in zip(entries, spans)],
                    layout, records, round_groups(cat["groups"], rid), r["census"], year, visitors)
    return entries, [{**o, "round": rid} for o in occ], round_entry(
        rid, r, cat["notes"], cat["groups"], layout, [e["key"] for e in entries])


def assemble(args):
    catalog = Path(args.catalog or Path(args.records) / "catalog")
    only = set(args.rounds.split(",")) if args.rounds else None
    cat = load_catalog(catalog, only)
    print(f"curated tables: {catalog}  ({len(cat['rounds'])} rounds, {len(cat['blocks'])} blocks, "
          f"{len(cat['events'])} events, {len(cat['earlier'])} earlier tests, {len(cat['figures'])} figures)")
    check_figures(cat["figures"], args.records)
    # before the slow block scan, so that a bad series or sample table stops the build at once
    rest = load_rest(catalog, args.records, cat["all_block_keys"], {block_key(b["block"]) for b in cat["blocks"]})
    samples = load_samples(catalog, args.records, cat["all_rounds"], set(cat["rounds"]))
    if samples["analyses"]:
        n = len(samples["analyses"])
        print(f"ants in the analyses: {n} analys{'is' if n == 1 else 'es'}, {samples['total']['ants']} different ants")
    clips = load_clips(catalog, args.records, cat["block_rounds"], set(cat["rounds"]))
    if clips:
        noted = sum(1 for c in clips if c["notes"])
        print(f"video clips: {len(clips)} ({noted} with a note)")
    facts = scan_all(cat["blocks"], args.root, Path(args.cache), args.force)
    out_blocks, out_rounds, out_occ = [], [], []
    for rid, r in cat["rounds"].items():
        entries, occ, rentry = round_parts(rid, r, cat, facts, args.records)
        out_blocks += entries
        out_occ += occ
        out_rounds.append(rentry)
    check_statuses(out_occ, cat["statuses"])
    check_ant_counts(out_rounds, out_occ, cat["statuses"])
    check_event_ants(cat["events"], out_occ)
    report_checks(out_blocks)
    earlier = []
    if cat["earlier"] and not only:
        print("\nearlier tests:")
        earlier = scan_earlier_all(cat["earlier"], args.root)
    now = datetime.now(JST)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return {
        "meta": {"generated": now.strftime("%Y-%m-%d %H:%M"),
                 "generator": f"makoto_play/single_ant_catalog @ {git_version()}",
                 "axis_start": AXIS_START, "axis_end": midnight.strftime("%Y-%m-%d %H:%M:%S"),
                 "mock": bool(args.mock), "records_bucket": f"{BUCKET_PREFIX}/_records",
                 "single_ants_bucket": BUCKET_PREFIX, "single_ants_win": WIN_PREFIX,
                 "link_base": args.link_base},
        "kinds": EVENT_KINDS, "statuses": cat["statuses"], "rounds": out_rounds, "blocks": out_blocks,
        "events": cat["events"], "lights": cat["lights"], "occupants": out_occ, "figures": cat["figures"],
        "rest": rest, "samples": samples, "clips": clips,
        "earlier": earlier, "same_recordings": same_recordings([e["facts"] for e in earlier if e["facts"]]),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--records", required=True, help="single_ants/_records folder")
    p.add_argument("--root", required=True, help="single_ants folder that holds the date folders")
    p.add_argument("--out", required=True, help="page to write (index.html)")
    p.add_argument("--catalog", help="curated tables (default: <records>/catalog)")
    p.add_argument("--cache", default=str(Path.home() / ".cache" / "single_ant_catalog" / "scan_cache.json"))
    p.add_argument("--force", action="store_true", help="rescan every block (ignore the cache)")
    p.add_argument("--rounds", help="only these rounds, comma-separated (for a mock)")
    p.add_argument("--mock", action="store_true", help="mark the page as a mock")
    p.add_argument("--link-base", default="", help="prefix for links to record files (default: relative to the page)")
    p.add_argument("--log-dir", help="log folder (default: <catalog>/logs)")
    args = p.parse_args(argv)
    log_dir = Path(args.log_dir or Path(args.catalog or Path(args.records) / "catalog") / "logs")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with TeeLog(log_dir / f"build_catalog_log_{stamp}.txt"):
        print(f"build_catalog {stamp}: records={args.records} root={args.root} out={args.out}")
        try:
            data = assemble(args)
        except RecordError as exc:
            print(f"\nERROR in the records, page not written: {exc}")
            raise SystemExit(1) from exc
        report_links(data, args.records)
        write_page(Path(args.out), data)
        print(f"\nwrote {args.out} ({Path(args.out).stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

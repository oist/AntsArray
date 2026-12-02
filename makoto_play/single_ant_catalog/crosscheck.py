"""Compare the block facts read from the sidecars and session log with a round's README.

A README describes a block in a row of its Recordings table
(``| `20261118/block01` | start | stop | frames | chunks |`` or
``| `20261112/block01` | `sess_...` | start -> stop | length | frames | notes |``) or in a line of
its schedule (``- Second block: `20261105/block02`, 2026-11-05 10:56:55 -> 2026-11-06 09:40 (...)``).
README times may leave out the year, the date or the seconds, and they are quoted from different
clocks (the session-log trigger, cam01's first frame, another PC's first or last frame; the PCs
differ by seconds). So a README time matches if one of those, cut or rounded to the README's
precision, reads the same. The text also gives the "Clock of frame 0" with the ms per frame. A
value the README does not give is reported as ``None`` (not in the README), never as a match.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

TIME = r"(?:\d{4}-\d{2}-\d{2} |\d{2}-\d{2} )?\d{2}:\d{2}(?::\d{2}(?:\.\d{1,3})?)?"
SPAN = re.compile(rf"({TIME})\s*->\s*({TIME})")
ONE_TIME = re.compile(TIME)
FRAME_COUNT = re.compile(r"\b\d{1,3}(?:,\d{3}){2,}\b")
CHUNK_RANGE = re.compile(r"\b(\d{3})-(\d{3})\b")
EPOCH = datetime(2000, 1, 1)


def block_text(readme, block):
    """('row', cells) for the block's Recordings-table row, ('line', text) for its schedule line
    (a line naming the block with 'start -> stop', plus its indented continuation), or None."""
    lines = readme.splitlines()
    for line in lines:
        if line.startswith(f"| `{block}`"):
            return "row", [c.strip() for c in line.strip().strip("|").split("|")]
    for i, line in enumerate(lines):
        if f"`{block}`" in line and SPAN.search(line):
            text = [line.strip()]
            for nxt in lines[i + 1:]:
                if not nxt.startswith("  ") or nxt.lstrip().startswith("- "):
                    break
                text.append(nxt.strip())
            return "line", " ".join(text)
    return None


def _parse_full(full):
    t = datetime.strptime(full[:19], "%Y-%m-%d %H:%M:%S")
    if len(full) > 20 and full[19] == ".":
        t += timedelta(milliseconds=int(full[20:23].ljust(3, "0")))
    return t


def time_matches(shown, full, modes=("cut", "rounded")):
    """True if ``full`` ('YYYY-MM-DD HH:MM:SS[.mmm]'), cut or rounded to the precision of
    ``shown`` ('2026-11-05 10:56:55', '11-12 00:05:12', '10:56', ...), reads as ``shown``.
    The date parts that ``shown`` leaves out are not compared. ``modes`` limits the ways tried."""
    if not shown or not full:
        return False
    t, clock = _parse_full(full), shown.split(" ")[-1]
    digits = len(clock.split(".")[1]) if "." in clock else 0
    if digits:
        unit, fmt = timedelta(milliseconds=10 ** (3 - digits)), "%H:%M:%S.%f"
    elif clock.count(":") == 2:
        unit, fmt = timedelta(seconds=1), "%H:%M:%S"
    else:
        unit, fmt = timedelta(minutes=1), "%H:%M"
    if re.match(r"\d{4}-", shown):
        fmt = "%Y-%m-%d " + fmt
    elif re.match(r"\d{2}-\d{2} ", shown):
        fmt = "%m-%d " + fmt
    for mode, cand in (("cut", t), ("rounded", t + unit / 2)):
        if mode not in modes:
            continue
        s = (EPOCH + ((cand - EPOCH) // unit) * unit).strftime(fmt)
        if (s[: len(s) - 6 + digits] if digits else s) == shown:
            return True
    return False


def _first_match(shown, candidates):
    """Label of the first candidate that reads as ``shown`` when cut; failing that, when rounded."""
    for mode in ("cut", "rounded"):
        for label, value in candidates:
            if value and time_matches(shown, value, (mode,)):
                return label if mode == "cut" else f"{label}, rounded"
    return None


def _check(item, page, readme_text, ok, matched=None):
    return {"item": item, "page": page, "readme": readme_text, "ok": ok, "matched": matched}


def frame0_check(readme, facts):
    frame0, ms = facts.get("frame0"), facts.get("ms_per_frame")
    if not frame0:
        return _check("frame 0 clock", None, None, None)
    page = f"{frame0}, {ms:.6f} ms/frame" if ms else frame0
    pos = readme.find(frame0)
    if pos < 0:
        clock = frame0[11:]
        if clock in readme:
            return _check("frame 0 clock", page, f"... {clock} ...", True, "clock only (no ms per frame given)")
        return _check("frame 0 clock", page, None, None)
    after = re.search(r"(\d+\.\d{6}) ms per frame", readme[pos:pos + 160])
    if not after or not ms:
        return _check("frame 0 clock", page, f"{frame0} (no ms per frame next to it)", True, "clock only")
    return _check("frame 0 clock", page, f"{frame0}, {after.group(1)} ms per frame",
                  abs(float(after.group(1)) - ms) < 5e-7, "clock and ms per frame")


def _span(kind, body):
    """README start and stop texts of the block."""
    m = SPAN.search(" | ".join(body) if kind == "row" else body)
    if m:
        return m.group(1), m.group(2)
    if kind == "row" and len(body) > 2:
        a, z = ONE_TIME.search(body[1]), ONE_TIME.search(body[2])
        return (a.group(0) if a else None), (z.group(0) if z else None)
    return None, None


def _written(value, text):
    """``value`` ('1,973,781', '000-045') written in ``text`` as a whole number, not inside a longer one."""
    return re.search(rf"(?<![\d,]){re.escape(value)}(?!\d|,\d)", text) is not None


def _count_ok(ours, text, pattern):
    """All of ``ours`` written in ``text`` -> True; other values of that kind written -> False."""
    if not ours:
        return None
    if all(_written(s, text) for s in ours):
        return True
    return False if pattern.search(text) else None


def _time_check(item, shown, page, cands):
    hit = _first_match(shown, cands)
    return _check(item, page, shown, hit is not None, hit)


def block_checks(readme, block, facts):
    """List of {item, page, readme, ok, matched} for one block (ok None = the README does not say)."""
    out = [frame0_check(readme, facts)]
    found = block_text(readme, block)
    if found is None:
        return out + [_check("README line", None, "no table row or schedule line for this block", None)]
    kind, body = found
    text = (" | ".join(body) if kind == "row" else body).replace("`", "")
    session = facts.get("session") or {}
    start, stop = _span(kind, body)
    if start:
        cands = [("the session-log trigger", session.get("trigger")), ("cam01's first frame (frame 0)", facts.get("frame0"))]
        cands += [("another camera's first frame (its PC's clock)", c) for c in facts.get("camera_first") or []]
        out.append(_time_check("start", start, f"trigger {session.get('trigger')}; frame 0 {facts.get('frame0')}", cands))
    if stop:
        cands = [("the session-log stop", session.get("stop")), ("cam01's last frame", facts.get("last_frame"))]
        cands += [(f"the first PC to stop ({p['pc']}, session log)", p["time"]) for p in (session.get("pc_stops") or [])[:1]]
        cands += [(f"{p['pc']} stopping (session log)", p["time"]) for p in (session.get("pc_stops") or [])[1:]]
        cands += [("another camera's last frame (its PC's clock)", c) for c in facts.get("camera_last") or []]
        out.append(_time_check("stop", stop, f"session {session.get('stop')}; last frame {facts.get('last_frame')}", cands))
    frames = [f"{n:,}" for n in facts.get("frames") or []]
    ok = _count_ok(frames, text, FRAME_COUNT)
    if ok is not None:
        out.append(_check("frames per camera", ", ".join(frames), text, ok))
    chunks = [f"000-{n - 1:03d}" for n in (facts.get("pipeline") or {}).get("n_chunks") or []]
    ok = _count_ok(chunks, text, CHUNK_RANGE)
    if ok is not None:
        out.append(_check("chunks", ", ".join(chunks), text, ok))
    return out

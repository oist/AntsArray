"""Block facts for the single-ant catalog, from small files only.

Reads, per block folder: the camera sidecars (``camNN_*.mkv.diag.json``, only the part before the
per-minute ``telemetry`` samples), the session log (``sess_*.txt``), ``data/PIPELINE_STATE.json``
and the file names in ``data/``. Never opens a video, an ``.h5`` or an ``.slp``.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

JST = timezone(timedelta(hours=9))
CAMERA_SIDECAR = re.compile(r"^(cam\d{2})_.*\.mkv\.diag\.json$")
TELEMETRY_KEY = re.compile(r',\s*"telemetry"\s*:')
HEAD_STEP = 256 * 1024
HEAD_LIMIT = 8 * 1024 * 1024
SESS_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})\t(\w[\w-]*)\t(.*)$")
OUTPUT_KINDS = {
    "aruco": re.compile(r"^(.+)_(\d{3})_aruco_tracks\.h5$"),
    "slp": re.compile(r"^(.+)_(\d{3})\.slp$"),
    "sleap_h5": re.compile(r"^(.+)_(\d{3})_sleap_data\.h5$"),
}


def jst(epoch_ms):
    """Epoch milliseconds -> 'YYYY-MM-DD HH:MM:SS.mmm' in JST (None stays None)."""
    if epoch_ms is None:
        return None
    t = datetime.fromtimestamp(epoch_ms / 1000, JST)
    return t.strftime("%Y-%m-%d %H:%M:%S.") + f"{t.microsecond // 1000:03d}"


def read_sidecar_head(path):
    """The sidecar without its ``telemetry`` samples (the bulk of the file).

    The recorder writes the keys in sorted order, so everything an index needs comes before
    ``telemetry``. Falls back to reading the whole file when the key is not found.
    """
    path = Path(path)
    with path.open("rb") as fh:
        text = ""
        while len(text) < HEAD_LIMIT:
            block = fh.read(HEAD_STEP)
            if not block:
                break
            text += block.decode("utf-8", errors="replace")
            match = TELEMETRY_KEY.search(text)
            if match:
                try:
                    return json.loads(text[:match.start()] + "\n}")
                except json.JSONDecodeError:
                    break
    return json.loads(path.read_text(encoding="utf-8"))


def camera_facts(path):
    """One camera's frame count, first/last frame clock and health from its sidecar."""
    d = read_sidecar_head(path)
    capture, context = d.get("capture", {}), d.get("context", {})
    prov = d.get("provenance") or {}
    first, last = prov.get("firstEncodedFrame") or {}, prov.get("lastEncodedFrame") or {}
    frames = capture.get("framesEmitted", (d.get("recorder") or {}).get("framesEncoded"))
    gaps = prov.get("gaps") or []
    return {
        "frames": frames,
        "ms_per_frame": capture.get("emitIntervalAvgMs"),
        "first_ms": first.get("hostEpochMs"),
        "last_ms": last.get("hostEpochMs"),
        "clean_close": context.get("cleanClose"),
        "status": context.get("status"),
        "missed": (d.get("sdk") or {}).get("Statistic_Missed_Frame_Count"),
        "lost_pulses": sum(int(g.get("blocksMissing", 0)) for g in gaps),
        "schema": d.get("schemaVersion"),
        "has_provenance": bool(prov),
    }


AGENT_STOP = re.compile(r'^(\S+?):\s*\{.*"stopped"')


def parse_session_log(path):
    """Trigger start, stop, the time each PC stopped (AGENT lines), mode and NOTE lines of a ``sess_*.txt``."""
    out = {"file": Path(path).name, "mode": None, "trigger": None, "stop": None, "pc_stops": [], "notes": []}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = SESS_LINE.match(line)
        if not m:
            continue
        stamp, tag, text = m.groups()
        if tag == "SESS" and "==== START" in text:
            mode = re.search(r"\(([^)]*)\)", text)
            out["mode"] = mode.group(1) if mode else None
        elif tag == "SESS" and "==== STOP" in text:
            out["stop"] = stamp
        elif tag == "RX" and text.startswith("Camera trigger started") and out["trigger"] is None:
            out["trigger"] = stamp
        elif tag == "AGENT" and AGENT_STOP.match(text):
            out["pc_stops"].append({"time": stamp, "pc": AGENT_STOP.match(text).group(1)})
        elif tag == "NOTE":
            out["notes"].append({"time": stamp, "text": text.strip()})
    return out


def output_chunks(data_dir):
    """{kind: {(video, chunk index)}} of the chunk outputs in ``data/`` (file names only)."""
    found = {kind: set() for kind in OUTPUT_KINDS}
    if not data_dir.is_dir():
        return found
    for p in data_dir.iterdir():
        for kind, pattern in OUTPUT_KINDS.items():
            m = pattern.match(p.name)
            if m:
                found[kind].add((m.group(1), int(m.group(2))))
    return found


def pipeline_state(data_dir):
    """Chunking and detection settings from ``data/PIPELINE_STATE.json`` (None if absent)."""
    path = data_dir / "PIPELINE_STATE.json"
    if not path.is_file():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    videos = (d.get("chunking") or {}).get("videos") or {}
    n_chunks = sorted({v.get("n_chunks") for v in videos.values()} - {None})
    return {
        "chunk_sec": (d.get("chunking") or {}).get("chunk_sec"),
        "expected_rows": (d.get("chunking") or {}).get("total_rows"),
        "n_videos": len(videos),
        "n_chunks": n_chunks,
        "detection": d.get("detection") or {},
        "expected": {(name, i) for name, v in videos.items() for i in range(int(v.get("n_chunks") or 0))},
    }


def stage_status(present, expected):
    """'complete' when every expected (video, chunk) has an output, else 'partial (done/expected)'."""
    if not present:
        return "not started"
    if not expected:
        return f"{len(present)} files"
    done = len(expected & present)
    return "complete" if done == len(expected) else f"partial ({done}/{len(expected)})"


def scan_block(block_dir):
    """Everything the catalog shows about one block, from small files."""
    block_dir = Path(block_dir)
    cams = {}
    for p in sorted(block_dir.glob("cam*.mkv.diag.json")):
        m = CAMERA_SIDECAR.match(p.name)
        if m:
            cams[m.group(1)] = camera_facts(p)
    sess_files = sorted(block_dir.glob("sess_*.txt"))
    data_dir = block_dir / "data"
    state = pipeline_state(data_dir)
    found = output_chunks(data_dir)
    expected = state.pop("expected") if state else set()
    sleap = found["slp"] & found["sleap_h5"]
    ref = cams.get("cam01") or (next(iter(cams.values())) if cams else {})
    frames = sorted({c["frames"] for c in cams.values()} - {None})
    closes = [c["clean_close"] for c in cams.values()]
    return {
        "path": str(block_dir),
        "n_cameras": len(cams),
        "frames": frames,
        "frame0": jst(ref.get("first_ms")),
        "last_frame": jst(ref.get("last_ms")),
        # Every camera's first and last frame, each on its own PC's clock (the PCs differ by
        # seconds): READMEs quote some of these as a block's start or stop.
        "camera_first": sorted({jst(c["first_ms"]) for c in cams.values()} - {None}),
        "camera_last": sorted({jst(c["last_ms"]) for c in cams.values()} - {None}),
        "ms_per_frame": ref.get("ms_per_frame"),
        "clean_close": None if not closes or None in closes else all(closes),
        "missed_frames": sum(c["missed"] or 0 for c in cams.values()),
        "lost_pulses": {k: c["lost_pulses"] for k, c in cams.items() if c["lost_pulses"]},
        "global_cam": any(block_dir.glob("global_*.mkv")),
        "session": parse_session_log(sess_files[0]) if sess_files else None,
        "n_session_logs": len(sess_files),
        "pipeline": state,
        "outputs": {"aruco": len(found["aruco"] & expected) if expected else len(found["aruco"]),
                    "sleap": len(sleap & expected) if expected else len(sleap), "expected": len(expected)},
        "aruco_status": stage_status(found["aruco"], expected),
        "sleap_status": stage_status(sleap, expected),
        "realign": (block_dir / "REALIGN.json").is_file(),
        "frame_drops": (block_dir / "FRAME_DROPS.json").is_file(),
    }

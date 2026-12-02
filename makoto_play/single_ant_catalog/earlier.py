"""Facts about the earlier single-ant tests (before the 41-cup rig), from file names and small files.

The earlier tests are folders of ``.avi`` recordings without sidecars or session logs. A
"recording" is a folder that holds videos directly. For each one this reads the video names
(camera, start time) and sizes, ``data/*_frame_counts.csv`` (frames per chunk), the names of the
detection outputs in ``data/`` and ``conditions.txt`` (one line per video: what was in that arena).
No video, ``.h5`` or ``.slp`` is opened.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

VIDEO = re.compile(r"\.(avi|mkv|mp4)$", re.I)
CHUNK_VIDEO = re.compile(r"_\d{3}\.(avi|mkv|mp4)$", re.I)
STAMP = re.compile(r"(\d{4})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})")
CAMERA = re.compile(r"^(?:cam(\d+)|(global))", re.I)
CONDITION_LINE = re.compile(r"^\S+\s+\w{3}\s+\d+\s+[\d:]+\s+(\S+?),\s*(.*)$")
TEXT_RECORDS = {".txt", ".md"}
OUTPUT_PATTERNS = {
    "slp": re.compile(r"_\d{3}\.slp$"),
    "sleap_h5": re.compile(r"_\d{3}_sleap_data\.h5$"),
    "aruco_h5": re.compile(r"_\d{3}_aruco_tracks_?\.h5$"),
}
# Analysis and pipeline folders: never recordings, and large; not walked.
SKIP_DIRS = {"data", "sentinels", "per_track", "tracks", "detections", "state", "qc", "coverage",
             "analysis", "analysis_outputs", "arena_seg", "event_triggered_tensors", "stitched",
             "onnx_smoke", "tuned_trt_smoke", "tuning_p001", "tuning_p005", "multi_cam_test",
             "single_ant_sleepwake_analysis_cam24_continuous", "single_ant_speed_analysis",
             "single_ant_260803_20260924"}


def camera_of(name):
    """'cam3_2025-...avi' and 'cam03_...' -> 'cam03'; 'global_cam8_...' -> 'global'; else ''."""
    m = CAMERA.match(name)
    if not m:
        return ""
    return "global" if m.group(2) else f"cam{int(m.group(1)):02d}"


def stamp_of(name):
    """The start time written in a video name, 'YYYY-MM-DD HH:MM:SS' (clock of the recording PC)."""
    m = STAMP.search(name)
    return f"{m[1]}-{m[2]}-{m[3]} {m[4]}:{m[5]}:{m[6]}" if m else None


def read_frame_counts(path):
    """(frames, chunks) from a ``*_frame_counts.csv`` (one 'chunk.avi,frames' line per chunk);
    (None, None) when it lists no chunk."""
    frames = chunks = 0
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        name, _, last = line.rpartition(",")
        if VIDEO.search(name.strip()) and last.strip().isdigit():
            frames += int(last)
            chunks += 1
    return (frames, chunks) if chunks else (None, None)


def read_conditions(path):
    """``conditions.txt``: the folder it names (first line) and {video name: what is in that arena}."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    by_video = {}
    for line in lines[1:]:
        m = CONDITION_LINE.match(line.strip())
        if m:
            by_video[m.group(1)] = m.group(2).strip()
    return {"names": lines[0].strip() if lines else "", "by_video": by_video}


def _data_facts(data_dir):
    counts, outputs = {}, {k: 0 for k in OUTPUT_PATTERNS}
    if not data_dir.is_dir():
        return counts, outputs
    for entry in os.scandir(data_dir):
        name = entry.name
        if name.endswith("_frame_counts.csv"):
            counts[name[: -len("_frame_counts.csv")]] = read_frame_counts(entry.path)
        for kind, pattern in OUTPUT_PATTERNS.items():
            if pattern.search(name):
                outputs[kind] += 1
    return counts, outputs


def scan_recording(rec_dir, root):
    """One folder that holds videos: cameras, start times, sizes, frames, outputs, conditions."""
    rec_dir = Path(rec_dir)
    counts, outputs = _data_facts(rec_dir / "data")
    cond_path = rec_dir / "conditions.txt"
    conditions = read_conditions(cond_path) if cond_path.is_file() else None
    videos = []
    for entry in sorted(os.scandir(rec_dir), key=lambda e: e.name):
        if not entry.is_file() or not VIDEO.search(entry.name) or CHUNK_VIDEO.search(entry.name):
            continue
        stem = VIDEO.sub("", entry.name)
        frames, chunks = counts.get(stem, (None, None))
        videos.append({"video": entry.name, "camera": camera_of(entry.name), "start": stamp_of(entry.name),
                       "gb": round(entry.stat().st_size / 1e9, 1), "frames": frames, "chunks": chunks,
                       "condition": (conditions or {}).get("by_video", {}).get(entry.name)})
    starts = sorted(v["start"] for v in videos if v["start"])
    return {
        "rel": rec_dir.relative_to(root).as_posix(), "videos": videos,
        "start": starts[0] if starts else None, "start_last": starts[-1] if starts else None,
        "outputs": outputs,
        "conditions": None if conditions is None else {
            "names": conditions["names"],
            "names_this_folder": conditions["names"].rstrip("/").endswith("/" + rec_dir.name),
            "n_lines": len(conditions["by_video"]),
            "matched": sum(1 for v in videos if v["condition"] is not None)},
    }


def scan_earlier(folder, root):
    """All recordings under one earlier-test folder, and its other top-level files and folders."""
    folder, root = Path(folder), Path(root)
    recordings = []
    for dirpath, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        if any(VIDEO.search(f) and not CHUNK_VIDEO.search(f) for f in files):
            recordings.append(scan_recording(dirpath, root))
    rec_dirs = {r["rel"] for r in recordings}
    other_dirs, other_files, texts = [], {}, []
    for e in sorted(os.scandir(folder), key=lambda e: e.name):
        rel = (folder / e.name).relative_to(root).as_posix()
        if e.name == "data" or rel in rec_dirs or (e.is_file() and VIDEO.search(e.name)):
            continue
        if e.is_dir():
            other_dirs.append(e.name + "/")
            continue
        ext = Path(e.name).suffix.lower() or "(none)"
        other_files[ext] = other_files.get(ext, 0) + 1
        if ext in TEXT_RECORDS:
            texts.append(e.name)
    return {"folder": folder.relative_to(root).as_posix(), "recordings": recordings,
            "other_dirs": other_dirs, "other_files": other_files, "text_files": texts}


def same_recordings(earlier):
    """Pairs of recordings with the same cameras and start times in their video names."""
    def key(rec):
        return frozenset((v["camera"], v["start"]) for v in rec["videos"] if v["camera"] and v["start"])

    recs = [r for e in earlier for r in e["recordings"]]
    out = []
    for i, a in enumerate(recs):
        for b in recs[i + 1:]:
            if key(a) and key(a) == key(b):
                sizes = sorted(v["gb"] for v in a["videos"]) == sorted(v["gb"] for v in b["videos"])
                out.append({"a": a["rel"], "b": b["rel"], "sizes_equal": sizes})
    return out

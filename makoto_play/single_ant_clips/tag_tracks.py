"""Where the ants of a cup are in each frame, from the tag reads.

The reads are those of the tracking pipeline: per camera and 30-min chunk a file
<video stem>_<chunk>_aruco_tracks.h5 with the table aruco_detections (Frame within the chunk,
Instance = tag ID, X, Y in camera px).
"""
import json
from collections import namedtuple
from pathlib import Path

import h5py
import numpy as np

STEP_MM = 0.5            # a move of the per-second position below this is tag jitter, not walking

# xy: board px per frame; seen: share of the frames with a read; read: per frame, whether the tag was read;
# gap: per frame, how many frames away the nearest read is (xy is only a guess where this is large)
Track = namedtuple("Track", "xy seen read gap")


def chunk_frames(data_dir):
    """Frames per chunk of the block's detection files."""
    chunking = json.loads((Path(data_dir) / "PIPELINE_STATE.json").read_text())["chunking"]
    fps = next(iter(chunking["videos"].values()))["fps"]
    return int(round(chunking["chunk_sec"] * fps))


def to_board(matrix, xy):
    points = np.c_[xy, np.ones(len(xy))] @ np.asarray(matrix, float).T
    return points[:, :2] / points[:, 2:3]


def tag_reads(data_dir, stem, matrix, first, count, per_chunk):
    """Reads of one camera in frames first .. first + count - 1: rows (frame - first, tag, board x, board y)."""
    rows = []
    for chunk in range(first // per_chunk, (first + count - 1) // per_chunk + 1):
        path = Path(data_dir) / f"{stem}_{chunk:03d}_aruco_tracks.h5"
        if not path.exists():
            raise FileNotFoundError(f"no tag reads: {path}")
        with h5py.File(path, "r") as file:
            reads = file["aruco_detections"][:]
        if len(reads) and int(reads["Frame"].max()) >= per_chunk:
            raise ValueError(f"{path.name} holds frame {int(reads['Frame'].max())}: its chunk is not {per_chunk} frames")
        frame = reads["Frame"].astype(np.int64) + chunk * per_chunk - first
        keep = (frame >= 0) & (frame < count)
        if keep.any():
            board = to_board(matrix, np.c_[reads["X"][keep], reads["Y"][keep]].astype(float))
            rows.append(np.c_[frame[keep], reads["Instance"][keep], board])
    return np.vstack(rows) if rows else np.empty((0, 4))


def tracks(reads, tags, centre, radius, count):
    """{tag: Track, or None if never read in the cup}: per frame the mean of the cameras, gaps bridged."""
    centre = np.asarray(centre, float)
    in_cup = np.hypot(reads[:, 2] - centre[0], reads[:, 3] - centre[1]) <= radius
    found = {}
    for tag in tags:
        own = reads[in_cup & (reads[:, 1] == tag)]
        if not len(own):
            found[tag] = None
            continue
        frames, place = np.unique(own[:, 0].astype(int), return_inverse=True)
        number = np.bincount(place)
        x = np.bincount(place, own[:, 2]) / number
        y = np.bincount(place, own[:, 3]) / number
        every = np.arange(count)
        read = np.zeros(count, bool)
        read[frames] = True
        place = np.searchsorted(frames, every)
        after = np.where(place < len(frames), frames[np.minimum(place, len(frames) - 1)] - every, count)
        before = np.where(place > 0, every - frames[np.maximum(place - 1, 0)], count)
        found[tag] = Track(np.c_[np.interp(every, frames, x), np.interp(every, frames, y)], len(frames) / count, read,
                           np.minimum(after, before))
    return found


def paths(xy_mm, fps, seconds):
    """Path walked (mm) in every stretch of `seconds` that starts on a whole second of the track."""
    whole = len(xy_mm) // fps
    half = max(1, fps // 8)
    at = np.array([xy_mm[max(0, s * fps - half):s * fps + half + 1].mean(axis=0) for s in range(whole + 1)])
    steps = np.hypot(*np.diff(at, axis=0).T)
    steps[steps < STEP_MM] = 0
    return np.convolve(steps, np.ones(seconds), mode="valid") if whole >= seconds else np.empty(0)

#!/usr/bin/env python3
"""Cut the clips of the clip list out of the grid-camera videos.

  python cut_clips.py --records Z:/.../single_ants/_records --root Z:/.../single_ants \
      --page Z:/.../_records/index.html --clips OUT/clips_round6.tsv --out OUT [--only ID ...] [--force] [--plain]

Per row of the list (see clip_table.py): the cup is cut from the one camera that sees it whole, or
stitched from the cameras around it (see stitch.py). The homographies are those the catalog page
names for the block, so a floor that is higher or lower in a round is taken up; stitched cups are
then aligned on their own floor, and each ant is drawn from one camera only.
Writes <id>.mp4 and <id>.json (what was done) per clip, manifest.tsv, and a log in logs/.
The fine alignment is fitted on the first frame; <id>.json also gives how far the cameras are
apart on the floor in the last frame, as a check that it holds through the clip.
Anything that could not be done as intended is in the "notes" of <id>.json and printed as NOTE.
The cup is drawn at --size px (default 2400: the cameras' own 37 px per mm, nothing is thrown away;
--size 800 gives small files at a third of that). A clip whose row, size, frames and homographies have
not changed is not cut again (--force cuts it anyway). --plain writes <id>_plain.mp4 without the fine alignment and with fixed seams, to compare.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

import clip_table
import stitch
import tag_tracks
import video

BAR = 28                 # px of the text bars above and below a picture of LABEL_SIZE px
LABEL_SIZE = 800         # the text, the bars and the scale bar grow with the picture from this size
DEFAULT_SIZE = 2400      # px of the cup picture: about the cameras' own resolution (37 px per mm)
SCALE_BAR_MM = 10
MAX_GAP = 2 * video.FPS  # frames: an ant gets its one-camera patch only this close to a read of its tag
LOW_READ = 0.5           # a tag read in less of the clip than this is pointed out
MANIFEST = ["id", "file", "round", "block", "cup", "tags", "group", "kind", "light", "start", "seconds", "cameras",
            "apart_before_mm", "apart_after_mm", "notes", "md5"]


def row_of(clip):
    """A clip as the text of its row."""
    row = clip._asdict()
    row.update(cup=str(clip.cup), tags=";".join(map(str, clip.tags)), start=f"{clip.start:{clip_table.TIME}}",
               seconds=f"{clip.seconds:g}")
    return row


def bar_of(size):
    """Height of a text bar for a picture of this size."""
    return max(2, int(round(BAR * size / LABEL_SIZE)))


def framed(image, clip, when, window):
    """The cup picture with a line of text above (what it is) and below (scale and clock).

    Text and lines are drawn in proportion to the picture, so that a clip looks the same at every size.
    """
    size = image.shape[1]
    grow, bar = size / LABEL_SIZE, bar_of(size)
    font, stroke = 0.5 * grow, max(1, int(round(grow)))
    out = np.zeros((size + 2 * bar, size), np.uint8)
    out[bar:bar + size] = image

    def px(value):
        return int(round(value * grow))

    def text(words, x, y):
        cv2.putText(out, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font, 255, stroke, cv2.LINE_AA)

    ids = "+".join(map(str, clip.tags))
    who = f"ID{'s' if len(clip.tags) > 1 else ''} {ids}  " if clip.tags else ""
    text(f"Round {clip.round}  cup {clip.cup}  {who}{clip.group}  {clip.kind}", px(8), px(19))
    length = int(round(window.mm(SCALE_BAR_MM)))
    below = size + bar
    cv2.line(out, (px(8), below + px(14)), (px(8) + length, below + px(14)), 255, max(1, px(3)))
    text(f"{SCALE_BAR_MM} mm", px(16) + length, below + px(19))
    clock = f"{when:{clip_table.TIME}} JST  {clip.light}"
    width = cv2.getTextSize(clock, cv2.FONT_HERSHEY_SIMPLEX, font, stroke)[0][0]
    text(clock, size - width - px(8), below + px(19))
    return out


def follow(clip, block, cameras, stems, matrices, centre, radius, first, count):
    """({tag: Track or None}, note): where the ants are in every frame of the clip, from the tag reads."""
    if not clip.tags:
        return {}, "no tag IDs in the list: the seams stay where they are, an ant can be cut by one"
    data = block.folder / "data"
    try:
        per_chunk = tag_tracks.chunk_frames(data)
        reads = [tag_tracks.tag_reads(data, stem, matrices[camera.number - 1], first, count, per_chunk)
                 for camera, stem in zip(cameras, stems)]
    except FileNotFoundError as error:
        return {}, f"{error}: the seams stay where they are, an ant can be cut by one"
    return tag_tracks.tracks(np.vstack(reads), clip.tags, centre, radius, count), ""


def md5_of(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as file:
        for piece in iter(lambda: file.read(1 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


def save_json(path, data):
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(part, path)


def film(clip, name, block, first, count, cameras, videos, window, tracks, out_dir, plain):
    """Write the mp4. Returns what happened: the fit, the checks, and how often an ant changed camera."""
    seen = {tag: track for tag, track in tracks.items() if track}
    readers, writer, changes, held = [], None, 0, None
    try:
        for camera, (path, n_frames, _) in zip(cameras, videos):
            readers.append(video.CameraFrames(path, n_frames, first, count, camera.box))
        writer = video.ClipWriter(out_dir / f"{name}.mp4", window.size, window.size + 2 * bar_of(window.size))
        crops = [reader.read() for reader in readers]
        fitted = None if plain else stitch.fit(crops, cameras, window, [track.xy[0] for track in seen.values()])
        composer = stitch.Composer(cameras, window, fitted)
        for index in range(count):
            if index:
                crops = [reader.read() for reader in readers]
            now = [(tag, tuple(window.to_canvas(track.xy[index]))) for tag, track in seen.items()
                   if track.gap[index] <= MAX_GAP]
            image = composer.frame(crops, now)
            if held is not None and dict(composer.held) != held:
                changes += 1
            held = dict(composer.held)
            writer.write(framed(image, clip, clip_table.time_of(block, first + index), window))
        last = stitch.apart(crops, cameras, window, fitted.shifts, [track.xy[-1] for track in seen.values()]) \
            if fitted else []
        checked = [reader.finish() for reader in readers]
        writer.close()
    except BaseException:
        if writer:
            writer.abort()
        for reader in readers:
            reader.close()
        raise
    unseen = 1 - float(composer.covered[window.distance() <= 1].mean())
    complaints = {f"cam{camera.number:02d}": reader.complaints
                  for camera, reader in zip(cameras, readers) if reader.complaints}
    return dict(fitted=fitted, last=last, checked=checked, changes=changes, unseen=unseen, complaints=complaints)


def cut(clip, blocks, records, out_dir, size, plain=False):
    """Cut one clip; returns its record. Raises if it cannot be cut."""
    block, first, count = clip_table.placed(clip, blocks)
    if not block.hmats:
        raise ValueError(f"clip {clip.id}: the catalog page names no homographies for {clip.block}")
    matrices = np.load(records / block.hmats)["H"]
    wells = json.loads((records / clip.wells).read_text())
    well = next((w for w in wells["wells"] if w["well"] == clip.cup), None)
    if well is None:
        raise ValueError(f"clip {clip.id}: cup {clip.cup} is not in {clip.wells}")
    centre, radius, per_mm = (well["x"], well["y"]), wells["cup_radius_px"], wells["board_px_per_mm"]
    window = stitch.Window(centre, radius, size, per_mm)
    cameras = [stitch.Camera(n, matrices[n - 1], window) for n, _ in stitch.needed_cameras(window, matrices)]
    videos = [video.find_video(block.folder, camera.number) for camera in cameras]
    tracks, note = ({}, "") if len(cameras) == 1 or plain else follow(
        clip, block, cameras, [v[2] for v in videos], matrices, centre, radius, first, count)

    name = clip.id + ("_plain" if plain else "")
    done = film(clip, name, block, first, count, cameras, videos, window, tracks, out_dir, plain)
    fitted = done["fitted"]
    notes = [note] if note else []
    if fitted and fitted.note:
        notes.append(fitted.note)
    if done["unseen"] > 1 - stitch.FULL:
        notes.append(f"{done['unseen']:.1%} of the cup is seen by no camera (drawn flat grey)")
    for tag, track in tracks.items():
        if track is None:
            notes.append(f"tag {tag} is not read in the clip: that ant can be cut by a seam")
        elif track.seen < LOW_READ:
            notes.append(f"tag {tag} is read in only {track.seen:.0%} of the frames: "
                         f"while it is unread for more than {MAX_GAP // video.FPS} s that ant can be cut by a seam")
    apart_last = max((pair["mm"] for pair in done["last"]), default=0.0)
    apart_first = max((pair["mm"] for pair in fitted.after), default=0.0) if fitted else 0.0
    if apart_last > stitch.ACCEPT_MM and apart_first <= stitch.ACCEPT_MM:       # else the note of the fit says it
        notes.append(f"in the last frame the cameras are {apart_last:.2f} mm apart on the floor: a seam can show")
    if done["complaints"]:
        notes.append(f"ffmpeg complained while decoding: {done['complaints']}")
    record = dict(
        id=clip.id, file=f"{name}.mp4", made=dt.datetime.now().strftime(clip_table.TIME), row=row_of(clip),
        size=size, plain=plain, frames=[first, first + count - 1],
        first_frame_time=f"{clip_table.time_of(block, first):%Y-%m-%d %H:%M:%S.%f}"[:-3],
        cameras=[camera.number for camera in cameras], time_stamps_checked=done["checked"],
        homographies=block.hmats, notes=notes, camera_changes=done["changes"],
        tags_read={str(tag): (round(track.seen, 3) if track else "not read") for tag, track in tracks.items()},
        md5=md5_of(out_dir / f"{name}.mp4"))
    if fitted and len(cameras) > 1:
        record.update(
            shift_mm={str(n): [round(v / per_mm, 3) for v in shift] for n, shift in fitted.shifts.items()},
            gain={str(n): round(g, 3) for n, g in fitted.gains.items()},
            apart_before=fitted.before, apart_after=fitted.after, apart_last_frame=done["last"])
    save_json(out_dir / f"{name}.json", record)
    return record


def already_cut(clip, out_dir, size, block, first):
    """Whether the clip is there, cut from the same row, frames and homographies at the same size."""
    record, clip_file = out_dir / f"{clip.id}.json", out_dir / f"{clip.id}.mp4"
    if not record.exists() or not clip_file.exists():
        return False
    try:
        known = json.loads(record.read_text(encoding="utf-8"))
    except ValueError:
        return False
    return (known.get("row") == row_of(clip) and known.get("size") == size
            and known.get("homographies") == block.hmats and (known.get("frames") or [None])[0] == first)


def worst(pairs):
    """The largest distance of a list of camera pairs, as text."""
    return f"{max(pair['mm'] for pair in pairs):.2f}" if pairs else ""


def write_manifest(out_dir):
    """One row per cut clip (not the --plain ones), from the records in the folder."""
    rows = []
    for path in sorted(out_dir.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("plain"):
                continue
            rows.append({**record["row"], "file": record["file"], "md5": record["md5"],
                         "cameras": ";".join(map(str, record["cameras"])), "notes": " | ".join(record["notes"]),
                         "apart_before_mm": worst(record.get("apart_before")),
                         "apart_after_mm": worst(record.get("apart_after"))})
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            print(f"manifest: {path.name} is not the record of a clip, left out ({type(error).__name__}: {error})")
    with (out_dir / "manifest.tsv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, MANIFEST, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def describe(record):
    words = f"cameras {record['cameras']}, frames {record['frames'][0]}..{record['frames'][1]}"
    if "apart_before" in record:
        words += (f"; cameras apart on the floor: {worst(record['apart_before']) or '?'} mm before "
                  f"({len(record['apart_before'])} pairs), {worst(record['apart_after']) or '?'} mm after the fine "
                  f"alignment ({len(record['apart_after'])} pairs), {worst(record['apart_last_frame']) or '?'} mm in "
                  f"the last frame; {record['camera_changes']} camera changes; tags read {record['tags_read']}")
    return words + "".join(f"\n    NOTE: {note}" for note in record["notes"])


def stop(message):
    """End the run with a message that is in the log too."""
    print(message)
    raise SystemExit(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("records", "root", "page", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--clips", required=True, type=Path, nargs="+")
    parser.add_argument("--only", nargs="*", default=[], help="ids of the clips to cut (default: all)")
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE,
                        help=f"px of the cup picture (default {DEFAULT_SIZE}, about the cameras' resolution; "
                             "800 gives files a sixth of the size)")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plain", action="store_true")
    args = parser.parse_args(argv)
    if args.size % 2:
        parser.error("--size must be even")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    failed = 0
    with clip_table.Tee(args.out / "logs" / f"cut_clips_log_{stamp}.txt"):
        print(f"cut_clips.py {stamp}: {', '.join(map(str, args.clips))} -> {args.out}")
        if not shutil.which("ffmpeg"):
            stop("ffmpeg is not on the path: nothing can be cut")
        try:
            clips = [clip for path in args.clips for clip in clip_table.read_clips(path)]
            blocks = clip_table.blocks_of(clip_table.load_page(args.page), args.root)
        except (ValueError, OSError) as error:
            stop(f"the clip list or the catalog page cannot be used: {error}")
        unknown = set(args.only) - {clip.id for clip in clips}
        if unknown:
            stop(f"not in the clip list: {', '.join(sorted(unknown))}")
        for clip in clips:
            if args.only and clip.id not in args.only:
                continue
            began = dt.datetime.now()
            try:
                block, first, _ = clip_table.placed(clip, blocks)
                if not args.force and not args.plain and already_cut(clip, args.out, args.size, block, first):
                    print(f"{clip.id}: already cut, unchanged")
                    continue
                record = cut(clip, blocks, args.records, args.out, args.size, args.plain)
            except Exception as error:      # one clip that cannot be cut must not stop the others
                failed += 1
                print(f"{clip.id}: FAILED: {type(error).__name__}: {error}")
                continue
            print(f"{record['file']}: {describe(record)} ({(dt.datetime.now() - began).total_seconds():.0f} s)")
        print(f"manifest.tsv: {write_manifest(args.out)} clips; {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

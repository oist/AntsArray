"""Tests of cut_clips.py: one clip cut from a made-up block, start to end."""
import json
import shutil
import subprocess

import cv2
import h5py
import numpy as np
import pytest

import clip_table
import cut_clips
from test_stitch import CORNER, RADIUS, make_texture, rig, true_pictures

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
MS = 1000 / 24


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A block of one camera (36 frames, a keyframe every half second) with one cup wholly in its picture."""
    top = tmp_path_factory.mktemp("world")
    root, records = top / "single_ants", top / "single_ants" / "_records"
    block = root / "20260101" / "block01"
    block.mkdir(parents=True)
    (records / "r").mkdir(parents=True)
    film = block / "cam01_cam0_2026-01-01-10-00-00.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=4024x3036:rate=24", "-frames:v", "36",
                    "-c:v", "libx264", "-preset", "ultrafast", "-g", "12", "-bf", "0", "-pix_fmt", "yuv420p",
                    "-cluster_time_limit", "499", str(film)], check=True)
    (block / (film.name + ".diag.json")).write_text(json.dumps({"capture": {"framesEmitted": 36}}))
    matrices = np.stack([np.array([[0.3, 0, 1e5 * k], [0, 0.3, 0], [0, 0, 1.0]]) for k in range(25)])
    np.savez(records / "r" / "H.npz", H=matrices)
    (records / "r" / "wells.json").write_text(json.dumps(
        {"board_px_per_mm": 11.0, "cup_radius_px": 330, "wells": [{"well": 7, "x": 600.0, "y": 450.0}]}))
    data = {"blocks": [{"block": "20260101/block01", "hmats": "r/H.npz", "facts": {
        "frame0": "2026-01-01 10:00:00.000", "ms_per_frame": MS, "frames": [36], "missed_frames": 0,
        "lost_pulses": {}}}]}
    page = records / "index.html"
    page.write_text(f'<script type="application/json" id="data">{json.dumps(data)}</script>', encoding="utf-8")
    return dict(root=root, records=records, page=page, out=top / "out")


def run(world, rows, *more):
    clips = world["out"].parent / "clips.tsv"
    clip_table.write_clips(clips, rows)
    return cut_clips.main(["--records", str(world["records"]), "--root", str(world["root"]), "--page",
                           str(world["page"]), "--clips", str(clips), "--out", str(world["out"]), "--size", "200",
                           *more])


def row(**values):
    base = dict(id="r0_test_cup07", round="0", block="20260101/block01", cup="7", tags="5", group="one ant",
                kind="day, active", light="light", start="2026-01-01 10:00:00", seconds="1", wells="r/wells.json",
                why="made up", source="test")
    return {**base, **values}


def test_a_clip_is_cut_recorded_and_not_cut_again(world, capsys):
    code = run(world, [row(seconds="1")])

    out = world["out"]
    record = json.loads((out / "r0_test_cup07.json").read_text(encoding="utf-8"))
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_read_frames,width,height", "-of", "json", str(out / "r0_test_cup07.mp4")],
                           check=True, capture_output=True, text=True)
    stream = json.loads(probe.stdout)["streams"][0]
    assert code == 0
    assert (stream["nb_read_frames"], stream["width"], stream["height"]) == ("24", 200, 200 + 2 * cut_clips.bar_of(200))
    assert (record["cameras"], record["frames"], record["time_stamps_checked"]) == ([1], [0, 23], [24])
    assert record["row"]["start"] == "2026-01-01 10:00:00" and len(record["md5"]) == 32
    assert "apart_before" not in record
    manifest = (out / "manifest.tsv").read_text(encoding="utf-8").splitlines()
    assert len(manifest) == 2 and manifest[1].startswith("r0_test_cup07\tr0_test_cup07.mp4\t0\t")
    assert list((out / "logs").glob("cut_clips_log_*.txt"))

    capsys.readouterr()
    assert run(world, [row(seconds="1")]) == 0
    assert "already cut, unchanged" in capsys.readouterr().out

    assert run(world, [row(seconds="1", kind="day")]) == 0
    assert "already cut" not in capsys.readouterr().out


def test_text_and_bars_grow_with_the_picture():
    clip = clip_table.Clip(**{**row(), "cup": 7, "tags": (5,), "start": None, "seconds": 1.0})
    when = cut_clips.dt.datetime(2026, 1, 1, 10, 0, 0)
    small = cut_clips.framed(np.zeros((800, 800), np.uint8), clip, when, cut_clips.stitch.Window((0, 0), 330, 800))
    large = cut_clips.framed(np.zeros((2400, 2400), np.uint8), clip, when, cut_clips.stitch.Window((0, 0), 330, 2400))

    assert small.shape == (856, 800) and large.shape == (2568, 2400)
    for bars in (slice(0, 28), slice(828, 856)):         # the same share of each bar is written on
        tall = slice(bars.start * 3, bars.stop * 3)
        assert (large[tall] > 0).mean() == pytest.approx((small[bars] > 0).mean(), rel=0.25)
    wide = lambda picture, rows: np.flatnonzero((picture[rows] > 0).any(axis=0))        # noqa: E731
    assert wide(large, slice(0, 84)).max() == pytest.approx(3 * wide(small, slice(0, 28)).max(), rel=0.05)


def test_a_clip_that_cannot_be_cut_is_reported_and_the_others_are_still_cut(world, capsys):
    code = run(world, [row(id="r0_gone", cup="9"), row(id="r0_late", start="2026-01-01 10:00:01", seconds="1"),
                       row(id="r0_fine", seconds="1")])

    said = capsys.readouterr().out
    assert code == 1
    assert "r0_gone: FAILED" in said and "cup 9 is not in" in said
    assert "r0_late: FAILED" in said and "outside" in said
    assert (world["out"] / "r0_fine.mp4").exists()
    assert not list(world["out"].glob("*.part*"))


def test_a_broken_record_is_cut_again_and_a_stray_file_does_not_stop_the_manifest(world, capsys):
    run(world, [row(id="r0_again")])
    (world["out"] / "r0_again.json").write_text("{ broken", encoding="utf-8")
    (world["out"] / "notes.json").write_text('{"a": 1}', encoding="utf-8")
    capsys.readouterr()

    code = run(world, [row(id="r0_again")])

    said = capsys.readouterr().out
    assert code == 0 and "already cut" not in said
    assert "notes.json is not the record of a clip" in said
    assert json.loads((world["out"] / "r0_again.json").read_text(encoding="utf-8"))["id"] == "r0_again"


def test_a_clip_list_that_cannot_be_read_ends_the_run_with_a_message_in_the_log(world, capsys):
    clips = world["out"].parent / "bad.tsv"
    clips.write_text("id\tround\n", encoding="utf-8")

    with pytest.raises(SystemExit) as stopped:
        cut_clips.main(["--records", str(world["records"]), "--root", str(world["root"]), "--page",
                        str(world["page"]), "--clips", str(clips), "--out", str(world["out"])])

    assert stopped.value.code == 1
    assert "cannot be used" in capsys.readouterr().out
    newest = max((world["out"] / "logs").glob("cut_clips_log_*.txt"), key=lambda path: path.stat().st_mtime)
    assert "cannot be used" in newest.read_text(encoding="utf-8")


WRONG = {1: (3.0, -2.0), 2: (-2.0, 1.0), 3: (0.0, 4.0), 4: (1.0, -3.0)}     # board px each camera is believed off
READ = np.dtype([("Frame", "<i4"), ("Instance", "<i4"), ("X", "<f4"), ("Y", "<f4"), ("Confidence", "<f4")])


@pytest.fixture(scope="module")
def corner(tmp_path_factory):
    """A block of four cameras whose pictures meet over cup 5; tag 5 walks across the seam below its middle."""
    top = tmp_path_factory.mktemp("corner")
    root, records = top / "single_ants", top / "single_ants" / "_records"
    block = root / "20260102" / "block01"
    (block / "data").mkdir(parents=True)
    (records / "r").mkdir(parents=True)
    believed = rig(WRONG)
    walk = np.c_[np.linspace(CORNER[0] - 120, CORNER[0] + 120, 24), np.full(24, CORNER[1] + 130)]
    stems = {}
    for number, picture in enumerate(true_pictures(make_texture()), 1):
        still = top / f"cam{number}.png"
        cv2.imwrite(str(still), picture)
        stems[number] = f"cam{number:02d}_cam{number - 1}_2026-01-02-10-00-00"
        subprocess.run(["ffmpeg", "-v", "error", "-loop", "1", "-framerate", "24", "-i", str(still), "-frames:v", "24",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-g", "12", "-bf", "0", "-pix_fmt",
                        "yuv420p", "-cluster_time_limit", "499", str(block / f"{stems[number]}.mkv")], check=True)
        (block / f"{stems[number]}.mkv.diag.json").write_text(json.dumps({"capture": {"framesEmitted": 24}}))
        reads = []
        if number in (3, 4):        # the two cameras below the middle read the tag where they see it
            there = walk[:, 0] < 1150 if number == 3 else walk[:, 0] >= 1050
            pixels = (walk - believed[number - 1][:2, 2]) / 0.3
            reads = [(frame, 5, x, y, 1.0) for frame, (x, y) in enumerate(pixels) if there[frame]]
        with h5py.File(block / "data" / f"{stems[number]}_000_aruco_tracks.h5", "w") as file:
            file.create_dataset("aruco_detections", data=np.array(reads, READ))
    (block / "data" / "PIPELINE_STATE.json").write_text(json.dumps(
        {"chunking": {"chunk_sec": 1800, "videos": {stems[1]: {"fps": 24.0}}}}))
    far = [np.array([[0.3, 0, 1e5 * k], [0, 0.3, 0], [0, 0, 1.0]]) for k in range(1, 22)]
    np.savez(records / "r" / "H.npz", H=np.stack(list(believed) + far))
    (records / "r" / "wells.json").write_text(json.dumps(
        {"board_px_per_mm": 11.0, "cup_radius_px": RADIUS, "wells": [{"well": 5, "x": CORNER[0], "y": CORNER[1]}]}))
    data = {"blocks": [{"block": "20260102/block01", "hmats": "r/H.npz", "facts": {
        "frame0": "2026-01-02 10:00:00.000", "ms_per_frame": MS, "frames": [24], "missed_frames": 0,
        "lost_pulses": {}}}]}
    page = records / "index.html"
    page.write_text(f'<script type="application/json" id="data">{json.dumps(data)}</script>', encoding="utf-8")
    return dict(root=root, records=records, page=page, out=top / "out")


def test_a_cup_where_four_pictures_meet_is_aligned_and_its_ant_is_followed(corner):
    rows = [row(id="r0_corner", block="20260102/block01", cup="5", start="2026-01-02 10:00:00")]

    code = run(corner, rows)

    out = corner["out"]
    record = json.loads((out / "r0_corner.json").read_text(encoding="utf-8"))
    assert code == 0
    assert sorted(record["cameras"]) == [1, 2, 3, 4] and record["time_stamps_checked"] == [24] * 4
    assert len(record["apart_before"]) == 4 and max(pair["mm"] for pair in record["apart_before"]) > 0.3
    assert len(record["apart_after"]) == 4 and max(pair["mm"] for pair in record["apart_after"]) < 0.05
    assert max(pair["mm"] for pair in record["apart_last_frame"]) < 0.05
    assert record["tags_read"] == {"5": 1.0} and record["camera_changes"] >= 1 and record["notes"] == []
    mean = np.mean(list(WRONG.values()), axis=0)
    for number, wrong in WRONG.items():
        assert np.array(record["shift_mm"][str(number)]) * 11 == pytest.approx(mean - np.array(wrong), abs=0.3)

    assert run(corner, rows, "--plain") == 0
    plain = json.loads((out / "r0_corner_plain.json").read_text(encoding="utf-8"))
    assert (out / "r0_corner_plain.mp4").exists() and "apart_before" not in plain
    manifest = (out / "manifest.tsv").read_text(encoding="utf-8").splitlines()
    assert len(manifest) == 2 and manifest[1].startswith("r0_corner\tr0_corner.mp4\t")

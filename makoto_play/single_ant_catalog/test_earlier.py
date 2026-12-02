"""Tests for earlier.py: the earlier test folders, from file names and small files (synthetic tree)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import earlier as E  # noqa: E402


def test_camera_and_start_from_the_video_name():
    assert E.camera_of("cam3_2025-12-10-10-35-51_cam13.avi") == "cam03"
    assert E.camera_of("cam22_cam4_2025-12-10-16-03-29.avi") == "cam22"
    assert E.camera_of("global_cam8_2025-12-23-11-26-07.avi") == "global"
    assert E.camera_of("notes.avi") == ""
    assert E.stamp_of("cam22_cam4_2025-12-10-16-03-29.avi") == "2025-12-10 16:03:29"
    assert E.stamp_of("plain.avi") is None


def test_frame_counts_only_from_chunk_lines(tmp_path):
    p = tmp_path / "x_frame_counts.csv"
    p.write_text("chunk,frames\nx_000.avi,86500\nx_001.avi,20835\ntotal,107335\n", encoding="utf-8")
    assert E.read_frame_counts(p) == (107335, 2)
    p.write_text("", encoding="utf-8")
    assert E.read_frame_counts(p) == (None, None)


def make_recording(folder, cams, stamp, frames, conditions_for=None):
    (folder / "data").mkdir(parents=True)
    for cam in cams:
        name = f"{cam}_cam0_{stamp}"
        (folder / f"{name}.avi").write_bytes(b"x" * 1000)
        (folder / "data" / f"{name}_000.avi").write_bytes(b"")          # a chunk: not a recording video
        (folder / "data" / f"{name}_000.slp").write_bytes(b"")
        (folder / "data" / f"{name}_000_sleap_data.h5").write_bytes(b"")
        (folder / "data" / f"{name}_000_aruco_tracks_.h5").write_bytes(b"")
        (folder / "data" / f"{name}_frame_counts.csv").write_text(
            f"{name}_000.avi,{frames - 10}\n{name}_001.avi,10\n", encoding="utf-8")
    if conditions_for:
        cond_folder, cond_stamp = conditions_for       # the folder and video stamp the file was written for
        lines = [f"/bucket/x/{cond_folder}/"] + [f"17G Dec 20 07:30 {cam}_cam0_{cond_stamp}.avi, larvae" for cam in cams]
        (folder / "conditions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_scan_earlier_finds_recordings_and_small_facts(tmp_path):
    root = tmp_path / "single_ants"
    first_day = ("20251218-163512", "2025-12-18-16-35-11")
    make_recording(root / "test_9" / "20251218-163512", ["cam01", "cam02"], "2025-12-18-16-35-11", 1000, first_day)
    make_recording(root / "test_9" / "20251220-170107", ["cam01"], "2025-12-20-17-01-05", 500, first_day)  # a copy
    (root / "test_9" / "per_track").mkdir()
    (root / "test_9" / "per_track" / "cam01_2025-12-18-16-35-11.avi").write_bytes(b"")   # skipped folder
    (root / "test_9" / "RUN_NOTES.txt").write_text("notes", encoding="utf-8")
    facts = E.scan_earlier(root / "test_9", root)
    assert [r["rel"] for r in facts["recordings"]] == ["test_9/20251218-163512", "test_9/20251220-170107"]
    first, second = facts["recordings"]
    assert first["start"] == "2025-12-18 16:35:11" and [v["frames"] for v in first["videos"]] == [1000, 1000]
    assert first["outputs"] == {"slp": 2, "sleap_h5": 2, "aruco_h5": 2}
    assert first["conditions"]["names_this_folder"] and first["videos"][0]["condition"] == "larvae"
    assert not second["conditions"]["names_this_folder"] and second["conditions"]["matched"] == 0
    assert facts["other_dirs"] == ["per_track/"] and facts["text_files"] == ["RUN_NOTES.txt"]


def test_same_recordings_are_found_by_cameras_and_start_times(tmp_path):
    root = tmp_path / "single_ants"
    make_recording(root / "a", ["cam03"], "2025-12-10-17-18-26", 100)
    make_recording(root / "b" / "20251210-171826", ["cam03"], "2025-12-10-17-18-26", 100)
    make_recording(root / "c", ["cam03"], "2025-12-11-10-45-17", 100)
    facts = [E.scan_earlier(root / n, root) for n in ("a", "b", "c")]
    assert E.same_recordings(facts) == [{"a": "a", "b": "b/20251210-171826", "sizes_equal": True}]

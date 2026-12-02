"""Tests for scan.py: sidecar heads, session logs and output counts (synthetic files only)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan  # noqa: E402


def sidecar(frames=1000, first_ms=1794963286311, last_ms=1794963327997, gaps=(), samples=3):
    return {
        "capture": {"emitIntervalAvgMs": 41.686854, "framesEmitted": frames},
        "context": {"cleanClose": True, "status": "closed", "fps": 24},
        "provenance": {"firstEncodedFrame": {"blockId": 0, "hostEpochMs": first_ms},
                       "lastEncodedFrame": {"blockId": frames - 1, "hostEpochMs": last_ms},
                       "gaps": list(gaps)},
        "recorder": {"framesEncoded": frames},
        "schemaVersion": 2,
        "sdk": {"Statistic_Missed_Frame_Count": 0},
        "telemetry": {"samples": [{"epochMs": i, "framesEmitted": i} for i in range(samples)]},
    }


def test_jst_formats_epoch_ms_in_jst():
    assert scan.jst(1794963286311) == "2026-11-18 09:54:46.311"
    assert scan.jst(None) is None


def test_sidecar_head_stops_before_telemetry(tmp_path, monkeypatch):
    p = tmp_path / "cam01_x.mkv.diag.json"
    p.write_text(json.dumps(sidecar(samples=20000), indent=4, sort_keys=True), encoding="utf-8")
    monkeypatch.setattr(scan, "HEAD_STEP", 1024)
    d = scan.read_sidecar_head(p)
    assert "telemetry" not in d
    assert d["capture"]["framesEmitted"] == 1000


def test_sidecar_without_telemetry_is_read_whole(tmp_path):
    data = sidecar()
    del data["telemetry"]
    p = tmp_path / "cam01_x.mkv.diag.json"
    p.write_text(json.dumps(data, indent=4, sort_keys=True), encoding="utf-8")
    assert scan.read_sidecar_head(p)["provenance"]["firstEncodedFrame"]["hostEpochMs"] == 1794963286311


def test_camera_facts_counts_lost_pulses(tmp_path):
    p = tmp_path / "cam09_x.mkv.diag.json"
    p.write_text(json.dumps(sidecar(gaps=[{"blocksMissing": 19}, {"blocksMissing": 7}]), sort_keys=True), encoding="utf-8")
    f = scan.camera_facts(p)
    assert f["frames"] == 1000 and f["lost_pulses"] == 26 and f["ms_per_frame"] == 41.686854


def test_session_log_trigger_stop_and_notes(tmp_path):
    p = tmp_path / "sess_20261118_095421.txt"
    p.write_text("\n".join([
        "# session sess_20261118_095421 opened 2026-11-18 09:54:21.242",
        "2026-11-18 09:54:21.242\tSESS\t==== START sess_20261118_095421 (record-only) ====",
        "2026-11-18 09:54:44.754\tRX\tCamera trigger started: 24.00 fps, duration (infinite)",
        "2026-11-18 20:41:06.198\tNOTE\t1 hr perturbation done ",
        '2026-11-19 08:46:29.394\tAGENT\tPC1: {"ok": true, "stopped": ["cam01", "cam02"]}',
        '2026-11-19 08:46:30.100\tAGENT\tPC2-arduino: {"ok": true, "status": "idle"}',
        '2026-11-19 08:46:31.716\tAGENT\tPC3: {"ok": true, "stopped": ["cam18"]}',
        "2026-11-19 08:46:31.716\tSESS\t==== STOP sess_20261118_095421 ====",
    ]), encoding="utf-8")
    s = scan.parse_session_log(p)
    assert s["mode"] == "record-only"
    assert s["trigger"] == "2026-11-18 09:54:44.754"
    assert s["stop"] == "2026-11-19 08:46:31.716"
    assert s["notes"] == [{"time": "2026-11-18 20:41:06.198", "text": "1 hr perturbation done"}]
    assert s["pc_stops"] == [{"time": "2026-11-19 08:46:29.394", "pc": "PC1"},
                             {"time": "2026-11-19 08:46:31.716", "pc": "PC3"}]


def test_scan_block_counts_outputs_and_status(tmp_path):
    block = tmp_path / "20261118" / "block01"
    (block / "data").mkdir(parents=True)
    for cam in ("cam01", "cam02"):
        (block / f"{cam}_cam0_2026-11-18-09-54-29.mkv.diag.json").write_text(json.dumps(sidecar(), sort_keys=True))
    (block / "data" / "PIPELINE_STATE.json").write_text(json.dumps({"chunking": {
        "chunk_sec": 1800, "total_rows": 4, "videos": {"cam0_x": {"n_chunks": 2}, "cam1_x": {"n_chunks": 2}}}}))
    for cam in ("cam0_x", "cam1_x"):
        for i in range(2):
            (block / "data" / f"{cam}_{i:03d}_aruco_tracks.h5").touch()
        (block / "data" / f"{cam}_000.slp").touch()
        (block / "data" / f"{cam}_000_sleap_data.h5").touch()
    (block / "data" / "cam1_x_001.slp").touch()          # .slp without its h5: not done
    (block / "data" / "old_video_007_aruco_tracks.h5").touch()   # stray file: does not count
    facts = scan.scan_block(block)
    assert facts["n_cameras"] == 2 and facts["frames"] == [1000]
    assert facts["frame0"] == "2026-11-18 09:54:46.311"
    assert facts["aruco_status"] == "complete"
    assert facts["sleap_status"] == "partial (2/4)"
    assert facts["outputs"] == {"aruco": 4, "sleap": 2, "expected": 4}
    assert facts["pipeline"]["n_chunks"] == [2] and "expected" not in facts["pipeline"]
    assert facts["clean_close"] is True


def test_stage_status_compares_chunk_sets():
    expected = {("v", 0), ("v", 1)}
    assert scan.stage_status(set(), expected) == "not started"
    assert scan.stage_status({("v", 0), ("v", 1)}, expected) == "complete"
    assert scan.stage_status({("v", 0), ("w", 5), ("w", 6)}, expected) == "partial (1/2)"
    assert scan.stage_status({("v", 0)}, set()) == "1 files"


def test_every_cameras_first_and_last_frame_is_kept(tmp_path):
    block = tmp_path / "b"
    block.mkdir()
    (block / "cam01_x.mkv.diag.json").write_text(json.dumps(sidecar(), sort_keys=True))
    (block / "cam09_x.mkv.diag.json").write_text(json.dumps(sidecar(first_ms=1794963283329, last_ms=1794963325000),
                                                            sort_keys=True))
    f = scan.scan_block(block)
    assert f["camera_first"] == ["2026-11-18 09:54:43.329", "2026-11-18 09:54:46.311"]
    assert f["camera_last"] == ["2026-11-18 09:55:25.000", "2026-11-18 09:55:27.997"]
    assert f["frame0"] == "2026-11-18 09:54:46.311"


def test_clean_close_unknown_when_a_sidecar_lacks_it(tmp_path):
    block = tmp_path / "b"
    block.mkdir()
    old = sidecar()
    del old["context"]["cleanClose"]
    (block / "cam01_x.mkv.diag.json").write_text(json.dumps(sidecar(), sort_keys=True))
    (block / "cam02_x.mkv.diag.json").write_text(json.dumps(old, sort_keys=True))
    assert scan.scan_block(block)["clean_close"] is None

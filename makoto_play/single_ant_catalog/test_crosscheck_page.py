"""Tests for crosscheck.py (page vs README) and page.py (safe embedding)."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crosscheck as C  # noqa: E402
import page  # noqa: E402

README = """## Recordings

| block | start (trigger) | stop | frames per camera | chunks | notes |
|---|---|---|---|---|---|
| `20261118/block01` | 2026-11-18 09:54:44.754 | 2026-11-19 08:46:31 | 1,973,781 (22.9 h) | 000-045 | note |

Clock of frame 0 (cam01, PC1): 2026-11-18 09:54:46.311 (block 2, 41.686854 ms per frame).
"""
FACTS = {"frame0": "2026-11-18 09:54:46.311", "ms_per_frame": 41.686854, "frames": [1973781],
         "last_frame": "2026-11-19 08:46:06.991",
         "session": {"trigger": "2026-11-18 09:54:44.754", "stop": "2026-11-19 08:46:31.716"},
         "pipeline": {"n_chunks": [46]}}

# Round-2 style: a schedule line, times without seconds and a stop rounded to the minute.
SCHEDULE = """- First block: `20261105/block01`, 2026-11-05 02:53 -> 10:56.
- Second block: `20261105/block02`, 2026-11-05 10:56:55 -> 2026-11-06 09:40 (22 h 43 m, 1,961,766 frames on every
  camera). Its session log has one NOTE.
"""
FACTS2 = {"frame0": "2026-11-05 10:56:55.010", "ms_per_frame": 41.686949, "frames": [1961766],
          "last_frame": "2026-11-06 09:39:54.995",
          "session": {"trigger": "2026-11-05 10:56:54.577", "stop": "2026-11-06 09:40:18.700"}}

# Airflow-set style: start -> stop in one cell, stop = the first PC to stop (session-log AGENT line).
ARROW = """| `20261112/block01` | `sess_20261112_000453` | 11-12 00:05:12 -> 11-12 14:48:29 | 14 h 43 m | 1,271,129 | none |
First encoded frame, by PC: block01 PC1 00:05:15.079, PC2 00:05:12.556.
"""
FACTS3 = {"frame0": "2026-11-12 00:05:15.079", "ms_per_frame": 41.686636, "frames": [1271129],
          "last_frame": "2026-11-12 14:48:24.123", "camera_last": ["2026-11-12 14:48:21.162"],
          "session": {"trigger": "2026-11-12 00:05:12.556", "stop": "2026-11-12 14:48:45.895",
                      "pc_stops": [{"time": "2026-11-12 14:48:29.394", "pc": "PC1"},
                                   {"time": "2026-11-12 14:48:37.633", "pc": "PC2-arduino"}]}}


def results(facts=FACTS, readme=README, block="20261118/block01"):
    return {c["item"]: c["ok"] for c in C.block_checks(readme, block, facts)}


def test_every_value_matches_the_readme():
    assert results() == {"frame 0 clock": True, "frames per camera": True, "start": True,
                         "stop": True, "chunks": True}


def test_a_different_value_is_reported():
    r = results({**FACTS, "frames": [1973780], "ms_per_frame": 41.6868})
    assert r["frames per camera"] is False and r["frame 0 clock"] is False


def test_a_block_missing_from_the_readme_is_not_a_match():
    r = results(block="20261126/block01", facts={**FACTS, "frame0": "2026-11-26 12:30:17.308"})
    assert r == {"frame 0 clock": None, "README line": None}


def test_stop_to_the_minute_or_the_last_frame():
    readme = README.replace("2026-11-19 08:46:31 |", "2026-11-19 08:46 |")
    assert results(readme=readme)["stop"] is True
    readme = README.replace("2026-11-19 08:46:31 |", "2026-11-19 08:46:06 |")
    assert results(readme=readme)["stop"] is True
    readme = README.replace("2026-11-19 08:46:31 |", "2026-11-19 09:00 |")
    assert results(readme=readme)["stop"] is False


def test_schedule_line_with_frames_and_a_start_that_is_frame_0():
    checks = {c["item"]: c for c in C.block_checks(SCHEDULE, "20261105/block02", FACTS2)}
    assert checks["start"]["ok"] and checks["start"]["matched"] == "cam01's first frame (frame 0)"
    assert checks["stop"]["ok"] and checks["frames per camera"]["ok"]
    assert "chunks" not in checks


def test_schedule_line_without_frames_says_nothing_about_them():
    facts = {**FACTS2, "frame0": "2026-11-05 02:53:03.239", "session": {"trigger": "2026-11-05 02:53:04.176",
             "stop": "2026-11-05 10:56:37.147"}, "last_frame": "2026-11-05 10:56:12.805"}
    r = results(facts, SCHEDULE, "20261105/block01")
    assert r["start"] is True and r["stop"] is True and "frames per camera" not in r


def test_arrow_cell_stop_is_the_first_pc_to_stop():
    checks = {c["item"]: c for c in C.block_checks(ARROW, "20261112/block01", FACTS3)}
    assert checks["stop"]["ok"] and checks["stop"]["matched"].startswith("the first PC to stop (PC1")
    assert checks["start"]["matched"] == "the session-log trigger"
    assert checks["frame 0 clock"]["ok"] and "clock only" in checks["frame 0 clock"]["matched"]


def test_a_count_inside_a_longer_number_does_not_match():
    readme = README.replace("1,973,781 (22.9 h)", "11,973,781 (22.9 h)")
    assert results(readme=readme)["frames per camera"] is False


def test_two_frame_counts_must_both_be_written():
    readme = ARROW.replace("1,271,129", "1,271,129 (cam03: 1,271,127)")
    assert results({**FACTS3, "frames": [1271127, 1271129]}, readme, "20261112/block01")["frames per camera"] is True
    assert results({**FACTS3, "frames": [1271125, 1271129]}, readme, "20261112/block01")["frames per camera"] is False


@pytest.mark.parametrize("shown, full, ok", [
    ("2026-11-05 10:56:55", "2026-11-05 10:56:54.577", True),   # rounded to the second
    ("2026-11-05 10:56:54", "2026-11-05 10:56:54.577", True),   # cut to the second
    ("09:40", "2026-11-06 09:39:54.995", True),                 # rounded to the minute, no date
    ("09:39", "2026-11-06 09:39:54.995", True),
    ("09:41", "2026-11-06 09:39:54.995", False),
    ("11-12 00:05:12", "2026-11-12 00:05:12.556", True),        # month-day without the year
    ("11-13 00:05:12", "2026-11-12 00:05:12.556", False),
    ("00:05:15.079", "2026-11-12 00:05:15.079", True),
    ("2026-11-12 23:59", "2026-11-12 23:59:40.000", True),     # cut; rounding would cross midnight
])
def test_time_matches(shown, full, ok):
    assert C.time_matches(shown, full) is ok


def test_data_json_cannot_close_the_script_tag():
    note = "</script><!--<script>alert(1)</script>/*__JS__*/"
    text = page.data_json({"note": note})
    assert "<" not in text
    assert json.loads(text)["note"] == note
    blob = page.render({"note": note}).split('id="data">')[1].split("</script>")[0]
    assert json.loads(blob)["note"] == note


def test_render_inlines_everything():
    html = page.render({"meta": {}, "rounds": []})
    assert "/*__CSS__*/" not in html and "__DATA__" not in html and "/*__JS__*/" not in html
    assert "<script src" not in html and "<link" not in html and "http://" not in html.split("<script type")[0]

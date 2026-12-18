"""Integration test: a new round built from table rows alone (synthetic records tree and block)."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_catalog as B  # noqa: E402
from records import EVENT_COLUMNS  # noqa: E402
from test_records import layout_rows, write_xlsx  # noqa: E402
from test_scan import sidecar  # noqa: E402


def tsv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(["\t".join(header)] + ["\t".join(r) for r in rows]) + "\n", encoding="utf-8")


def tree(tmp_path):
    records, root = tmp_path / "_records", tmp_path / "single_ants"
    cat = records / "catalog"
    tsv(cat / "rounds.tsv", ["round", "label", "records_dir", "layout", "census", "purpose", "manipulations", "match_rule", "source"],
        [["9", "Round 9", "round9", "layout.xlsx", "per_block", "test round", "none", "round + cup + tag ID", "round9/README.md"]])
    tsv(cat / "statuses.tsv", ["status", "state", "meaning", "source"],
        [["ok", "ok", "own ID read", "round9/README.md"]])
    tsv(cat / "round_notes.tsv", ["round", "n", "text", "source"], [["9", "1", "41 ants", "round9/README.md: Cups"]])
    tsv(cat / "blocks.tsv", ["block", "round", "phase", "cup_ids", "moves", "hmats", "shortcuts", "note", "source"],
        [["20261118/block01", "9", "baseline", "round9/cup_tag_ids.tsv", "", "", "baseline", "", "round9/README.md"]])
    tsv(cat / "groups.tsv", ["round", "grouping", "group", "cups", "rule", "source"],
        [["9", "p", "treated", "1;2", "left", "round9/README.md"]])
    tsv(cat / "lights.tsv", ["from", "until", "mode", "lights_on", "lights_off", "measured", "note", "source"],
        [["2026-11-16 00:00", "2026-11-20 00:00", "LD", "05:33", "19:32", "no", "timer", "round9/README.md"]])
    tsv(cat / "events.tsv", EVENT_COLUMNS,
        [["E1", "2026-11-18 19:35", "2026-11-18 20:45", "", "9", "20261118/block01", "disturbance", "all",
          "people in view", "1", "round9/README.md: Timeline"]])
    (records / "round9").mkdir(parents=True)
    write_xlsx(records / "round9" / "layout.xlsx", layout_rows())
    tsv(records / "round9" / "cup_tag_ids.tsv", ["cup", "colony", "role", "tag_id", "status", "in_cup_from", "in_cup_until"],
        [[str(c), "#14", "nurse", str(c + 10), "ok", "", ""] for c in range(1, 42)])
    (records / "round9" / "README.md").write_text(
        "| `20261118/block01` | 2026-11-18 09:54:44.754 | 2026-11-19 08:46 | 1,000 | 000-000 | x |\n"
        "Clock of frame 0: 2026-11-18 09:54:46.311, 41.686854 ms per frame\n", encoding="utf-8")
    block = root / "20261118" / "block01"
    block.mkdir(parents=True)
    (block / "cam01_cam0_2026-11-18-09-54-29.mkv.diag.json").write_text(json.dumps(sidecar(), sort_keys=True))
    (block / "sess_20261118_095421.txt").write_text(
        "2026-11-18 09:54:44.754\tRX\tCamera trigger started: 24.00 fps\n2026-11-19 08:46:31.716\tSESS\t==== STOP x ====\n")
    return records, root


def test_blocks_are_ordered_by_time_even_without_a_scan():
    scanned = {"frame0": "2026-11-18 09:54:46.311"}
    keys = sorted([("20261119/block01", None), ("20261118/block01", scanned), ("20261116/block01", None)],
                  key=lambda b: B.order_key(*b))
    assert [k for k, _ in keys] == ["20261116/block01", "20261118/block01", "20261119/block01"]
    same_day = sorted([("20261105/block02", None), ("20261105/block01", {"frame0": "2026-11-05 02:53:03.239"})],
                      key=lambda b: B.order_key(*b))
    assert [k for k, _ in same_day] == ["20261105/block01", "20261105/block02"]


def test_build_writes_a_page_and_a_log(tmp_path, capsys):
    records, root = tree(tmp_path)
    out = tmp_path / "out" / "index.html"
    args = ["--records", str(records), "--root", str(root), "--out", str(out), "--cache", str(tmp_path / "cache.json")]
    B.main(args)
    html = out.read_text(encoding="utf-8")
    data = json.loads(html.split('<script type="application/json" id="data">')[1].split("</script>")[0])
    assert [r["round"] for r in data["rounds"]] == ["9"]
    (blk,) = data["blocks"]
    assert blk["key"] == "20261118_b01" and blk["facts"]["frame0"] == "2026-11-18 09:54:46.311"
    assert {c["item"]: c["ok"] for c in blk["checks"]}["frame 0 clock"] is True
    assert len(data["occupants"]) == 41 and data["occupants"][0]["groups"] == {"p": "treated"}
    assert data["events"][0]["exclude"] is True
    assert list((records / "catalog" / "logs").glob("build_catalog_log_*.txt"))
    assert json.loads((tmp_path / "cache.json").read_text())["20261118/block01"]["facts"]["n_cameras"] == 1
    B.main(args)
    assert "20261118/block01: cached" in capsys.readouterr().out


def test_a_status_without_a_meaning_stops_the_build(tmp_path, capsys):
    records, root = tree(tmp_path)
    tsv(records / "round9" / "cup_tag_ids.tsv", ["cup", "colony", "role", "tag_id", "status", "in_cup_from", "in_cup_until"],
        [[str(c), "#14", "nurse", str(c + 10), "odd" if c == 5 else "ok", "", ""] for c in range(1, 42)])
    out = tmp_path / "out" / "index.html"
    with pytest.raises(SystemExit):
        B.main(["--records", str(records), "--root", str(root), "--out", str(out), "--cache", str(tmp_path / "c.json")])
    assert "statuses.tsv has no row for status ['odd']" in capsys.readouterr().out
    assert not out.exists()


def one_ant_event(records, cup, tag):
    """Replace the events of the synthetic round by the death of one ant."""
    tsv(records / "catalog" / "events.tsv", [*EVENT_COLUMNS, "tag_id"],
        [["E1", "2026-11-18 19:35", "", "", "9", "20261118/block01", "death", cup, "stops", "0", "round9/README.md: Timeline", tag]])


def test_the_tag_of_an_event_must_be_an_ant_of_the_cup(tmp_path, capsys):
    records, root = tree(tmp_path)
    one_ant_event(records, "3", "13")                     # cup 3 holds ID 13 in the synthetic ant table
    data = build(tmp_path, records, root)
    assert data["events"][0]["tag_id"] == "13"
    one_ant_event(records, "3", "14")
    with pytest.raises(SystemExit):
        build(tmp_path, records, root)
    assert "events.tsv: E1 names ID 14, which the ant tables do not list in cup 3" in capsys.readouterr().out


OCC = {"round": "6", "block": "b1", "cup": 10, "tag_id": "2", "status": "ok", "in_cup_from": "", "in_cup_until": ""}
STATUSES = {"ok": {"state": "ok"}, "escaped_in": {"state": "mixed"}}


def check_counts(n_ants, *rows):
    B.check_ant_counts([{"round": "6", "cups": [{"cup": 10, "n_ants": n_ants}]}], [{**OCC, **r} for r in rows], STATUSES)


def test_the_ant_table_must_hold_the_ants_of_the_layout():
    check_counts(2, {}, {"tag_id": "83"})
    check_counts(1, {})
    check_counts(2)                                       # no ant table yet
    with pytest.raises(B.RecordError, match="cup 10 of round 6 holds 2 ants in the layout sheet, but the ant tables list 1 at a time"):
        check_counts(2, {})
    with pytest.raises(B.RecordError, match="holds 1 ant in the layout sheet, but the ant tables list 2 at a time"):
        check_counts(1, {}, {"tag_id": "83"})


def test_ants_one_after_the_other_and_visitors_are_not_counted_together():
    change = "2026-12-12 10:00:00"
    check_counts(1, {"in_cup_until": change}, {"tag_id": "83", "in_cup_from": change})
    check_counts(1, {}, {"tag_id": "83", "status": "escaped_in"})


FIGURE_ROWS = [
    ["F1", "9", "20261118/block01", "round9/aruco/activity.png", "Activity per cup", "One row per cup.",
     "moving seconds per minute", "1", "2026-11-19", "round9/README.md: Files"],
    ["F2", "9", "", "round9/actogram.png", "Actogram", "Pooled per role.", "moving, % of seen time", "0",
     "2026-11-20", "round9/README.md: Files"],
]


def add_figures(records, rows=FIGURE_ROWS, files=("round9/aruco/activity.png", "round9/actogram.png")):
    from records import FIGURE_COLUMNS
    tsv(records / "catalog" / "figures.tsv", FIGURE_COLUMNS, rows)
    for rel in files:
        (records / rel).parent.mkdir(parents=True, exist_ok=True)
        (records / rel).write_bytes(b"\x89PNG\r\n\x1a\n")


def build(tmp_path, records, root, *extra):
    out = tmp_path / "out" / "index.html"
    B.main(["--records", str(records), "--root", str(root), "--out", str(out), "--cache", str(tmp_path / "c.json"), *extra])
    html = out.read_text(encoding="utf-8")
    return json.loads(html.split('<script type="application/json" id="data">')[1].split("</script>")[0])


def test_a_page_without_a_figures_table_has_no_figures(tmp_path):
    records, root = tree(tmp_path)
    assert build(tmp_path, records, root)["figures"] == []


def test_figures_reach_the_page_with_their_block_keys(tmp_path, capsys):
    records, root = tree(tmp_path)
    add_figures(records)
    data = build(tmp_path, records, root)
    assert [(f["id"], f["rounds"], f["blocks"], f["per_cup"]) for f in data["figures"]] == [
        ("F1", ["9"], ["20261118_b01"], True), ("F2", ["9"], [], False)]
    assert data["figures"][0]["path"] == "round9/aruco/activity.png"
    out = capsys.readouterr().out
    assert "2 figures)" in out
    # the round README, the ant table and the layout sheet, and now the two figure files
    assert "record links: 5 checked, 0 missing" in out


def test_a_figure_without_its_file_stops_the_build(tmp_path, capsys):
    records, root = tree(tmp_path)
    add_figures(records, files=("round9/aruco/activity.png",))
    out = tmp_path / "out" / "index.html"
    with pytest.raises(SystemExit):
        B.main(["--records", str(records), "--root", str(root), "--out", str(out), "--cache", str(tmp_path / "c.json")])
    assert "figures.tsv: file not found for ['F2: round9/actogram.png']" in capsys.readouterr().out
    assert not out.exists()


def test_a_figure_path_must_be_spelled_as_the_file_is(tmp_path, capsys):
    """A Windows drive finds Actogram.png for actogram.png; the bucket's Linux mount does not."""
    records, root = tree(tmp_path)
    rows = [FIGURE_ROWS[0], [*FIGURE_ROWS[1][:3], "round9/Actogram.png", *FIGURE_ROWS[1][4:]]]
    add_figures(records, rows)
    with pytest.raises(SystemExit):
        build(tmp_path, records, root)
    assert "file not found for ['F2: round9/Actogram.png']" in capsys.readouterr().out


def test_figures_of_a_round_that_is_not_built_are_dropped_and_not_looked_for(tmp_path):
    records, root = tree(tmp_path)
    cat = records / "catalog"
    header = ["round", "label", "records_dir", "layout", "census", "purpose", "manipulations", "match_rule", "source"]
    row9 = ["9", "Round 9", "round9", "layout.xlsx", "per_block", "test round", "none", "round + cup + tag ID",
            "round9/README.md"]
    tsv(cat / "rounds.tsv", header, [row9, ["10", "Round 10", *row9[2:]]])
    other = ["F3", "10", "", "round10/missing.png", "Other round", "x", "y", "0", "2026-11-20", "round9/README.md"]
    both = ["F4", "9;10", "", "round10/missing_too.png", "Both rounds", "x", "y", "0", "2026-11-20", "round9/README.md"]
    add_figures(records, [*FIGURE_ROWS, other, both])
    data = build(tmp_path, records, root, "--rounds", "9")
    assert [f["id"] for f in data["figures"]] == ["F1", "F2"]
    with pytest.raises(SystemExit):          # with every round built, the files of F3 and F4 are missed
        build(tmp_path, records, root)


def add_rest_series(records):
    from hourly import TABLE_COLUMNS
    from test_hourly import ANT_HEADER, HOURLY_HEADER, ant, hour
    tsv(records / "catalog" / "rest_series.tsv", TABLE_COLUMNS, [["rest_x", "round9", "rest_x/README.md"]])
    tsv(records / "rest_x" / "series_ants.tsv", ANT_HEADER,
        [ant("cup 1 ID 11", "1", "11", "20261118_b01", view="round9"),
         ant("cup 2 ID 12", "2", "12", "20261118_b01", "2026-11-18 10:30", "tag not read to the end", view="round9")])
    tsv(records / "rest_x" / "series_round9_hourly.tsv", HOURLY_HEADER,
        [hour("cup 1 ID 11", "1", "11", "2026-11-18 09:00", view="round9"),
         hour("cup 2 ID 12", "2", "12", "2026-11-18 09:00", view="round9")])
    (records / "rest_x" / "README.md").write_text("x", encoding="utf-8")


def test_without_a_rest_series_table_the_page_has_no_strips(tmp_path):
    records, root = tree(tmp_path)
    assert build(tmp_path, records, root)["rest"] == {"views": [], "entries": []}


def test_the_rest_series_reaches_the_page(tmp_path, capsys):
    records, root = tree(tmp_path)
    add_rest_series(records)
    rest = build(tmp_path, records, root)["rest"]
    assert rest["views"] == [{"folder": "rest_x", "view": "round9", "source": "rest_x/README.md", "blocks": ["20261118_b01"]}]
    assert [(e["cup"], e["tag_id"], e["flags"], e["rest"]) for e in rest["entries"]] == [(1, "11", "u", [45]), (2, "12", "u", [45])]
    assert rest["entries"][1]["cut"]["kind"] == "not_read"
    assert "rest series: 1 view, 2 ants, 2 ant-hours" in capsys.readouterr().out


def test_the_source_of_a_rest_series_is_link_checked(tmp_path, capsys):
    records, root = tree(tmp_path)
    add_rest_series(records)
    (records / "rest_x" / "README.md").unlink()
    build(tmp_path, records, root)
    assert "1 missing: ['rest_x/README.md']" in capsys.readouterr().out


def test_a_page_of_other_rounds_gets_no_strips(tmp_path):
    records, root = tree(tmp_path)
    cat = records / "catalog"
    header = ["round", "label", "records_dir", "layout", "census", "purpose", "manipulations", "match_rule", "source"]
    row9 = ["9", "Round 9", "round9", "layout.xlsx", "per_block", "test round", "none", "round + cup + tag ID",
            "round9/README.md"]
    tsv(cat / "rounds.tsv", header, [row9, ["10", "Round 10", *row9[2:]]])
    add_rest_series(records)
    assert build(tmp_path, records, root, "--rounds", "10")["rest"] == {"views": [], "entries": []}


def test_a_rest_series_naming_a_block_the_catalog_lacks_stops_the_build(tmp_path, capsys):
    records, root = tree(tmp_path)
    add_rest_series(records)
    p = records / "rest_x" / "series_ants.tsv"
    p.write_text(p.read_text(encoding="utf-8").replace("20261118_b01", "20261118_b01,20261119_b01"), encoding="utf-8")
    with pytest.raises(SystemExit):
        build(tmp_path, records, root)
    assert "unknown block ['20261119_b01']" in capsys.readouterr().out


def add_samples(records, ants=None):
    from samples import ANALYSIS_COLUMNS, ANT_COLUMNS
    tsv(records / "an_x" / "ants.tsv", ["ant"], [["cup 1 ID 11"]])
    (records / "an_x" / "README.md").write_text("x", encoding="utf-8")
    tsv(records / "catalog" / "samples.tsv", ANALYSIS_COLUMNS,
        [["A1", "Rest per hour", "2026-11-27", "an_x", "an_x/ants.tsv", "an ant with a used hour", "an_x/README.md: Ants"]])
    tsv(records / "catalog" / "sample_ants.tsv", ANT_COLUMNS, ants or
        [["A1", "9", "treated", "cup 1 ID 11", "9/cup 1 ID 11"], ["A1", "9", "", "cup 3 ID 13", "9/cup 3 ID 13"]])


def test_without_samples_tables_the_page_has_no_samples(tmp_path):
    records, root = tree(tmp_path)
    assert build(tmp_path, records, root)["samples"] == {"analyses": [], "rounds": {}, "total": {"ants": 0, "round_sum": 0}}


def test_the_ants_in_the_analyses_reach_the_page(tmp_path, capsys):
    records, root = tree(tmp_path)
    add_samples(records)
    s = build(tmp_path, records, root)["samples"]
    assert s["analyses"][0]["rounds"] == [{"round": "9", "n": 2, "groups": [["treated", 1], ["no group", 1]]}]
    assert s["rounds"] == {"9": {"n": 2, "also_in": []}} and s["total"] == {"ants": 2, "round_sum": 2}
    out = capsys.readouterr().out
    assert "ants in the analyses: 1 analysis, 2 different ants" in out
    assert "record links: 5 checked, 0 missing" in out          # 3 of the round, an_x/ants.tsv and an_x/README.md


def test_samples_of_a_round_the_catalog_lacks_stop_the_build(tmp_path, capsys):
    records, root = tree(tmp_path)
    add_samples(records, [["A1", "8", "", "cup 1 ID 11", "8/cup 1 ID 11"]])
    with pytest.raises(SystemExit):
        build(tmp_path, records, root)
    assert "unknown round '8'" in capsys.readouterr().out


def test_a_mock_of_some_rounds_keeps_only_figures_of_those_rounds():
    figures = [{"id": "F1", "rounds": ["3"]}, {"id": "F2", "rounds": ["3", "4"]}, {"id": "F3", "rounds": ["4"]}]
    assert [f["id"] for f in B.figures_of(figures, lambda rid: rid == "3")] == ["F1"]
    assert [f["id"] for f in B.figures_of(figures, lambda rid: True)] == ["F1", "F2", "F3"]


def test_figure_sources_are_among_the_checked_links():
    data = {"rounds": [], "blocks": [], "events": [], "lights": [],
            "figures": [{"path": "round3/aruco/a.png", "source": "round3/README.md: Files"}]}
    assert B.record_links(data) == ["round3/README.md", "round3/aruco/a.png"]


def test_record_links_need_a_folder():
    data = {"rounds": [{"source": "round3/README.md: Files (cup_tag_ids_x.tsv)"}],
            "blocks": [{"facts": {"model": "a/b.npz"}, "hmats": "round2/h.npz"}], "events": [],
            "lights": [{"source": "_records/README.md + Makoto"}]}
    assert B.record_links(data) == ["README.md", "round2/h.npz", "round3/README.md"]


def test_round_ids_and_census_kinds_are_checked(tmp_path):
    records, _ = tree(tmp_path)
    cat = records / "catalog"
    text = (cat / "rounds.tsv").read_text(encoding="utf-8")
    (cat / "rounds.tsv").write_text(text.replace("per_block", "weekly"), encoding="utf-8")
    with pytest.raises(B.RecordError, match="census"):
        B.load_catalog(cat)
    (cat / "rounds.tsv").write_text(text.replace("\n9\t", "\n9 b\t"), encoding="utf-8")
    with pytest.raises(B.RecordError, match="round id"):
        B.load_catalog(cat)


CLIP_ROW = ["r9_one_cup01_day", "9", "20261118/block01", "1", "11", "treated", "day, active", "light",
            "2026-11-18 12:00:00", "30", "round9/wells.json", "nearest to the median of its group", "made for the test"]


def add_clips(records, film=True):
    from clips import COLUMNS
    tsv(records / "catalog" / "clips.tsv", COLUMNS, [CLIP_ROW])
    (records / "clips").mkdir(exist_ok=True)
    if film:
        (records / "clips" / "r9_one_cup01_day.mp4").write_bytes(b"film")
    known = {"row": dict(zip(COLUMNS, CLIP_ROW)), "cameras": [13], "notes": [], "made": "2026-12-18 10:00:00"}
    (records / "clips" / "r9_one_cup01_day.json").write_text(json.dumps(known), encoding="utf-8")


def test_without_a_clip_list_the_page_has_no_clips(tmp_path):
    records, root = tree(tmp_path)
    assert build(tmp_path, records, root)["clips"] == []


def test_the_video_clips_reach_the_page(tmp_path, capsys):
    records, root = tree(tmp_path)
    add_clips(records)
    clip, = build(tmp_path, records, root)["clips"]
    assert (clip["path"], clip["key"], clip["cameras"], clip["made"]) == (
        "clips/r9_one_cup01_day.mp4", "20261118_b01", [13], "2026-12-18")
    assert "video clips: 1 (0 with a note)" in capsys.readouterr().out


def test_a_clip_without_its_film_stops_the_build(tmp_path, capsys):
    records, root = tree(tmp_path)
    add_clips(records, film=False)
    with pytest.raises(SystemExit):
        build(tmp_path, records, root)
    assert "clips/r9_one_cup01_day.mp4" in capsys.readouterr().out

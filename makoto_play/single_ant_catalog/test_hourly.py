"""Tests for hourly.py: the hourly rest of each cup's ant, read from a rest series for the page."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hourly as H  # noqa: E402
from records import RecordError  # noqa: E402

ANT_HEADER = ["round", "ant", "row", "cup", "cup_last", "tag_id", "colony", "role", "group", "blocks",
              "id_table_status", "first_minute", "last_minute", "left_out_after", "reason", "motionless_from",
              "hours_after_last_walk", "tag_seen_share_in_them", "hours_used"]
HOURLY_HEADER = ["round", "ant", "row", "cup", "tag_id", "group", "hour", "use", "after_cut_off", "rec", "seen",
                 "pairs", "moving", "path", "small", "bouts", "bout_s", "rest_min_h", "unseen_min_h", "move_min_h",
                 "speed_mm_s", "bouts_h", "bout_min"]
BLOCKS = {"20261116_b01", "20261118_b01"}


def tsv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(["\t".join(header)] + ["\t".join(r) for r in rows]) + "\n", encoding="utf-8")


def ant(name, cup, tag, blocks, cut="", reason="", still="", view="v1", cup_last=None):
    row = dict.fromkeys(ANT_HEADER, "")
    row.update({"round": view, "ant": name, "cup": cup, "cup_last": cup_last or cup, "tag_id": tag, "blocks": blocks,
                "left_out_after": cut, "reason": reason, "motionless_from": still})
    return [row[c] for c in ANT_HEADER]


def hour(name, cup, tag, when, use="1", after="0", rec="3600.0", seen="3500.0", rest="44.648", unseen="0.63",
         view="v1"):
    row = dict.fromkeys(HOURLY_HEADER, "0")
    row.update({"round": view, "ant": name, "cup": cup, "tag_id": tag, "hour": when, "use": use,
                "after_cut_off": after, "rec": rec, "seen": seen, "rest_min_h": rest, "unseen_min_h": unseen})
    return [row[c] for c in HOURLY_HEADER]


def series(tmp_path, ants, hours, view="v1", table_rows=None):
    """A records folder with one rest series and the catalog table that names it."""
    records = tmp_path / "_records"
    folder = records / "rest_x"
    tsv(folder / "series_ants.tsv", ANT_HEADER, ants)
    tsv(folder / f"series_{view}_hourly.tsv", HOURLY_HEADER, hours)
    table = records / "catalog" / "rest_series.tsv"
    tsv(table, H.TABLE_COLUMNS, table_rows or [["rest_x", view, "rest_x/README.md"]])
    return table, records


def test_hours_become_one_strip_per_ant_with_a_reason_for_every_grey_hour(tmp_path):
    hours = [hour("cup 36 ID 17", "36", "17", "2026-11-16 21:00"),
             hour("cup 36 ID 17", "36", "17", "2026-11-16 22:00", use="0", rec="1200.0"),
             hour("cup 36 ID 17", "36", "17", "2026-11-17 00:00", use="0", seen="200.0"),
             hour("cup 36 ID 17", "36", "17", "2026-11-17 01:00", use="0"),
             hour("cup 36 ID 17", "36", "17", "2026-11-17 02:00", use="0", after="1", rest="", unseen="")]
    ants = [ant("cup 36 ID 17", "36", "17", "20261116_b01", "2026-11-17 01:36", "dead: tag read, no movement to the end",
                "2026-11-17 07:00")]
    table, records = series(tmp_path, ants, hours)
    rest = H.load_rest_series(table, records, BLOCKS)
    assert rest["views"] == [{"folder": "rest_x", "view": "v1", "source": "rest_x/README.md", "blocks": ["20261116_b01"]}]
    (e,) = rest["entries"]
    assert (e["cup"], e["tag_id"], e["blocks"], e["h0"]) == (36, "17", ["20261116_b01"], "2026-11-16 21:00")
    assert e["flags"] == "up-fnc"          # used, part recorded, no row (not recorded), few reads, other, after cut-off
    assert e["rest"] == [45, None, None, None, None, None] and e["unseen"] == [1, None, None, None, None, None]
    assert e["cut"] == {"after": "2026-11-17 01:36", "kind": "dead", "still_from": "2026-11-17 07:00"}


def test_an_ant_without_a_cut_off_and_one_whose_tag_is_not_read(tmp_path):
    hours = [hour("cup 1 ID 34", "1", "34", "2026-11-16 21:00"), hour("cup 2 ID 5", "2", "5", "2026-11-18 10:00")]
    ants = [ant("cup 1 ID 34", "1", "34", "20261116_b01,20261118_b01"),
            ant("cup 2 ID 5", "2", "5", "20261118_b01", "2026-11-18 10:30", "tag not read to the end")]
    table, records = series(tmp_path, ants, hours)
    first, second = H.load_rest_series(table, records, BLOCKS)["entries"]
    assert first["cut"] is None and first["blocks"] == ["20261116_b01", "20261118_b01"]
    assert second["cut"] == {"after": "2026-11-18 10:30", "kind": "not_read", "still_from": ""}


@pytest.mark.parametrize("ants, hours, msg", [
    ([ant("a", "1", "34", "20261199_b01")], [hour("a", "1", "34", "2026-11-16 21:00")], "unknown block"),
    ([ant("a", "1", "34", "20261116_b01", "2026-11-17 01:36", "asleep")], [hour("a", "1", "34", "2026-11-16 21:00")],
     "unknown cut-off reason"),
    ([ant("a", "1", "34", "20261116_b01")], [hour("b", "1", "34", "2026-11-16 21:00")], "not in series_ants.tsv"),
    ([ant("a", "1", "34", "20261116_b01", cup_last="7")], [hour("a", "1", "34", "2026-11-16 21:00")],
     "follows ants across cups"),
    ([ant("a", "42", "34", "20261116_b01")], [hour("a", "42", "34", "2026-11-16 21:00")], "cup out of range"),
    ([ant("a", "1", "34", "20261116_b01")], [hour("a", "1", "34", "11-16 21:00")], "bad hour"),
    ([ant("a", "1", "34", "20261116_b01")], [hour("a", "1", "34", "2026-11-16 22:00"), hour("a", "1", "34", "2026-11-16 21:00")],
     "not in time order"),
    ([ant("a", "1", "34", "20261116_b01")], [hour("a", "1", "34", "2026-11-16 21:00"), hour("a", "1", "34", "2026-11-16 21:00")],
     "twice"),
    ([ant("a", "1", "34", "20261116_b01")], [hour("a", "1", "34", "2026-11-16 21:30")], "not a whole hour"),
    ([ant("a", "1", "34", "20261116_b01")], [hour("a", "1", "34", "2026-11-16 21:00", rest="NaN")], "bad number"),
    ([ant("a", "1", "34", "20261116_b01")], [hour("a", "1", "34", "2026-11-16 21:00", rest="")], "bad number"),
    ([ant("a", "1", "34", "20261116_b01")], [hour("a", "1", "34", "2026-11-16 21:00", rec="many", use="0")], "bad number"),
    ([ant("a", "1", "34", "20261116_b01")], [hour("a", "1", "34", "2026-11-16 21:00", use="1.0")], "use must be"),
    ([ant("a", "1", "34", "20261116_b01"), ant("a", "2", "35", "20261116_b01")], [hour("a", "1", "34", "2026-11-16 21:00")],
     "twice in series_ants.tsv"),
    ([ant("a", "1", "34", "20261116_b01")], [hour("a", "2", "34", "2026-11-16 21:00")], "cup or tag ID differs"),
    ([ant("a", "1", "34", "20261116_b01")], [hour("a", "1", "35", "2026-11-16 21:00")], "cup or tag ID differs"),
])
def test_bad_series_stop_the_build(tmp_path, ants, hours, msg):
    table, records = series(tmp_path, ants, hours)
    with pytest.raises(RecordError, match=msg):
        H.load_rest_series(table, records, BLOCKS)


def test_a_missing_series_file_or_a_folder_outside_records_stops_the_build(tmp_path):
    table, records = series(tmp_path, [ant("a", "1", "34", "20261116_b01")], [hour("a", "1", "34", "2026-11-16 21:00")],
                            table_rows=[["rest_x", "v2", "rest_x/README.md"]])
    with pytest.raises(RecordError, match="series_v2_hourly.tsv"):
        H.load_rest_series(table, records, BLOCKS)
    tsv(table, H.TABLE_COLUMNS, [["../elsewhere", "v1", "x"]])
    with pytest.raises(RecordError, match="bad folder"):
        H.load_rest_series(table, records, BLOCKS)
    tsv(table, H.TABLE_COLUMNS, [["rest_x", "v1", ""]])
    with pytest.raises(RecordError, match="no source"):
        H.load_rest_series(table, records, BLOCKS)


def test_ants_sharing_a_cup_come_in_time_order(tmp_path):
    hours = [hour("cup 12 ID 81", "12", "81", "2026-11-18 20:00"), hour("cup 12 ID 23", "12", "23", "2026-11-18 10:00")]
    ants = [ant("cup 12 ID 81", "12", "81", "20261118_b01"), ant("cup 12 ID 23", "12", "23", "20261118_b01")]
    table, records = series(tmp_path, ants, hours)
    assert [e["tag_id"] for e in H.load_rest_series(table, records, BLOCKS)["entries"]] == ["23", "81"]


def test_a_mock_of_some_rounds_keeps_the_strips_of_its_blocks_only():
    rest = {"views": [{"view": "v1", "blocks": ["b1", "b2"]}],
            "entries": [{"ant": "x", "blocks": ["b1", "b2"]}, {"ant": "y", "blocks": ["b2"]}]}
    kept = H.rest_of(rest, {"b1"})
    assert kept["views"] == [{"view": "v1", "blocks": ["b1"]}]
    assert kept["entries"] == [{"ant": "x", "blocks": ["b1"]}]
    assert H.rest_of(H.EMPTY, {"b1"}) == H.EMPTY

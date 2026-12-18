"""Tests of clips.py: the clip list and the clip files the page plays."""
import json

import pytest

from clips import COLUMNS, load_clips
from records import RecordError

ROW = dict(id="r9_one_cup02_day", round="9", block="20260101/block01", cup="2", tags="12;34", group="one ant",
           kind="LD day, active", light="light", start="2026-01-01 13:58:15", seconds="30", wells="r/wells.json",
           why="nearest to the group median", source="r/tables/rest.tsv")
BLOCKS = {"20260101/block01": "9", "20260201/block01": "8"}


def bucket(tmp_path, rows=(ROW,), record=True, film=True, **changed):
    """A records folder with catalog/clips.tsv and, per row, clips/<id>.mp4 and clips/<id>.json."""
    records = tmp_path / "_records"
    (records / "catalog").mkdir(parents=True)
    (records / "clips").mkdir()
    lines = ["\t".join(COLUMNS)] + ["\t".join(row[c] for c in COLUMNS) for row in rows]
    (records / "catalog" / "clips.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for row in rows:
        if film:
            (records / "clips" / f"{row['id']}.mp4").write_bytes(b"film")
        if record:
            known = {"id": row["id"], "row": dict(row), "cameras": [17, 13], "notes": [], "made": "2026-01-02 10:00:00",
                     **changed}
            (records / "clips" / f"{row['id']}.json").write_text(json.dumps(known), encoding="utf-8")
    return records


def load(records, kept=("9",)):
    return load_clips(records / "catalog", records, BLOCKS, set(kept))


def test_without_a_clip_list_the_page_has_no_clips(tmp_path):
    (tmp_path / "catalog").mkdir()

    assert load_clips(tmp_path / "catalog", tmp_path, BLOCKS, {"9"}) == []


def test_a_clip_reaches_the_page_with_its_file_and_what_its_record_says(tmp_path):
    clip, = load(bucket(tmp_path, notes=["tag 34 is not read in the clip"]))

    assert clip == dict(
        id="r9_one_cup02_day", round="9", block="20260101/block01", key="20260101_b01", cup=2, tags=["12", "34"],
        group="one ant", kind="LD day, active", light="light", start="2026-01-01 13:58:15", seconds=30.0,
        why="nearest to the group median", source="r/tables/rest.tsv", path="clips/r9_one_cup02_day.mp4",
        cameras=[17, 13], notes=["tag 34 is not read in the clip"], made="2026-01-02")


def test_a_cup_without_known_tags_has_none(tmp_path):
    clip, = load(bucket(tmp_path, rows=[{**ROW, "tags": ""}]))

    assert clip["tags"] == []


def test_a_clip_of_a_round_the_page_leaves_out_is_left_out(tmp_path):
    assert load(bucket(tmp_path), kept=("8",)) == []


def test_a_clip_list_without_a_column_is_refused(tmp_path):
    records = bucket(tmp_path)
    (records / "catalog" / "clips.tsv").write_text("id\tround\nx\t9\n", encoding="utf-8")

    with pytest.raises(RecordError, match="needs the columns"):
        load(records)


@pytest.mark.parametrize("row, message", [
    ({**ROW, "block": "20990101/block01"}, "unknown block"),
    ({**ROW, "round": "8"}, "is of round 9"),
    ({**ROW, "cup": "two"}, "cup"),
    ({**ROW, "cup": "0"}, "cup"),
    ({**ROW, "cup": "99"}, "cup"),
    ({**ROW, "cup": "\u00b2"}, "cup"),
    ({**ROW, "seconds": "long"}, "seconds"),
    ({**ROW, "seconds": "nan"}, "seconds"),
    ({**ROW, "seconds": "inf"}, "seconds"),
    ({**ROW, "seconds": "0"}, "seconds"),
    ({**ROW, "seconds": "-5"}, "seconds"),
    ({**ROW, "id": "bad id"}, "id"),
])
def test_a_wrong_row_names_its_line(tmp_path, row, message):
    with pytest.raises(RecordError, match=f"clips.tsv line 2.*{message}"):
        load(bucket(tmp_path, rows=[row]), kept=("8", "9"))


def test_two_clips_cannot_share_an_id(tmp_path):
    with pytest.raises(RecordError, match="twice"):
        load(bucket(tmp_path, rows=[ROW, ROW]))


def test_a_clip_whose_film_is_missing_stops_the_build(tmp_path):
    with pytest.raises(RecordError, match=r"clips/r9_one_cup02_day\.mp4"):
        load(bucket(tmp_path, film=False))


def test_a_clip_without_its_record_stops_the_build(tmp_path):
    with pytest.raises(RecordError, match=r"clips/r9_one_cup02_day\.json"):
        load(bucket(tmp_path, record=False))


def test_a_film_cut_from_another_row_stops_the_build(tmp_path):
    with pytest.raises(RecordError, match="cut it again"):
        load(bucket(tmp_path, row={**ROW, "start": "2026-01-01 14:00:00"}))


def test_a_record_that_cannot_be_read_stops_the_build(tmp_path):
    records = bucket(tmp_path)
    (records / "clips" / "r9_one_cup02_day.json").write_text("{ broken", encoding="utf-8")

    with pytest.raises(RecordError, match="cannot be read"):
        load(records)


@pytest.mark.parametrize("changed", [dict(cameras=[]), dict(cameras="13"), dict(cameras=[13.5]), dict(notes="a note")])
def test_a_record_without_usable_cameras_or_notes_stops_the_build(tmp_path, changed):
    with pytest.raises(RecordError, match="cannot be read"):
        load(bucket(tmp_path, **changed))


def test_the_page_data_refuses_a_number_the_browser_cannot_read():
    from page import data_json

    with pytest.raises(ValueError):
        data_json({"seconds": float("nan")})

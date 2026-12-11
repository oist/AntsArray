"""Tests for ants.py: how the colony of the ant in each cup is found (synthetic census tables)."""
import sys

import pytest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ants  # noqa: E402

COLS = ["cup", "colony", "role", "tag_id", "status", "in_cup_from", "in_cup_until"]
LAYOUT = {c: {"cup": c, "row": 1, "col": c, "colony": "#14" if c <= 2 else "#21", "role": "nurse", "tag_id": "", "group": "", "note": ""}
          for c in range(1, 5)}


def census(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("\n".join(["\t".join(COLS)] + ["\t".join(r) for r in rows]) + "\n", encoding="utf-8")
    return name


def by(rows, block, cup, tag):
    return next(o for o in rows if o["block"] == block and o["cup"] == cup and o["tag_id"] == tag)


def test_layout_then_exchange_then_carry(tmp_path):
    b1 = census(tmp_path, "b1.tsv", [["1", "#14", "nurse", "23", "ok", "", ""], ["3", "#21", "nurse", "81", "ok", "", ""]])
    b2 = census(tmp_path, "b2.tsv", [
        ["1", "#14", "nurse", "23", "swapped_out", "", "2026-11-18 19:48:11"],
        ["1", "#14", "nurse", "81", "swapped_in", "2026-11-18 19:48:11", ""],
        ["3", "#21", "nurse", "81", "swapped_out", "", "2026-11-18 19:48:11"],
        ["3", "#21", "nurse", "23", "swapped_in", "2026-11-18 19:48:11", ""]])
    b3 = census(tmp_path, "b3.tsv", [["1", "#14", "nurse", "81", "ok", "", ""], ["3", "#21", "nurse", "23", "ok", "", ""]])
    blocks = [{"key": k, "cup_ids": f, "moves": ""} for k, f in (("b1", b1), ("b2", b2), ("b3", b3))]
    rows = ants.occupants(blocks, LAYOUT, tmp_path, {"p1": {1: "treated", 3: "treated"}})
    assert by(rows, "b1", 1, "23")["basis"] == "layout sheet"
    moved = by(rows, "b2", 1, "81")
    assert moved["ant_colony"] == "#21" and moved["cup_before"] == 3 and moved["basis"].startswith("exchange")
    later = by(rows, "b3", 1, "81")
    assert later["ant_colony"] == "#21" and later["basis"] == "same cup and ID in b2"
    assert later["cup_colony"] == "#14"


def test_the_first_block_with_a_census_takes_the_layout_sheet(tmp_path):
    # Round 5: the test run comes first and has no tag census; the next block is the round's first census.
    b2 = census(tmp_path, "b2.tsv", [["1", "mixed", "forager", "23", "ok", "", ""]])
    rows = ants.occupants([{"key": "b1", "cup_ids": "", "moves": ""}, {"key": "b2", "cup_ids": b2, "moves": ""}],
                          LAYOUT, tmp_path, {})
    occ = by(rows, "b2", 1, "23")
    assert occ["basis"] == "layout sheet" and occ["ant_colony"] == "#14"


def test_a_gap_after_the_first_census_does_not_bring_back_the_layout_sheet(tmp_path):
    b1 = census(tmp_path, "b1.tsv", [["1", "#14", "nurse", "23", "ok", "", ""]])
    b3 = census(tmp_path, "b3.tsv", [["3", "#14", "nurse", "81", "ok", "", ""]])
    rows = ants.occupants([{"key": "b1", "cup_ids": b1, "moves": ""}, {"key": "b2", "cup_ids": "", "moves": ""},
                           {"key": "b3", "cup_ids": b3, "moves": ""}], LAYOUT, tmp_path, {})
    assert by(rows, "b3", 3, "81")["basis"].startswith("cup's colony")


def test_new_ant_without_match_keeps_the_cups_colony(tmp_path):
    b1 = census(tmp_path, "b1.tsv", [["2", "#14", "nurse", "59", "ok", "", ""]])
    b2 = census(tmp_path, "b2.tsv", [["2", "#14", "nurse", "66", "ok", "", ""]])
    rows = ants.occupants([{"key": "b1", "cup_ids": b1, "moves": ""}, {"key": "b2", "cup_ids": b2, "moves": ""}],
                          LAYOUT, tmp_path, {})
    new = by(rows, "b2", 2, "66")
    assert new["ant_colony"] == "#14" and new["basis"].startswith("cup's colony")


def test_moves_table_gives_colony_and_group_of_the_cup_before(tmp_path):
    before = census(tmp_path, "before.tsv", [["3", "#21", "nurse", "81", "ok", "", ""], ["1", "#14", "nurse", "50", "ok", "", ""]])
    after = census(tmp_path, "after.tsv", [["4", "#21", "nurse", "81", "ok", "", ""], ["2", "#14", "nurse", "30", "ok", "", ""]])
    (tmp_path / "moves.tsv").write_text("colony\ttag_id\tcup_before\tcup_after\n#21\t81\t3\t4\n#14\t50\t1\t\n", encoding="utf-8")
    groups = {"dep": {1: "deprived", 2: "deprived", 3: "deprived", 4: "control"}}
    rows = ants.occupants([{"key": "b", "cup_ids": before, "moves": ""}, {"key": "a", "cup_ids": after, "moves": "moves.tsv"}],
                          LAYOUT, tmp_path, groups)
    moved = by(rows, "a", 4, "81")
    assert moved["cup_before"] == 3 and moved["ant_colony"] == "#21"
    assert moved["groups"] == {"dep": "deprived"}
    stranger = by(rows, "a", 2, "30")
    assert stranger["basis"].startswith("not matched") and stranger["groups"] == {"dep": ants.NOT_KNOWN}


def test_group_stays_with_the_ant_after_the_moves_block(tmp_path):
    before = census(tmp_path, "before.tsv", [["3", "#21", "nurse", "81", "ok", "", ""]])
    after1 = census(tmp_path, "after1.tsv", [["4", "#21", "nurse", "81", "ok", "", ""]])
    after2 = census(tmp_path, "after2.tsv", [["4", "#21", "nurse", "81", "ok", "", ""]])
    (tmp_path / "moves.tsv").write_text("tag_id\tcup_before\tcup_after\n81\t3\t4\n", encoding="utf-8")
    groups = {"dep": {3: "deprived", 4: "control"}}
    blocks = [{"key": "b", "cup_ids": before, "moves": ""}, {"key": "a1", "cup_ids": after1, "moves": "moves.tsv"},
              {"key": "a2", "cup_ids": after2, "moves": ""}]
    rows = ants.occupants(blocks, LAYOUT, tmp_path, groups)
    assert by(rows, "a1", 4, "81")["groups"] == {"dep": "deprived"}
    assert by(rows, "a2", 4, "81")["groups"] == {"dep": "deprived"}


def test_exchange_without_a_readable_tag_is_not_matched(tmp_path):
    b1 = census(tmp_path, "b1.tsv", [["1", "#14", "nurse", "", "ok", "", ""], ["3", "#21", "nurse", "", "ok", "", ""]])
    b2 = census(tmp_path, "b2.tsv", [["1", "#14", "nurse", "", "swapped_out", "", "2026-11-18 19:48:11"], ["1", "#14", "nurse", "", "swapped_in", "2026-11-18 19:48:11", ""],
                                     ["3", "#21", "nurse", "", "swapped_out", "", "2026-11-18 19:48:11"], ["3", "#21", "nurse", "", "swapped_in", "2026-11-18 19:48:11", ""]])
    rows = ants.occupants([{"key": "b1", "cup_ids": b1, "moves": ""}, {"key": "b2", "cup_ids": b2, "moves": ""}],
                          LAYOUT, tmp_path, {"p": {1: "treated", 3: "control"}})
    arrived = [o for o in rows if o["block"] == "b2" and o["status"] == "swapped_in"]
    assert all(o["basis"] == "exchange partner not identified (no readable tag)" for o in arrived)
    assert all(o["cup_before"] is None and o["groups"] == {"p": ants.NOT_KNOWN} for o in arrived)


def test_block_without_census_is_skipped(tmp_path):
    b1 = census(tmp_path, "b1.tsv", [["1", "#14", "nurse", "23", "ok", "", ""]])
    rows = ants.occupants([{"key": "b1", "cup_ids": b1, "moves": ""}, {"key": "b2", "cup_ids": "", "moves": ""}],
                          LAYOUT, tmp_path, {})
    assert [o["block"] for o in rows] == ["b1"]


def test_role_is_carried_with_the_ant(tmp_path):
    layout = {**LAYOUT, 3: {**LAYOUT[3], "role": "forager"}}
    b1 = census(tmp_path, "b1.tsv", [["1", "#14", "nurse", "23", "ok", "", ""], ["3", "#21", "forager", "81", "ok", "", ""]])
    b2 = census(tmp_path, "b2.tsv", [["1", "#14", "nurse", "81", "swapped_in", "2026-11-18 19:48:11", ""],
                                     ["3", "#21", "forager", "81", "swapped_out", "", "2026-11-18 19:48:11"]])
    rows = ants.occupants([{"key": "b1", "cup_ids": b1, "moves": ""}, {"key": "b2", "cup_ids": b2, "moves": ""}],
                          layout, tmp_path, {})
    assert by(rows, "b1", 3, "81")["ant_role"] == "forager"
    moved = by(rows, "b2", 1, "81")
    assert moved["ant_role"] == "forager" and moved["cup_role"] == "nurse"


STAYS = ["cup", "colony", "role", "tag_id", "status", "in_cup_from", "in_cup_until", "note"]


def test_stays_table_gives_each_block_the_stays_that_overlap_it(tmp_path):
    (tmp_path / "stays.tsv").write_text("\n".join(["\t".join(STAYS)] + ["\t".join(r) for r in [
        ["1", "#14", "nurse", "54", "dead", "2026-11-05 02:53:04", "2026-11-12 13:36:02", "died"],
        ["1", "#14", "nurse", "3", "ok_new", "2026-11-12 15:43:04", "", "new ant"],
        ["2", "#23", "forager", "42", "ok_replacement", "2026-11-05 16:45:46", "", ""],
        ["3", "#21", "nurse", "38", "escaped", "2026-11-05 02:53:04", "2026-11-07 13:52:05", ""]]]) + "\n", encoding="utf-8")
    blocks = [{"key": "a", "cup_ids": "stays.tsv", "moves": "", "t0": "2026-11-12 00:05:15.079", "t1": "2026-11-12 14:48:24.123"},
              {"key": "b", "cup_ids": "stays.tsv", "moves": "", "t0": "2026-11-12 15:43:04.007", "t1": "2026-11-12 21:00:02.732"}]
    rows = ants.occupants(blocks, LAYOUT, tmp_path, {}, census="stays")
    assert sorted((o["block"], o["cup"], o["tag_id"]) for o in rows) == [
        ("a", 1, "54"), ("a", 2, "42"), ("b", 1, "3"), ("b", 2, "42")]
    new = by(rows, "b", 1, "3")
    assert new["ant_colony"] == "#14" and new["ant_role"] == "nurse" and new["basis"] == "ant table"
    other = by(rows, "a", 2, "42")
    assert other["ant_colony"] == "#23" and other["cup_colony"] == "#14" and other["note"] == ""


def test_round_one_history_workbook_through_occupants(tmp_path):
    from test_records import history_rows, write_xlsx
    write_xlsx(tmp_path / "h.xlsx", history_rows(), "by cup")
    blocks = [{"key": "early", "cup_ids": "h.xlsx", "moves": "", "t0": "2026-10-26 23:33:47.192", "t1": "2026-10-27 09:12:00.008"},
              {"key": "late", "cup_ids": "h.xlsx", "moves": "", "t0": "2026-10-28 10:40:01.263", "t1": "2026-10-29 08:58:57.087"}]
    rows = ants.occupants(blocks, LAYOUT, tmp_path, {}, census="stays", year="2026")
    assert sorted((o["block"], o["cup"], o["tag_id"], o["status"]) for o in rows) == [
        ("early", 1, "38", "resident"), ("early", 2, "39", "escaped_in"), ("late", 1, "27", "resident")]
    assert by(rows, "late", 1, "27")["ant_role"] == "forager" and by(rows, "late", 1, "27")["basis"] == "cup history"


def test_overlap_has_open_ends_and_refuses_text_it_cannot_read():
    assert ants.overlaps({"in_cup_from": "", "in_cup_until": ""}, "2026-11-12 00:00", "2026-11-12 01:00")
    assert not ants.overlaps({"in_cup_until": "2026-11-12 00:00:00"}, "2026-11-12 00:00:00.500", None)
    with pytest.raises(ants.RecordError, match="bad time"):
        ants.overlaps({"in_cup_from": "11-12 10:56", "in_cup_until": ""}, "2026-11-12 00:00", "2026-11-12 01:00")

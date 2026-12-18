"""Tests for count_samples.py: which ants each analysis used, as rows of the catalog's sample tables."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import count_samples as C  # noqa: E402
import samples  # noqa: E402


def occ(rid, block, cup, tag, status="ok"):
    return {"round": rid, "block": block, "cup": cup, "tag_id": tag, "status": status}


def page_data():
    """A small census: round 2 and its airflow set 2p, round 3 with an exchange of two ants, round 4."""
    occupants = [occ("2", "20261111_b01", 1, "54"), occ("2p", "20261112_b02", 1, "3", "ok_new"),
                 occ("3", "20261118_b01", 12, "23", "swapped_out"), occ("3", "20261118_b01", 12, "81", "swapped_in"),
                 occ("3", "20261118_b01", 21, "81", "swapped_out"), occ("3", "20261118_b01", 21, "23", "swapped_in"),
                 occ("3", "20261119_b01", 5, "29"), occ("4", "20261124_b01", 5, "29")]
    blocks = [{"round": "2", "key": "20261111_b01", "facts": {"frame0": "2026-11-11 09:53:37.022"}},
              {"round": "2p", "key": "20261112_b01", "facts": {"frame0": "2026-11-12 00:05:15.079"}},
              {"round": "2p", "key": "20261112_b02", "facts": {"frame0": "2026-11-12 15:43:04.007"}}]
    rounds = [{"round": "2", "groupings": {}},
              {"round": "3", "groupings": {"perturbation 1": {"treated": {"cups": [12, 21]}, "control": {"cups": [5]}}}},
              {"round": "4", "groupings": {"sleep deprivation": {"deprived": {"cups": [12]}, "control": {"cups": [5, 21]}}}}]
    return {"occupants": occupants, "blocks": blocks, "rounds": rounds}


@pytest.mark.parametrize("text, want", [
    ("cup 12 ID 81", (12, "81", None, False)),
    ("cup 1 ID 34 (20261124)", (1, "34", "20261124", False)),
    ("new cup 12 ID 50", (12, "50", None, True)),
    ("new: cup 11 ID 30", (11, "30", None, True)),
    ("12:23", (12, "23", None, False)),
])
def test_ant_names_of_the_analyses_are_read(text, want):
    assert C.parse_ant(text) == want


def test_a_name_that_is_not_an_ant_stops_the_count():
    with pytest.raises(ValueError, match="ant name"):
        C.parse_ant("ID 81")


def test_round_2_and_its_airflow_set_name_an_ant_alike():
    census = C.Census(page_data())
    assert census.individual("2", 1, "54") == census.individual("2p", 1, "54") == "2/cup 1 ID 54"


def test_an_exchanged_round_3_ant_keeps_the_cup_it_came_from():
    census = C.Census(page_data())
    assert census.individual("3", 12, "81") == census.individual("3", 21, "81") == "3/cup 21 ID 81"
    assert census.individual("3", 12, "23") == "3/cup 12 ID 23"


def test_a_round_4_ant_is_the_round_3_ant_of_its_cup_before_the_tubes():
    census = C.Census(page_data())
    assert census.individual("4", 5, "29") == "3/cup 5 ID 29"
    assert census.individual("4", 12, "81") == "3/cup 21 ID 81"      # in cup 12 since the exchange
    assert census.individual("4", 7, "31") == "4/cup 7 ID 31"        # not in round 3: a new ant of round 4
    assert census.individual("4", 12, "50", new=True) == "4/new cup 12 ID 50"


def test_an_ant_without_a_tag_is_named_by_its_cup():
    assert C.Census(page_data()).individual("2", 3, "") == "2/cup 3 (no tag)"


def test_the_group_is_the_round_grouping_of_the_cup():
    census = C.Census(page_data())
    assert census.group("3", 21) == "treated" and census.group("4", 5) == "control"
    assert census.group("2", 1) == ""
    assert census.group("4", 12, new=True) == "seen only after the tubes"
    with pytest.raises(ValueError, match="no group"):
        census.group("3", 40)


def test_an_hour_of_round_2_or_its_airflow_set_by_its_middle():
    census = C.Census(page_data())
    assert census.round_of_hour("2026-11-11 23:00") == "2"
    assert census.round_of_hour("2026-11-12 00:00") == "2p"      # 4 min of round 2, 55 min of 2p
    assert census.round_of_hour("2026-11-13 05:00") == "2p"


def test_without_a_2p_block_an_hour_cannot_be_placed():
    data = page_data()
    data["blocks"] = [b for b in data["blocks"] if b["round"] != "2p"]
    with pytest.raises(ValueError, match="2p"):
        C.Census(data).round_of_hour("2026-11-12 00:00")


def tsv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(["\t".join(header)] + ["\t".join(r) for r in rows]) + "\n", encoding="utf-8")


def test_a_rest_series_view_the_count_does_not_know_stops_it(tmp_path):
    rec = tmp_path / "_records"
    tsv(rec / "rest_series_20261127" / "series_ants.tsv", ["round", "ant", "cup", "tag_id", "hours_used"],
        [["round3_4", "cup 1 ID 5", "1", "5", "8"], ["round5", "cup 1 ID 5", "1", "5", "8"]])
    tsv(rec / "rest_series_20261127" / "series_round2_hourly.tsv", ["ant", "hour", "use"], [])
    tsv(rec / "round4_20261124" / "aruco" / "before_after_20261125_b01_ants.tsv", ["tag_id", "cup_before", "cup_after"], [])
    with pytest.raises(ValueError, match="unknown view 'round5'"):
        C.read_rest_series(rec, C.Census(page_data()))


def test_a_summary_round_the_count_does_not_know_stops_it():
    with pytest.raises(ValueError, match="unknown round or manipulation 'R6'"):
        C._ant_hit(C.SUMMARY_MANIPS, "R6", "cup 1 ID 5")


def test_hits_become_rows_with_group_and_individual():
    census = C.Census(page_data())
    hits = [C.Hit("4", "cup 5 ID 29 (20261124)", 5, "29"), C.Hit("4", "cup 9 ID 29 (20261125)", 9, "29", cup_before=5),
            C.Hit("4", "cup 5 ID 29 (20261124)", 5, "29")]
    rows = C.rows_of("S1", hits, census)
    assert rows == [["S1", "4", "control", "cup 5 ID 29 (20261124)", "3/cup 5 ID 29"],
                    ["S1", "4", "control", "cup 9 ID 29 (20261125)", "3/cup 5 ID 29"]]


def test_one_ant_name_for_two_individuals_stops_the_count():
    census = C.Census(page_data())
    hits = [C.Hit("2", "cup 1", 1, "54"), C.Hit("2", "cup 1", 1, "3")]
    with pytest.raises(ValueError, match="two ants"):
        C.rows_of("S1", hits, census)


def test_rest_series_round_4_rows_after_the_tubes_are_found_by_colony_and_tag():
    matched = {(9, "29"): 5}
    assert C.tube_hit("cup 9 ID 29 (20261125)", 9, "29", matched) == C.Hit("4", "cup 9 ID 29 (20261125)", 9, "29", 5)
    assert C.tube_hit("cup 11 ID 30 (20261125)", 11, "30", matched).new
    assert C.tube_hit("cup 5 ID 29 (20261124)", 5, "29", matched) == C.Hit("4", "cup 5 ID 29 (20261124)", 5, "29")


def test_the_written_tables_are_read_by_the_catalog(tmp_path):
    records = tmp_path / "_records"
    (records / "an_x").mkdir(parents=True)
    (records / "an_x" / "ants.tsv").write_text("x\n", encoding="utf-8")
    spec = C.Analysis("S1", "Rest per hour", "2026-11-27", "an_x", ["an_x/ants.tsv"], "a used hour",
                      "an_x/README.md: Measures", lambda rec, census: [])
    C.write_tables(tmp_path / "out", [spec], [["S1", "2", "", "cup 1 ID 54", "2/cup 1 ID 54"]])
    out = samples.load_samples(tmp_path / "out", records, ["2"], {"2"})
    assert out["analyses"][0]["rounds"] == [{"round": "2", "n": 1, "groups": []}]

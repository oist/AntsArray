"""Tests for samples.py: how many ants each analysis used, per round and group, for the page."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import samples as S  # noqa: E402
from records import RecordError  # noqa: E402

ROUNDS = ["1", "2", "2p", "3", "4"]


def tsv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(["\t".join(header)] + ["\t".join(r) for r in rows]) + "\n", encoding="utf-8")


def analysis(aid, tables="an_x/ants.tsv", made="2026-12-11", folder="an_x"):
    return [aid, f"Analysis {aid}", made, folder, tables, "an ant with a used hour", "an_x/README.md"]


def records_with(tmp_path, analyses, ants, files=("an_x/ants.tsv", "an_x/README.md")):
    """A records folder with the files the tables name, and the two catalog tables."""
    records = tmp_path / "_records"
    for f in files:
        (records / f).parent.mkdir(parents=True, exist_ok=True)
        (records / f).write_text("x\n", encoding="utf-8")
    catalog = records / "catalog"
    if analyses is not None:
        tsv(catalog / "samples.tsv", S.ANALYSIS_COLUMNS, analyses)
    if ants is not None:
        tsv(catalog / "sample_ants.tsv", S.ANT_COLUMNS, ants)
    return catalog, records


def load(tmp_path, analyses, ants, kept=None, **kw):
    catalog, records = records_with(tmp_path, analyses, ants, **kw)
    return S.load_samples(catalog, records, ROUNDS, kept or set(ROUNDS))


def test_without_the_tables_there_are_no_samples(tmp_path):
    assert load(tmp_path, None, None) == S.EMPTY


@pytest.mark.parametrize("which", ["analyses", "ants"])
def test_one_table_without_the_other_stops_the_build(tmp_path, which):
    a = [analysis("A1")] if which == "analyses" else None
    n = [["A1", "2", "", "cup 1 ID 5", "2/cup 1 ID 5"]] if which == "ants" else None
    with pytest.raises(RecordError, match="together"):
        load(tmp_path, a, n)


def test_an_analysis_counts_its_ants_per_round_and_group(tmp_path):
    ants = [["A1", "2", "nurse", "cup 1 ID 5", "2/cup 1 ID 5"],
            ["A1", "2", "forager", "cup 2 ID 6", "2/cup 2 ID 6"],
            ["A1", "2", "nurse", "cup 3 ID 7", "2/cup 3 ID 7"],
            ["A1", "3", "", "cup 1 ID 9", "3/cup 1 ID 9"]]
    out = load(tmp_path, [analysis("A1")], ants)
    a = out["analyses"][0]
    assert [r["round"] for r in a["rounds"]] == ["2", "3"]
    assert a["rounds"][0] == {"round": "2", "n": 3, "groups": [["nurse", 2], ["forager", 1]]}
    assert a["rounds"][1] == {"round": "3", "n": 1, "groups": []}
    assert a["tables"] == ["an_x/ants.tsv"]


def test_an_ant_named_twice_in_one_analysis_is_one_ant(tmp_path):
    # round 4 of the rest series: one row per cup and block, the same ant in two cups
    ants = [["A1", "4", "deprived", "cup 3 in 20261124_b01", "3/cup 3 ID 34"],
            ["A1", "4", "deprived", "cup 8 in 20261125_b01", "3/cup 3 ID 34"]]
    out = load(tmp_path, [analysis("A1")], ants)
    assert out["analyses"][0]["rounds"][0] == {"round": "4", "n": 1, "groups": [["deprived", 1]]}


def test_an_ant_in_two_groups_of_one_analysis_stops_the_build(tmp_path):
    ants = [["A1", "4", "deprived", "cup 3", "3/cup 3 ID 34"],
            ["A1", "4", "control", "cup 8", "3/cup 3 ID 34"]]
    with pytest.raises(RecordError, match="two groups"):
        load(tmp_path, [analysis("A1")], ants)


def test_a_round_counts_each_ant_once_over_its_analyses(tmp_path):
    ants = [["A1", "2", "", "cup 1 ID 5", "2/cup 1 ID 5"],
            ["A1", "2", "", "cup 2 ID 6", "2/cup 2 ID 6"],
            ["A2", "2", "", "cup 1", "2/cup 1 ID 5"],
            ["A2", "2", "", "cup 4", "2/cup 4 ID 8"]]
    out = load(tmp_path, [analysis("A1"), analysis("A2")], ants)
    assert out["rounds"]["2"]["n"] == 3
    assert out["total"] == {"ants": 3, "round_sum": 3}


def test_ants_of_an_earlier_round_are_counted_once_in_the_total(tmp_path):
    # the airflow set (2p) reuses the round-2 ants; one ant of 2p is new
    ants = [["A1", "2", "", "cup 1 ID 5", "2/cup 1 ID 5"],
            ["A1", "2", "", "cup 2 ID 6", "2/cup 2 ID 6"],
            ["A1", "2p", "", "cup 1 ID 5", "2/cup 1 ID 5"],
            ["A1", "2p", "", "cup 3 ID 7", "2p/cup 3 ID 7"]]
    out = load(tmp_path, [analysis("A1")], ants)
    assert out["rounds"]["2p"] == {"n": 2, "also_in": [["2", 1]]}
    assert out["rounds"]["2"] == {"n": 2, "also_in": []}
    assert out["total"] == {"ants": 3, "round_sum": 4}


def test_rounds_come_in_the_order_of_the_rounds_table(tmp_path):
    ants = [["A1", "3", "", "a", "3/a"], ["A1", "1", "", "b", "1/b"], ["A1", "2p", "", "c", "2p/c"]]
    out = load(tmp_path, [analysis("A1")], ants)
    assert [r["round"] for r in out["analyses"][0]["rounds"]] == ["1", "2p", "3"]
    assert list(out["rounds"]) == ["1", "2p", "3"]


def test_a_page_of_some_rounds_counts_only_their_ants(tmp_path):
    ants = [["A1", "2", "", "a", "2/a"], ["A1", "3", "", "b", "3/b"], ["A2", "3", "", "c", "3/c"]]
    out = load(tmp_path, [analysis("A1"), analysis("A2")], ants, kept={"2"})
    assert [a["id"] for a in out["analyses"]] == ["A1"]
    assert out["analyses"][0]["rounds"] == [{"round": "2", "n": 1, "groups": []}]
    assert list(out["rounds"]) == ["2"]
    assert out["total"] == {"ants": 1, "round_sum": 1}


@pytest.mark.parametrize("ants, error", [
    ([["A9", "2", "", "a", "2/a"]], "unknown analysis"),
    ([["A1", "7", "", "a", "7/a"]], "unknown round"),
    ([["A1", "2", "", "", "2/a"]], "ant"),
    ([["A1", "2", "", "a", ""]], "individual"),
    ([["A1", "2", "", "a", "2/a"], ["A1", "2", "", "a", "2/b"]], "twice"),
])
def test_bad_ant_rows_stop_the_build(tmp_path, ants, error):
    with pytest.raises(RecordError, match=error):
        load(tmp_path, [analysis("A1")], ants)


def test_an_analysis_without_ants_stops_the_build(tmp_path):
    with pytest.raises(RecordError, match="no ants"):
        load(tmp_path, [analysis("A1"), analysis("A2")], [["A1", "2", "", "a", "2/a"]])


def test_duplicate_analysis_ids_stop_the_build(tmp_path):
    with pytest.raises(RecordError, match="duplicate"):
        load(tmp_path, [analysis("A1"), analysis("A1")], [["A1", "2", "", "a", "2/a"]])


def test_a_bad_date_stops_the_build(tmp_path):
    with pytest.raises(RecordError, match="made"):
        load(tmp_path, [analysis("A1", made="12-11")], [["A1", "2", "", "a", "2/a"]])


@pytest.mark.parametrize("field, value", [("tables", "an_x/missing.tsv"), ("tables", "an_x/ANTS.tsv"),
                                          ("folder", "an_y")])
def test_a_table_or_folder_that_is_not_there_stops_the_build(tmp_path, field, value):
    kw = {"tables": value} if field == "tables" else {"folder": value}
    with pytest.raises(RecordError, match="not found"):
        load(tmp_path, [analysis("A1", **kw)], [["A1", "2", "", "a", "2/a"]])


def test_several_tables_of_one_analysis(tmp_path):
    out = load(tmp_path, [analysis("A1", tables="an_x/ants.tsv;an_x/README.md")], [["A1", "2", "", "a", "2/a"]])
    assert out["analyses"][0]["tables"] == ["an_x/ants.tsv", "an_x/README.md"]

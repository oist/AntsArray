"""Tests of tagsec_rounds.py: rest per window and 10-min bins from the per-second tag positions."""
import datetime as dt

import numpy as np
import pytest

import tagsec_rounds as T

START = dt.datetime(2026, 10, 1, 1, 0, 0)        # one hour after the reference time of the files
SEC0 = 3600
IDS = ["cup", "colony", "role", "tag_id", "status", "in_cup_from", "in_cup_until"]


def at(minutes):
    return START + dt.timedelta(minutes=minutes)


def one_hour(still_min=30, walk_min=15):
    """An ant still for a while, then walking 5 mm every second, then with its tag unread to the end of the hour."""
    xy = np.full((3600, 2), np.nan)
    xy[:still_min * 60] = (3.0, 4.0)
    walk = np.arange(walk_min * 60)
    xy[still_min * 60:(still_min + walk_min) * 60] = np.c_[3.0 + 5 * (walk % 2), np.full(len(walk), 4.0)]
    return xy


def save_block(records, label, cups_xy, tags, folder="raw", status=None):
    """tagsec_<label>.npz with the given cups (the others unread) and ids_<label>.tsv."""
    (records / folder).mkdir(parents=True, exist_ok=True)
    cups = np.array(sorted(tags))
    xy = np.full((len(cups), 3600, 2), np.nan, np.float16)
    for cup, track in cups_xy.items():
        xy[list(cups).index(cup)] = track
    np.savez(records / folder / f"tagsec_{label}.npz", cups=cups, ref="2026-10-01 00:00:00", sec0=SEC0, xy=xy)
    rows = [[str(cup), "#1", "nurse", str(tag), (status or {}).get(cup, "ok"), "", ""] for cup, tag in sorted(tags.items())]
    (records / folder / f"ids_{label}.tsv").write_text(
        "\n".join("\t".join(row) for row in [IDS] + rows) + "\n", encoding="utf-8")


def config(**changed):
    windows = [T.Window("day, active", "20261001/block01", at(0), at(60), "light", "active"),
               T.Window("night, rest", "20261002/block01", at(0), at(60), "dark", "rest")]
    return {**dict(folder="raw", wells="raw/wells.json", group="all ants", cut_offs=None, moves=None, before=(),
                   min_read=0.5, windows=windows), **changed}


def test_rest_is_the_time_the_tag_is_seen_and_still_per_hour_of_the_window():
    found = T.measures(one_hour(), SEC0, at(0), at(60))

    assert found["rest_min_h"] == pytest.approx(30, abs=0.1)
    assert found["read"] == pytest.approx(0.75)
    assert found["moving_s"] == pytest.approx(15 * 60, abs=2)


def test_a_window_that_sticks_out_of_the_file_is_not_measured():
    assert T.measures(one_hour(), SEC0, at(30), at(90)) is None
    assert T.measures(one_hour(), SEC0, at(-10), at(30)) is None


def test_ten_minute_bins_carry_their_clock_time_the_time_moving_and_the_share_read():
    found = T.bins(one_hour(), SEC0, at(0), at(60))

    assert [b["start"] for b in found] == [at(10 * k) for k in range(6)]
    assert [round(b["moving"]) for b in found] == [0, 0, 0, 60, 30, 0]
    assert [round(b["read"], 2) for b in found] == [1, 1, 1, 1, 0.5, 0]


def test_only_cups_with_one_sure_tag_are_taken(tmp_path):
    save_block(tmp_path, "20261001_b01", {}, {1: 11, 2: 12, 3: 13}, status={2: "check_no_id"})
    path = tmp_path / "raw" / "ids_20261001_b01.tsv"
    path.write_text(path.read_text(encoding="utf-8") + "3\t#1\tnurse\t99\tswapped_in\t\t\n", encoding="utf-8")

    assert T.ok_tags(path) == {1: 11}


def test_an_ant_is_followed_only_while_its_cup_keeps_the_same_tag(tmp_path):
    save_block(tmp_path, "20261001_b01", {}, {1: 11, 2: 12, 3: 13})
    save_block(tmp_path, "20261002_b01", {}, {1: 11, 2: 77, 3: 13}, status={3: "check_ends"})

    found = T.ants(config(), tmp_path)

    assert found == [dict(key=1, tag=11, cups={"20261001/block01": 1, "20261002/block01": 1})]


def test_a_tag_id_the_round_reads_from_empty_spots_is_not_taken(tmp_path):
    for label in ("20261001_b01", "20261002_b01"):
        save_block(tmp_path, label, {}, {1: 11, 2: 21})

    assert [ant["key"] for ant in T.ants(config(avoid_tags=(21,)), tmp_path)] == [1]


def test_ants_that_change_cups_are_followed_through_the_table_of_their_moves(tmp_path):
    save_block(tmp_path, "20261001_b01", {}, {1: 11, 2: 12, 3: 13})
    save_block(tmp_path, "20261002_b01", {}, {1: 12, 2: 11, 3: 13})
    (tmp_path / "moves.tsv").write_text(
        "tag_id\tcup_before\tcup_after\tuse\n11\t1\t2\t1\n12\t2\t1\t1\n13\t3\t3\t0\n", encoding="utf-8")

    found = T.ants(config(moves="moves.tsv", before=("20261001/block01",)), tmp_path)

    assert found == [dict(key=1, tag=11, cups={"20261001/block01": 1, "20261002/block01": 2}),
                     dict(key=2, tag=12, cups={"20261001/block01": 2, "20261002/block01": 1})]


def test_the_tables_hold_the_ants_that_are_read_and_alive_in_every_window(tmp_path):
    tags = {1: 11, 2: 12, 3: 13, 4: 14}
    unread = one_hour(still_min=10, walk_min=5)                      # read in a quarter of the hour
    for label in ("20261001_b01", "20261002_b01"):
        save_block(tmp_path, label, {1: one_hour(), 2: one_hour(40, 10), 3: unread, 4: one_hour()}, tags)
    (tmp_path / "cuts.tsv").write_text(
        "round\tcup\tleft_out_after\nview\t4\t2026-10-01 01:20\nview\t1\t\nother\t1\t2026-10-01 01:00\n", encoding="utf-8")

    found = T.tables(config(cut_offs=("series", "cuts.tsv", "view")), tmp_path, None)

    assert sorted(found["ants"]) == [1, 2]
    assert found["left_out"] == {"tag read in less than 50 % of a window": 1, "dead or tag lost before the last window ends": 1}
    assert len(found["rest_rows"]) == 4 and {row["group"] for row in found["rest_rows"]} == {"all ants"}
    first = found["rest_rows"][0]
    assert (first["cup"], first["tag"], first["window"]) == ("1", "11", "day, active")
    assert float(first["rest_min_h"]) == pytest.approx(30, abs=0.1)
    assert len(found["bin_rows"]) == 2 * 2 * 6
    assert found["bin_rows"][3] == dict(cup="1", tag="11", bin_start="2026-10-01 01:30", moving_min_h="59.9",
                                        tag_read_share="1.000")


def test_an_ant_whose_cup_is_not_in_the_per_second_file_is_left_out_not_an_error(tmp_path):
    for label in ("20261001_b01", "20261002_b01"):
        save_block(tmp_path, label, {1: one_hour(), 2: one_hour()}, {1: 11, 2: 12})
    path = tmp_path / "raw" / "ids_20261001_b01.tsv"
    path.write_text(path.read_text(encoding="utf-8") + "9\t#1\tnurse\t19\tok\t\t\n", encoding="utf-8")
    other = tmp_path / "raw" / "ids_20261002_b01.tsv"
    other.write_text(other.read_text(encoding="utf-8") + "9\t#1\tnurse\t19\tok\t\t\n", encoding="utf-8")

    found = T.tables(config(), tmp_path, None)

    assert sorted(found["ants"]) == [1, 2] and found["left_out"] == {"its cup is not in the per-second file": 1}


def test_a_cut_off_table_that_names_no_cup_is_an_error(tmp_path):
    (tmp_path / "cuts.tsv").write_text("round\tant\tflag\tstop_s\nround5\tthe ant\tdead\t7200\n", encoding="utf-8")

    with pytest.raises(ValueError, match="does not name an ant"):
        T.cut_offs(config(cut_offs=("summary", "cuts.tsv", "round5")), tmp_path)


def test_the_groups_of_the_catalog_name_the_ants(tmp_path):
    tags = {1: 11, 2: 12}
    for label in ("20261001_b01", "20261002_b01"):
        save_block(tmp_path, label, {1: one_hour(), 2: one_hour()}, tags)

    found = T.tables(config(group="perturbation"), tmp_path, {"treated": {1}, "control": {2, 3}})

    assert {(row["cup"], row["group"]) for row in found["rest_rows"]} == {("1", "treated"), ("2", "control")}


def test_cut_offs_of_the_summary_are_read_from_seconds(tmp_path):
    (tmp_path / "cuts.tsv").write_text(
        "round\tant\tflag\tstop_s\nround5\tcup 7 ID 3\tdead\t7200\nround5\tcup 8 ID 4\t\t\n", encoding="utf-8")

    found = T.cut_offs(config(cut_offs=("summary", "cuts.tsv", "round5")), tmp_path)

    assert found == {7: dt.datetime(2026, 10, 1, 2, 0, 0)}


@pytest.mark.parametrize("round_id", sorted(T.ROUNDS))
def test_every_round_names_windows_that_can_be_cut(round_id):
    for window in T.ROUNDS[round_id]["windows"]:
        assert window.start < window.end and window.wanted in ("active", "rest") and window.light in ("light", "dark")
        assert window.kind.endswith(window.wanted)
        assert window.start.strftime("%Y%m%d") >= window.block[:8]

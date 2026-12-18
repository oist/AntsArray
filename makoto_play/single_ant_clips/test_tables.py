"""Tests of clip_table.py and pick_clips.py."""
import datetime as dt
from pathlib import Path

import pytest

import clip_table
import pick_clips

HEAD = "\t".join(clip_table.COLUMNS)
GOOD = ["r6_one_cup07_day", "6", "20260101/block01", "7", "12;34", "two ants", "day, active", "light",
        "2026-01-01 10:10:00", "30", "r/wells.json", "nearest to the median", "r/README.md"]


def page(**facts):
    base = {"frame0": "2026-01-01 10:00:00.500", "ms_per_frame": 41.687, "frames": [100000],
            "missed_frames": 0, "lost_pulses": {}}
    return {"blocks": [{"block": "20260101/block01", "hmats": "r/H.npz", "facts": {**base, **facts}},
                       {"block": "20251201/block01", "hmats": "", "facts": {}}]}


def table(tmp_path, *rows):
    path = tmp_path / "clips.tsv"
    path.write_text("\n".join([HEAD] + ["\t".join(row) for row in rows]) + "\n", encoding="utf-8")
    return path


def changed(**values):
    return [values.get(name, value) for name, value in zip(clip_table.COLUMNS, GOOD)]


# ---------------------------------------------------------------- clip_table


def test_a_block_of_the_page_gives_its_folder_start_and_frame_time():
    block = clip_table.blocks_of(page(), "Z:/root")["20260101/block01"]

    assert block.folder == Path("Z:/root/20260101/block01")
    assert block.frame0 == dt.datetime(2026, 1, 1, 10, 0, 0, 500000)
    assert (block.ms_per_frame, block.frames, block.hmats, block.problem) == (41.687, 100000, "r/H.npz", "")


def test_the_frame_of_a_time_uses_the_measured_frame_time_not_24_per_second():
    block = clip_table.blocks_of(page(), "Z:/root")["20260101/block01"]

    frame = clip_table.frame_at(block, dt.datetime(2026, 1, 1, 11, 0, 0))

    assert frame == round(3599500 / 41.687) and frame != round(3599.5 * 24)
    assert abs(clip_table.time_of(block, frame) - dt.datetime(2026, 1, 1, 11, 0, 0)) < dt.timedelta(milliseconds=21)


def test_a_clip_row_is_read_with_its_numbers_and_times(tmp_path):
    clip, = clip_table.read_clips(table(tmp_path, GOOD))

    assert (clip.id, clip.cup, clip.tags, clip.seconds) == ("r6_one_cup07_day", 7, (12, 34), 30.0)
    assert clip.start == dt.datetime(2026, 1, 1, 10, 10, 0)


def test_a_cup_whose_tags_are_not_known_has_no_tags(tmp_path):
    clip, = clip_table.read_clips(table(tmp_path, changed(tags="")))

    assert clip.tags == ()


@pytest.mark.parametrize("values, message", [
    (dict(id="has space"), "id"),
    (dict(cup="seven"), "cup"),
    (dict(tags="12;x"), "tags"),
    (dict(light="dusk"), "light"),
    (dict(start="2026-01-01 10:10"), "start"),
    (dict(seconds="0"), "seconds"),
    (dict(seconds="5000"), "seconds"),
    (dict(wells=""), "wells"),
])
def test_a_wrong_value_names_the_row_and_the_column(tmp_path, values, message):
    with pytest.raises(ValueError, match=f"row 2.*{message}"):
        clip_table.read_clips(table(tmp_path, changed(**values)))


def test_two_clips_cannot_share_an_id(tmp_path):
    with pytest.raises(ValueError, match="twice"):
        clip_table.read_clips(table(tmp_path, GOOD, GOOD))


def test_a_table_without_a_column_is_refused(tmp_path):
    path = tmp_path / "clips.tsv"
    path.write_text("id\tround\n", encoding="utf-8")

    with pytest.raises(ValueError, match="columns"):
        clip_table.read_clips(path)


def test_rows_written_are_read_back_the_same(tmp_path):
    path = tmp_path / "out" / "clips.tsv"

    clip_table.write_clips(path, [dict(zip(clip_table.COLUMNS, GOOD))])

    assert clip_table.read_clips(path)[0].why == "nearest to the median"
    assert b"\r" not in path.read_bytes()


def test_a_cell_with_a_tab_is_not_written(tmp_path):
    with pytest.raises(ValueError, match="tab"):
        clip_table.write_clips(tmp_path / "clips.tsv", [dict(zip(clip_table.COLUMNS, changed(why="a\tb")))])


def test_a_clip_is_placed_on_the_frames_of_its_block(tmp_path):
    clip, = clip_table.read_clips(table(tmp_path, GOOD))

    block, first, count = clip_table.placed(clip, clip_table.blocks_of(page(), "Z:/root"))

    assert block.name == "20260101/block01"
    assert first == round(599500 / 41.687) and count == round(30000 / 41.687)


@pytest.mark.parametrize("values, facts, message", [
    (dict(block="20990101/block01"), {}, "not a block"),
    (dict(start="2026-01-01 09:00:00"), {}, "outside"),
    (dict(start="2026-01-01 11:09:30"), {}, "outside"),
    ({}, dict(missed_frames=3), "missed"),
    ({}, dict(lost_pulses={"cam08": 19}), "missed"),
    (dict(block="20251201/block01"), {}, "no start time"),
])
def test_a_clip_that_cannot_be_placed_says_why(tmp_path, values, facts, message):
    clip, = clip_table.read_clips(table(tmp_path, changed(**values)))

    with pytest.raises(ValueError, match=message):
        clip_table.placed(clip, clip_table.blocks_of(page(**facts), "Z:/root"))


def test_a_block_with_missed_frames_can_be_cut_before_the_first_missed_frame(tmp_path):
    folder = tmp_path / "root" / "20260101" / "block01"
    folder.mkdir(parents=True)
    (folder / "FRAME_DROPS.json").write_text('{"drops": [{"file_frame": 60000}, {"file_frame": 50000}]}', encoding="utf-8")
    blocks = clip_table.blocks_of(page(lost_pulses={"cam03": 2}), tmp_path / "root")
    early, = clip_table.read_clips(table(tmp_path, GOOD))
    late, = clip_table.read_clips(table(tmp_path, changed(start="2026-01-01 10:40:00")))

    assert clip_table.usable_frames(blocks["20260101/block01"]) == 50000
    (folder / "FRAME_DROPS.json").write_text('{"drops": [{"file_frame": -5}]}', encoding="utf-8")
    assert clip_table.usable_frames(blocks["20260101/block01"]) == 0
    (folder / "FRAME_DROPS.json").write_text('{"drops": []}', encoding="utf-8")
    assert clip_table.usable_frames(blocks["20260101/block01"]) == 0
    (folder / "FRAME_DROPS.json").write_text('{"drops": [{"file_frame": 60000}, {"file_frame": 50000}]}', encoding="utf-8")
    assert clip_table.placed(early, blocks)[1] == round(599500 / 41.687)
    with pytest.raises(ValueError, match="missed.*only the time before 2026-01-01 10:34:4"):
        clip_table.placed(late, blocks)


# ---------------------------------------------------------------- pick_clips


def rest_rows(values, group="one ant"):
    """values: {(cup, tag): [rest in window 1, rest in window 2]} or with a group per ant."""
    rows = []
    for (cup, tag), rests in values.items():
        label = group
        if isinstance(rests, tuple):
            rests, label = rests
        for number, rest in enumerate(rests, 1):
            rows.append(dict(cup=str(cup), tag=str(tag), group=label, window=f"w{number}", rest_min_h=str(rest)))
    return rows


def test_the_distance_of_a_cup_is_how_far_its_ants_rest_from_the_median_of_the_group():
    rows = rest_rows({(1, 11): [10, 30], (2, 12): [20, 30], (3, 13): [30, 40], (4, 14): [40, 50], (5, 15): [50, 60]})

    found = pick_clips.distances(rows, "one ant", per_cup=1)

    assert min(found, key=found.get) == 3
    assert found[3] == 0
    assert found[1] == pytest.approx((20 / 20 + 10 / 20) / 2)


def test_an_ant_that_left_the_group_in_any_window_is_not_a_candidate():
    rows = rest_rows({(1, 11): [10, 30], (2, 12): [20, 30], (3, 13): ([30, 40], "left out"), (4, 14): [40, 50]})
    rows[1]["group"] = "lost its partner"

    found = pick_clips.distances(rows, "one ant", per_cup=1)

    assert sorted(found) == [2, 4]


def test_a_cup_of_two_counts_only_when_both_ants_are_candidates():
    rows = rest_rows({(1, 11): [10, 30], (1, 12): [20, 30], (2, 13): [30, 40], (2, 14): ([40, 50], "left out"),
                      (3, 15): [35, 45], (3, 16): [25, 35]}, group="two living ants")

    found = pick_clips.distances(rows, "two living ants", per_cup=2)

    assert sorted(found) == [1, 3]


def test_no_candidate_in_a_group_is_an_error():
    with pytest.raises(ValueError, match="no cup"):
        pick_clips.distances(rest_rows({(1, 11): [10, 30]}), "two living ants", per_cup=2)


def test_the_representative_is_the_nearest_cup():
    cup, note = pick_clips.representative({4: 0.50, 9: 0.20, 2: 0.90}, one_camera={4})

    assert cup == 9 and "rank 1 of 3" in note


def test_a_cup_one_camera_sees_whole_wins_when_it_is_nearly_as_near():
    cup, note = pick_clips.representative({4: 0.21, 9: 0.20, 2: 0.90}, one_camera={4})

    assert cup == 4 and "rank 2 of 3" in note and "one camera" in note


def bins(*values):
    start = dt.datetime(2026, 1, 1, 6, 0)
    return [dict(start=start + dt.timedelta(minutes=10 * k), moving=moving, read=read)
            for k, (moving, read) in enumerate(values)]


def test_an_active_stretch_is_a_well_read_bin_near_the_upper_quartile_of_moving():
    found = pick_clips.pick_bin(bins((0, 1.0), (10, 0.9), (20, 0.9), (30, 0.5), (30, 0.95), (40, 0.9)), "active")

    assert found["start"] == dt.datetime(2026, 1, 1, 6, 40)


def test_a_rest_stretch_is_a_well_read_bin_without_moving_nearest_the_middle():
    found = pick_clips.pick_bin(bins((0, 1.0), (5, 1.0), (0, 0.5), (0, 0.95), (9, 1.0), (0, 1.0)), "rest")

    assert found["start"] == dt.datetime(2026, 1, 1, 6, 30)


def test_a_rest_stretch_takes_a_less_well_read_bin_when_no_bin_is_read_well():
    found = pick_clips.pick_bin(bins((0, 0.3), (4, 0.75), (2, 0.55), (9, 0.8)), "rest")

    assert found["start"] == dt.datetime(2026, 1, 1, 6, 10)


def test_the_stretch_with_the_longest_path_must_have_its_tags_read():
    assert pick_clips.pick_stretch([5, 90, 40, 0], [0.9, 0.2, 0.8, 0.6], "active") == 2
    assert pick_clips.pick_stretch([5, 90, 40, 0], [0.9, 0.2, 0.8, 0.1], "rest") == 0


def test_the_best_read_stretch_is_taken_when_none_is_read_in_half_of_its_frames():
    assert pick_clips.pick_stretch([5, 90, 40], [0.1, 0.3, 0.2], "active") == 1


def test_no_usable_bin_is_an_error():
    with pytest.raises(ValueError, match="no 10-min bin"):
        pick_clips.pick_bin(bins((0, 0.2), (5, 0.3)), "active")


def test_clip_ids_are_built_from_round_group_cup_and_moment():
    assert pick_clips.clip_id("6", "two ants", 25, "LD night, rest") == "r6_two_ants_cup25_ld_night_rest"

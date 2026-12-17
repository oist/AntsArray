"""Tests for records.py: validation of the curated tables and the stdlib xlsx reader."""
import sys
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import records as R  # noqa: E402

HEADER = "\t".join(R.EVENT_COLUMNS)


def write_events(tmp_path, *rows):
    p = tmp_path / "events.tsv"
    p.write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
    return p


def row(**kw):
    base = {"id": "E1", "start": "2026-11-18 19:35", "end": "2026-11-18 20:45", "time_note": "", "round": "3",
            "block": "20261118/block01", "kind": "disturbance", "cups": "all", "description": "people in view",
            "exclude": "1", "source": "round3/README.md: Timeline"}
    base.update(kw)
    return "\t".join(base[c] for c in R.EVENT_COLUMNS)


def load(tmp_path, *rows):
    return R.load_events(write_events(tmp_path, *rows), {"3", "4"}, {"20261118/block01"})


def test_event_is_parsed(tmp_path):
    (e,) = load(tmp_path, row())
    assert e["exclude"] is True and e["cups"] == "all" and e["block"] == "20261118_b01"
    assert e["start"] == "2026-11-18 19:35:00" and e["end"] == "2026-11-18 20:45:00"


def test_cup_list_and_blank_block(tmp_path):
    (e,) = load(tmp_path, row(cups="12;21", block="", kind="exchange", exclude="0", end=""))
    assert e["cups"] == [12, 21] and e["block"] == "" and e["end"] == ""


@pytest.mark.parametrize("bad, msg", [
    ({"kind": "accident"}, "unknown kind"),
    ({"round": "9"}, "unknown round"),
    ({"block": "20261199/block01"}, "unknown block"),
    ({"exclude": "yes"}, "exclude must be"),
    ({"source": ""}, "no source"),
    ({"start": "11-18 19:35"}, "bad time"),
    ({"end": "2026-11-18 19:00"}, "end before start"),
    ({"cups": "0;3"}, "cup out of range"),
    ({"cups": "3,4"}, "bad cup list"),
])
def test_bad_rows_are_refused(tmp_path, bad, msg):
    with pytest.raises(R.RecordError, match=msg):
        load(tmp_path, row(**bad))


def test_leave_out_window_must_name_cups(tmp_path):
    with pytest.raises(R.RecordError, match="must name its cups"):
        load(tmp_path, row(cups=""))


def test_event_of_one_ant_names_its_tag(tmp_path):
    assert load(tmp_path, row())[0]["tag_id"] == ""   # the column is optional: the event is the cup's
    header = [*R.EVENT_COLUMNS, "tag_id"]

    def one(**kw):
        cells = row(kind="death", exclude="0", cups="24", end="").split("\t")
        values = {**dict(zip(R.EVENT_COLUMNS, cells)), "tag_id": "20", **kw}
        p = tmp_path / "events.tsv"
        p.write_text("\t".join(header) + "\n" + "\t".join(values[c] for c in header) + "\n", encoding="utf-8")
        return R.load_events(p, {"3", "4"}, {"20261118/block01"})[0]

    assert one()["tag_id"] == "20" and one()["cups"] == [24]
    assert one(tag_id="")["tag_id"] == ""
    for cups in ("24;25", "all", ""):
        with pytest.raises(R.RecordError, match="an event of one ant .* names one cup"):
            one(cups=cups)
    with pytest.raises(R.RecordError, match="bad tag_id 'ID 20'"):
        one(tag_id="ID 20")


def test_tsv_with_bom_and_quotes(tmp_path):
    p = tmp_path / "t.tsv"
    p.write_bytes('﻿a\tb\n"quoted start\tx\nplain\ty\n'.encode("utf-8"))
    assert R.read_tsv(p) == [{"a": '"quoted start', "b": "x"}, {"a": "plain", "b": "y"}]


def test_tsv_row_with_extra_cells_is_refused(tmp_path):
    p = tmp_path / "t.tsv"
    p.write_text("a\tb\n1\t2\t3\n", encoding="utf-8")
    with pytest.raises(R.RecordError, match="more cells"):
        R.read_tsv(p)


def test_duplicate_ids_are_refused(tmp_path):
    with pytest.raises(R.RecordError, match="duplicate"):
        load(tmp_path, row(), row())


def test_block_key():
    assert R.block_key("20261118/block01") == "20261118_b01"
    assert R.block_key("20251210_1") == "20251210_1"


def test_groups_must_not_overlap():
    groups = [{"round": "3", "grouping": "p1", "group": "treated", "cups": [3, 4]},
              {"round": "3", "grouping": "p1", "group": "control", "cups": [4, 5]}]
    with pytest.raises(R.RecordError, match="cup 4"):
        R.check_groups(groups)


def write_xlsx(path, rows, sheet_name="Sheet1"):
    """Minimal workbook with one named sheet: first column through a shared string (with a phonetic
    reading that must be ignored), the rest as numbers or inline strings."""
    shared = sorted({r[0] for r in rows})
    cells = []
    for i, r in enumerate(rows, start=1):
        cs = [f'<c r="A{i}" t="s"><v>{shared.index(r[0])}</v></c>']
        for j, v in enumerate(r[1:], start=1):
            col = "ABCDEFGHIJKLMNOP"[j]
            if isinstance(v, (int, float)):
                cs.append(f'<c r="{col}{i}"><v>{v}</v></c>')
            elif v:
                cs.append(f'<c r="{col}{i}" t="inlineStr"><is><t>{v}</t></is></c>')
        cells.append(f'<row r="{i}">{"".join(cs)}</row>')
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", f'<sst {ns}>' + "".join(
            f"<si><t>{s}</t><rPh sb=\"0\" eb=\"1\"><t>yomi</t></rPh></si>" for s in shared) + "</sst>")
        z.writestr("xl/workbook.xml", f'<workbook {ns} {rel}><sheets><sheet name="other" sheetId="1" r:id="rId1"/>'
                   f'<sheet name="{sheet_name}" sheetId="2" r:id="rId2"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels",
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Target="worksheets/sheet9.xml"/>'
                   '<Relationship Id="rId2" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/worksheets/sheet9.xml", f'<worksheet {ns}><sheetData/></worksheet>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet {ns}><sheetData>{"".join(cells)}</sheetData></worksheet>')


def layout_rows(n=41):
    rows = [["Well #", "row", "col", "Colony #", "Tag ID", "Broods", "Group", "Note"]]
    for cup in range(1, n + 1):
        rows.append([str(cup), (cup - 1) // 5 + 1, cup % 9 or 9, "#14" if cup != 12 else "#21", "", "nurse", "", ""])
    return rows


def test_read_layout(tmp_path):
    p = tmp_path / "layout.xlsx"
    write_xlsx(p, layout_rows())
    layout = R.load_layout(p)
    assert len(layout) == 41
    assert layout[12]["colony"] == "#21" and layout[1]["row"] == 1 and layout[1]["role"] == "nurse"


def write_layout_tsv(p, n=41):
    lines = ["cup\trow\tcol\tcolony\trole\ttag_id\ttag_id_source\tnote"]
    for cup in range(1, n + 1):
        tag = "" if cup == 11 else str(cup + 40)
        lines.append(f"{cup}\t{(cup - 1) // 5 + 1}\t{cup % 9 or 9}\t{'Mix' if cup <= 9 else '#14'}\tforager\t{tag}\t"
                     f"read in a block\t{'colony kept under this label' if cup <= 9 else ''}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_read_layout_from_a_tsv_table(tmp_path):
    p = tmp_path / "cup_layout_round5.tsv"
    write_layout_tsv(p)
    layout = R.load_layout(p)
    assert len(layout) == 41
    assert layout[1] == {"cup": 1, "row": 1, "col": 1, "colony": "Mix", "role": "forager", "tag_id": "41",
                         "group": "", "note": "colony kept under this label", "n_ants": 1}
    assert layout[11]["tag_id"] == "" and layout[12]["colony"] == "#14"


def test_a_tsv_layout_may_give_the_number_of_ants_of_a_cup(tmp_path):
    p = tmp_path / "cup_layout_round6.tsv"
    write_layout_tsv(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    counts = ["n_ants"] + ["2" if c in (10, 41) else "1" for c in range(1, 42)]
    p.write_text("\n".join(f"{a}\t{n}" for a, n in zip(lines, counts)) + "\n", encoding="utf-8")
    layout = R.load_layout(p)
    assert [c for c in layout if layout[c]["n_ants"] == 2] == [10, 41] and layout[1]["n_ants"] == 1
    p.write_text(p.read_text(encoding="utf-8").replace("\t2\n", "\ttwo\n", 1), encoding="utf-8")
    with pytest.raises(R.RecordError, match="cup 10: n_ants must be a whole number"):
        R.load_layout(p)


def test_a_tsv_layout_needs_41_cups(tmp_path):
    p = tmp_path / "cup_layout_round5.tsv"
    write_layout_tsv(p, 40)
    with pytest.raises(R.RecordError, match="40 cups"):
        R.load_layout(p)


def test_a_tsv_layout_names_its_required_columns(tmp_path):
    p = tmp_path / "cup_layout_round5.tsv"
    write_layout_tsv(p)
    p.write_text(p.read_text(encoding="utf-8").replace("\tcolony\t", "\tColony\t", 1), encoding="utf-8")
    with pytest.raises(R.RecordError, match=r"missing columns \['colony'\]"):
        R.load_layout(p)


def test_layout_needs_41_cups(tmp_path):
    p = tmp_path / "layout.xlsx"
    write_xlsx(p, layout_rows(40))
    with pytest.raises(R.RecordError, match="40 cups"):
        R.load_layout(p)


def test_new_event_kinds_are_accepted(tmp_path):
    for kind in ("housing", "weak", "recording"):
        (e,) = load(tmp_path, row(kind=kind, exclude="0", cups=""))
        assert e["kind"] == kind


def test_no_video_window_needs_cups_and_end(tmp_path):
    (e,) = load(tmp_path, row(kind="novideo", exclude="0", cups="13;14"))
    assert e["kind"] == "novideo" and e["cups"] == [13, 14] and not e["exclude"]
    for bad in (row(kind="novideo", exclude="0", cups=""), row(kind="novideo", exclude="0", cups="13", end="")):
        with pytest.raises(R.RecordError, match="without video must name its cups and its end"):
            load(tmp_path, bad)


def test_layout_path_is_relative_to_records_when_it_names_a_folder():
    assert R.layout_path({"records_dir": "round3", "layout": "l.xlsx"}) == "round3/l.xlsx"
    assert R.layout_path({"records_dir": "round2p", "layout": "round2/l.xlsx"}) == "round2/l.xlsx"


def test_statuses_table(tmp_path):
    p = tmp_path / "statuses.tsv"
    p.write_text("status\tstate\tmeaning\tsource\nok\tok\tread\tR\nescaped_in\tmixed\tvisitor\tH\n", encoding="utf-8")
    assert R.load_statuses(p)["escaped_in"] == {"state": "mixed", "meaning": "visitor", "source": "H"}
    p.write_text("status\tstate\tmeaning\tsource\nok\tfine\tread\tR\n", encoding="utf-8")
    with pytest.raises(R.RecordError, match="state must be"):
        R.load_statuses(p)
    p.write_text("status\tstate\tmeaning\tsource\nok\tok\t\tR\n", encoding="utf-8")
    with pytest.raises(R.RecordError, match="meaning and source"):
        R.load_statuses(p)


HISTORY_HEADER = ["Cup", "Cup is for", "Ant ID", "Ant colony", "Ant role", "Ant's own cup (10-26)", "In cup as",
                  "From", "To", "How it came", "How it left", "State (from image activity)"]


def history_rows():
    return [HISTORY_HEADER,
            ["1", "#10-2 nurse", 38, "#10-2", "nurse", "cup 1", "resident", "10-26 18:41", "10-27 06:11", "start",
             "escaped 06:11", ""],
            ["1", "#10-2 nurse", 27, "#10-2", "forager", "cup 6", "resident", "10-27 09:18",
             "10-29 08:58 (end of recording)", "put here at the put-back", "end", "dead? from 10-28 15:00"],
            ["2", "#10-2 nurse", 39, "#10-2", "nurse", "cup 3", "escaped in", "10-27 08:04", "10-27 09:12",
             "escaped from cup 3", "kept here", ""]]


def test_history_workbook_becomes_a_stays_table(tmp_path):
    p = tmp_path / "history.xlsx"
    write_xlsx(p, history_rows(), "by cup")
    rows = R.load_history_xlsx(p, "2026")
    assert [r["status"] for r in rows] == ["resident", "resident", "escaped_in"]
    second = rows[1]
    assert second["in_cup_from"] == "2026-10-27 09:18:00" and second["in_cup_until"] == "2026-10-29 08:58:00"
    assert second["colony"] == "#10-2" and second["role"] == "forager" and second["tag_id"] == "27"
    assert "own cup on 10-26: cup 6" in second["origin"] and "dead? from 10-28 15:00" in second["note"]
    assert rows[0]["origin"] == "start"
    assert R.read_xlsx(p, "by cup")[0]["Cup"] == "1"          # the phonetic reading is not in the text


def test_history_workbook_with_an_unknown_stay_kind_is_refused(tmp_path):
    rows = history_rows()
    rows[1][6] = "visiting"
    p = tmp_path / "history.xlsx"
    write_xlsx(p, rows, "by cup")
    with pytest.raises(R.RecordError, match="In cup as"):
        R.load_history_xlsx(p, "2026")


def test_history_workbook_needs_its_by_cup_sheet_and_allows_an_open_end(tmp_path):
    p = tmp_path / "history.xlsx"
    write_xlsx(p, history_rows(), "Sheet1")
    with pytest.raises(R.RecordError, match="no sheet named 'by cup'"):
        R.load_history_xlsx(p, "2026")
    rows = history_rows()
    rows[2][8] = ""
    write_xlsx(p, rows, "by cup")
    assert R.load_history_xlsx(p, "2026")[1]["in_cup_until"] == ""


def test_lights_ld_rows_need_on_and_off(tmp_path):
    p = tmp_path / "lights.tsv"
    head = "from\tuntil\tmode\tlights_on\tlights_off\tmeasured\tnote\tsource\n"
    p.write_text(head + "2026-11-05 00:00\t2026-11-06 00:00\tLD\t05:33\t\tyes\tn\tR\n", encoding="utf-8")
    with pytest.raises(R.RecordError, match="lights_on and lights_off"):
        R.load_lights(p)
    p.write_text(head + "2026-11-05 00:00\t2026-11-06 00:00\tDD\t\t\tyes\tn\tR\n", encoding="utf-8")
    assert R.load_lights(p)[0]["mode"] == "DD"


def figure_row(**kw):
    base = {"id": "F1", "round": "3", "block": "20261118/block01", "path": "round3/aruco/activity.png",
            "title": "Activity per cup", "shows": "One row per cup.", "measure": "moving seconds per minute",
            "per_cup": "1", "made": "2026-11-19", "source": "round3/README.md: Files"}
    base.update(kw)
    return "\t".join(base[c] for c in R.FIGURE_COLUMNS)


def load_figures(tmp_path, *rows):
    p = tmp_path / "figures.tsv"
    p.write_text("\n".join(["\t".join(R.FIGURE_COLUMNS), *rows]) + "\n", encoding="utf-8")
    return R.load_figures(p, {"3", "4"}, {"20261118/block01": "3", "20261125/block01": "4"})


def test_figure_is_parsed(tmp_path):
    (f,) = load_figures(tmp_path, figure_row())
    assert f == {"id": "F1", "rounds": ["3"], "blocks": ["20261118_b01"], "path": "round3/aruco/activity.png",
                 "title": "Activity per cup", "shows": "One row per cup.", "measure": "moving seconds per minute",
                 "per_cup": True, "made": "2026-11-19", "source": "round3/README.md: Files"}


def test_figure_of_a_whole_round_or_of_several_rounds_and_blocks(tmp_path):
    whole, joined = load_figures(
        tmp_path, figure_row(block="", per_cup="0"),
        figure_row(id="F2", round="3;4", block="20261118/block01;20261125/block01"))
    assert whole["blocks"] == [] and whole["per_cup"] is False
    assert joined["rounds"] == ["3", "4"] and joined["blocks"] == ["20261118_b01", "20261125_b01"]


@pytest.mark.parametrize("bad, msg", [
    ({"round": "9"}, "unknown round"),
    ({"round": ""}, "no round"),
    ({"block": "20261199/block01"}, "unknown block"),
    ({"block": "20261125/block01"}, "is not a block of round"),
    ({"path": "activity.png"}, "bad path"),
    ({"path": "../secret/activity.png"}, "bad path"),
    ({"path": "/round3/activity.png"}, "bad path"),
    ({"path": "round3\\activity.png"}, "bad path"),
    ({"path": "https://example.org/a/activity.png"}, "bad path"),
    ({"path": "round3/activity.html"}, "bad path"),
    ({"path": "round3/activity.jpg"}, "bad path"),
    ({"path": "round3/a/../activity.png"}, "bad path"),
    ({"round": "3;3"}, "names a round twice"),
    ({"block": "20261118/block01;20261118/block01"}, "names a block twice"),
    ({"made": "2026-1-9"}, "bad date"),
    ({"made": "2026-02-30"}, "bad date"),
    ({"title": ""}, "no title"),
    ({"shows": ""}, "no shows"),
    ({"measure": ""}, "no measure"),
    ({"source": ""}, "no source"),
    ({"per_cup": "yes"}, "per_cup must be"),
    ({"made": "11-19"}, "bad date"),
])
def test_bad_figure_rows_are_refused(tmp_path, bad, msg):
    with pytest.raises(R.RecordError, match=msg):
        load_figures(tmp_path, figure_row(**bad))


def test_duplicate_figure_ids_and_missing_columns_are_refused(tmp_path):
    with pytest.raises(R.RecordError, match="duplicate figure ids"):
        load_figures(tmp_path, figure_row(), figure_row())
    p = tmp_path / "figures.tsv"
    p.write_text("id\tround\nF1\t3\n", encoding="utf-8")
    with pytest.raises(R.RecordError, match="missing columns"):
        R.load_figures(p, {"3"}, {})


def test_earlier_table_needs_folder_and_source(tmp_path):
    p = tmp_path / "earlier.tsv"
    p.write_text("folder\tlabel\tnote\tsource\ntest_1\tT\tnote\tmanifest\n", encoding="utf-8")
    assert R.load_earlier(p)[0]["folder"] == "test_1"
    p.write_text("folder\tlabel\tnote\tsource\ntest_1\tT\tnote\t\n", encoding="utf-8")
    with pytest.raises(R.RecordError, match="folder and source"):
        R.load_earlier(p)

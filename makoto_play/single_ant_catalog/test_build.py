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

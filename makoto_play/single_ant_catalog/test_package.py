"""Tests for package_page.py: one HTML file for people without access to the records folder."""
import base64
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import package_page as P  # noqa: E402
from test_build import add_figures, build, tree  # noqa: E402


def packaged(tmp_path):
    """A synthetic page built next to its records, then packaged into another folder."""
    records, root = tree(tmp_path)
    add_figures(records)
    build(tmp_path, records, root)
    page = records / "index.html"
    (tmp_path / "out" / "index.html").replace(page)
    out = tmp_path / "share" / "catalog.html"
    P.main(["--page", str(page), "--out", str(out), "--log-dir", str(tmp_path / "logs")])
    return page, out


def test_the_copy_carries_its_figures_and_no_server_path(tmp_path):
    page, out = packaged(tmp_path)
    data = P.page_data(out)
    assert data["meta"]["standalone"] is True and data["meta"]["link_base"] == ""
    assert set(data["images"]) == {"round9/aruco/activity.png", "round9/actogram.png"}
    head, body = data["images"]["round9/actogram.png"].split(",", 1)
    assert head == "data:image/png;base64"
    assert base64.b64decode(body) == (page.parent / "round9" / "actogram.png").read_bytes()
    text = json.dumps(data)
    assert "/bucket/" not in text and "ReiterU" not in text
    assert data["blocks"][0]["block"] == "20261118/block01" and data["blocks"][0]["bucket_path"] == ""
    assert list((tmp_path / "logs").glob("package_page_log_*.txt"))


def test_the_published_page_is_left_as_it_was(tmp_path):
    page, _ = packaged(tmp_path)
    data = P.page_data(page)
    assert "images" not in data and "standalone" not in data["meta"]
    assert data["blocks"][0]["bucket_path"].startswith("/bucket/")


@pytest.mark.parametrize("text, want", [
    ("/bucket/ReiterU/Ants/models/260803_topdown.centroid", "260803_topdown.centroid"),
    ("it names /bucket/ReiterU/Ants/basler/20251223-112608/ (old)", "it names 20251223-112608 (old)"),
    (r"Z:\ReiterU\Ants\basler\block01", "block01"),
    ("round3/README.md: Files; 20261118/block01 at 19:35", "round3/README.md: Files; 20261118/block01 at 19:35"),
])
def test_a_server_path_is_cut_to_its_last_part(text, want):
    assert P.without_server_paths(text) == want


def test_a_missing_figure_or_a_wrong_target_stops_the_packaging(tmp_path):
    page, out = packaged(tmp_path)
    with pytest.raises(SystemExit):
        P.main(["--page", str(page), "--out", str(page), "--log-dir", str(tmp_path / "logs")])
    (page.parent / "round9" / "actogram.png").unlink()
    out.unlink()
    with pytest.raises(SystemExit):
        P.main(["--page", str(page), "--out", str(out), "--log-dir", str(tmp_path / "logs")])
    assert not out.exists()

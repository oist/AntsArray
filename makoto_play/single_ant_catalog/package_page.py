"""Make a copy of the catalog page for people without access to the records folder: one HTML file.

    python makoto_play/single_ant_catalog/package_page.py \
        --page Z:/ReiterU/Ants/basler/single_ants/_records/index.html \
        --out  single_ant_catalog.html

The figures are put inside the file. Server paths are cut to their last part, and the record files named as
sources are shown as text, not as links, because they are not part of the copy. The published page is only read.
Video clips do not fit into the file: ``--with-clips`` copies them into a folder ``clips`` next to it, and the two
must then be passed on together; without that folder the copy says in place that a film is not there.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from build_catalog import TeeLog
from page import write_page
from records import RecordError

DATA_START, DATA_END = '<script type="application/json" id="data">', "</script>"
SERVER_PATH = re.compile(r"""(?:/bucket/|[A-Za-z]:\\)[^\s,;()'"]*""")
PATH_FIELDS = ("bucket_path", "win_path")
META_PATHS = ("records_bucket", "single_ants_bucket", "single_ants_win")


def page_data(path):
    """The data a built page carries."""
    html = Path(path).read_text(encoding="utf-8")
    if DATA_START not in html:
        raise RecordError(f"{path}: not a catalog page")
    return json.loads(html.split(DATA_START, 1)[1].split(DATA_END, 1)[0])


def without_server_paths(text):
    return SERVER_PATH.sub(lambda m: re.split(r"[/\\]", m.group(0).rstrip("/\\"))[-1], text)


def _clean(x):
    if isinstance(x, dict):
        return {k: "" if k in PATH_FIELDS else _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return without_server_paths(x) if isinstance(x, str) else x


def embedded(figures, folder):
    """path -> data URL of every figure's .png."""
    missing = [f["path"] for f in figures if not (folder / f["path"]).is_file()]
    if missing:
        raise RecordError(f"figure files not found next to the page: {missing}")
    return {f["path"]: "data:image/png;base64," + base64.b64encode((folder / f["path"]).read_bytes()).decode("ascii")
            for f in figures}


def clip_files(clips, folder):
    """The films of the page as paths below ``folder``; each must be 'clips/<name>.mp4' and be there."""
    paths = [c["path"] for c in clips]
    odd = [p for p in paths if not re.fullmatch(r"clips/[A-Za-z0-9][A-Za-z0-9_-]*\.mp4", p)]
    if odd:
        raise RecordError(f"not the path of a video clip of the page: {odd}")
    missing = [p for p in paths if not (folder / p).is_file()]
    if missing:
        raise RecordError(f"video clips not found next to the page: {missing}")
    return paths


def copy_clips(paths, folder, target):
    """Copy the films into ``target`` under the same paths; a film gets its name only when it is whole."""
    for path in paths:
        (target / path).parent.mkdir(parents=True, exist_ok=True)
        part = (target / path).with_name((target / path).name + ".part")
        shutil.copyfile(folder / path, part)
        part.replace(target / path)
    return len(paths)


def package(page, out, with_clips=False):
    """Write the copy; returns (figures inside, films copied next to it)."""
    page, out = Path(page), Path(out)
    if out.resolve() == page.resolve():
        raise RecordError("--out is the published page itself")
    if with_clips and out.parent.resolve() == page.parent.resolve():
        raise RecordError("--with-clips: --out is in the folder of the published page, whose clips would be overwritten")
    data = page_data(page)
    images = embedded(data.get("figures", []), page.parent)
    films = clip_files(data.get("clips", []), page.parent) if with_clips else []     # checked before anything is written
    clean = _clean(data)
    clean["meta"] = {**clean["meta"], **dict.fromkeys(META_PATHS, ""), "link_base": "", "standalone": True}
    write_page(out, {**clean, "images": images})
    return len(images), copy_clips(films, page.parent, out.parent)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--page", required=True, help="the published index.html, in its records folder")
    p.add_argument("--out", required=True, help="the HTML file to write")
    p.add_argument("--with-clips", action="store_true", help="copy the video clips into a folder 'clips' next to --out")
    p.add_argument("--log-dir", default=str(Path.home() / ".cache" / "single_ant_catalog" / "logs"))
    args = p.parse_args(argv)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with TeeLog(Path(args.log_dir) / f"package_page_log_{stamp}.txt"):
        print(f"package_page {stamp}: page={args.page} out={args.out}")
        try:
            n, films = package(args.page, args.out, args.with_clips)
        except RecordError as exc:
            print(f"ERROR, nothing written: {exc}")
            raise SystemExit(1) from exc
        except OSError as exc:
            print(f"ERROR, the copy is not complete (a video clip could not be copied): {exc}")
            raise SystemExit(1) from exc
        print(f"wrote {args.out}: {n} figures inside, {Path(args.out).stat().st_size / 1e6:.1f} MB")
        if films:
            print(f"copied {films} video clips into {Path(args.out).parent / 'clips'}: pass the folder on with the file")
        elif args.with_clips:
            print("--with-clips: the page has no video clips, so no folder 'clips' was made")


if __name__ == "__main__":
    main()

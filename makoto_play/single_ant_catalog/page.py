"""Write the catalog page: page.html with page.css, the data and the page_*.js files inlined.

The result is one file that opens from file:// with no server, CDN or web font.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
JS_FILES = ["page_core.js", "page_timeline.js", "page_panel.js", "page_figures.js", "page_clips.js", "page_samples.js", "page_hourly.js",
            "page_detail.js", "page_main.js"]


def data_json(data):
    """JSON that is safe inside <script type=application/json>: no '<' at all, so neither '</script'
    nor '<!--' can change how the HTML parser reads the element (JSON.parse turns \\u003c back). A NaN or an
    infinity in the data is refused: the browser could not read the page's data at all."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def render(data):
    html = (HERE / "page.html").read_text(encoding="utf-8")
    css = (HERE / "page.css").read_text(encoding="utf-8")
    js = "\n".join((HERE / f).read_text(encoding="utf-8") for f in JS_FILES)
    if "</script" in js.lower():
        raise ValueError("a page_*.js file contains '</script'")
    head, tail = html.replace("/*__CSS__*/", css).replace("/*__JS__*/", js).split("__DATA__", 1)
    return head + data_json(data) + tail


def write_page(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(render(data), encoding="utf-8")
    tmp.replace(path)

# single_ant_catalog: the collaborators' page for the single-ant cup experiments

One self-contained HTML file (`single_ants/_records/index.html`) that shows which experiments and
recordings exist, what was done to the ants, the recording conditions, and what to watch for before
analysing a block or a cup. It opens from `file://` with no server, CDN or web font. All times are
JST.

## Using the catalog

Open a round, then a recording block and cup to see who occupied the cup and when. Turn on
**sources** in the details panel to find the record behind an annotation. Before selecting
frames for analysis, check **Leave out** on the block and **Usable time** for the cup.
The `ants.csv` download has one row per occupancy record within a block. Use the round's
matching rule and the row's `basis` to follow an ant across blocks.

## Why here and not in `detection_pipeline/lib/catalog/`

`detection_pipeline/lib/catalog/` is the basler-wide block catalog: it walks the whole tree,
keeps a scan cache and reports processing health per block (`_catalog/catalog.html`). This page is
experiment-centred instead: it is built from curated tables transcribed from the round READMEs and
only reads sidecar heads, session logs and file names of the blocks it lists. It shares no code
with the block catalog (only the look), runs with the standard library alone and changes with the
experiment, so it lives with the other experiment tools under `makoto_play/`.

## Build

```bash
python makoto_play/single_ant_catalog/build_catalog.py \
    --records Z:/ReiterU/Ants/basler/single_ants/_records \
    --root    Z:/ReiterU/Ants/basler/single_ants \
    --out     Z:/ReiterU/Ants/basler/single_ants/_records/index.html
```

Use `--force` to rescan every block. The default cache in `~/.cache/single_ant_catalog/` is reused
while the scan inputs tracked by the fingerprint and the contents of `scan.py` stay the same.
Each run logs to `<catalog>/logs/` by default and prints a
cross-check of every block value against the round README (frame 0 clock and ms per frame, start,
stop, frames per camera, chunk range), with what each README time matched: the session-log
trigger, a camera's first frame, the session-log stop, the first PC to stop (session-log `AGENT`
line) or a camera's last frame, cut or rounded to the README's precision. A table error stops the
build before the page is written.

Never opened: videos, `.h5`, `.slp`. Read: `cam*.mkv.diag.json` up to the `telemetry` key,
`sess_*.txt`, `data/PIPELINE_STATE.json` and the names of the files in `data/`; for the earlier
tests, the video names and sizes, `data/*_frame_counts.csv` and `conditions.txt`.

### Preview the draft tables

The bundled `draft_catalog/` contains the curated TSVs. The preview also reads the referenced
layout sheets, ant tables and round READMEs from the shared `_records` folder. The command below
builds a local preview for rounds 3 and 4, with links back to those records and a local scan cache.

```bash
python makoto_play/single_ant_catalog/build_catalog.py \
    --records Z:/ReiterU/Ants/basler/single_ants/_records \
    --root Z:/ReiterU/Ants/basler/single_ants \
    --catalog makoto_play/single_ant_catalog/draft_catalog \
    --rounds 3,4 --mock \
    --link-base file:///Z:/ReiterU/Ants/basler/single_ants/_records/ \
    --out catalog-preview/index.html \
    --log-dir catalog-preview/logs \
    --cache catalog-preview/scan_cache.json
```

## Inputs (`_records/catalog/`)

| table | one row per | what |
|---|---|---|
| `rounds.tsv` | round or experiment set | label, records folder, layout sheet (a bare name is in the records folder; a path is relative to `_records`), `census` (`per_block` or `stays`, below), purpose (one line), manipulations (short), how to identify an ant |
| `round_notes.tsv` | line of "what was done" | about five lines per round, each with its source |
| `blocks.tsv` | recording block | round, phase, ant table, moves table, homography, shortcut tags, note |
| `groups.tsv` | group of a grouping | the cups of each group (for example perturbation 1: treated / control) |
| `lights.tsv` | light regime period | LD with lights-on / lights-off, or DD; whether measured. No row = light not recorded (no shading) |
| `events.tsv` | event | start, end, time note, round, block, kind, cups, description, exclude flag, source |
| `statuses.tsv` | status used in an ant table | what it means for the cup: `ok`, `weak` (use with care), `notag` (identify by cup) or `mixed` (another cup's ant in the cup); its meaning and source |
| `earlier.tsv` | earlier test folder | label, what the records say about it, source |

Every row has a `source` (README section and row, or file). A value that no record gives stays
empty and the page says *not recorded*.

The ant table of a block (`blocks.tsv`, column `cup_ids`) comes in one of two forms, set per round:

- `per_block`: a tag census per block (`cup_tag_ids_<date>.tsv`); its `colony` and `role` are the
  cup's. The ant's own colony is followed from the layout sheet through exchanges and moves tables.
- `stays`: one table for the whole round with one row per stay of an ant in a cup
  (`in_cup_from` / `in_cup_until`; its `colony` and `role` are the ant's). Each block gets the
  stays that overlap its recording; a time no stay covers shows as "no ant listed". The round-1
  cup history workbook (`.xlsx`, sheet "by cup") is read in this form.

Every `status` in an ant table must have a row in `statuses.tsv`, or the build stops.

Event kinds: `setup` (ants placed in the cups), `manipulation`, `housing` (covers, lids; moves no
ant), `light`, `death`, `weak` (moves far less than normal, alive), `stopped` (stops moving or is
no longer read; dead, lost or hidden not known), `tag` (tag unreadable, ant alive), `escape`,
`replacement`, `exchange`, `disturbance`, `recording` (a PC stops, cameras lose frames),
`novideo` (no camera sees the cups named from `start` to `end`: missing data, the ants stay in the
analysis; needs cups and an end), `observation`. `exclude = 1` marks a window to leave out of every
analysis of the cups named.

`end` is when the described state ends; leave it empty if it does not end. For `death` and
`escape` the page treats the state as lasting until the next `setup` or `replacement` in that cup
(an `end` there gives the window in which it happened); `stopped`, `tag`, `weak` and `novideo`
last until their `end`, or else the same.

Shortcut tags in `blocks.tsv`: `baseline`, `ld_dd`, `pert_before`, `pert_during`, `pert_after`.

## Adding a round

1. Add a row to `rounds.tsv` (with its `census` form) and about five rows to `round_notes.tsv`.
2. Add a row per block to `blocks.tsv` (the ant table once it exists; a `moves` table for a
   block after the ants changed cups, with columns `cup_before`, `cup_after`, `tag_id`).
3. Add the groups to `groups.tsv`, a `lights.tsv` row if the light regime changed, the events to
   `events.tsv`, and a `statuses.tsv` row for any new status in the ant table.
4. Run the build. Check the README cross-check in the log, then open the page.

## Tests

```bash
python -m pytest makoto_play/single_ant_catalog
node makoto_play/single_ant_catalog/e2e_page.mjs <index.html> <out_dir>
```

`e2e_page.mjs` opens the page from `file://` in headless Chrome (Node built-ins only), clicks
through the three layers, the layer switches, a shortcut, the search, the hash links, the
frame/clock converter and the CSV export, checks cup states and leave-out frames of each round and
the Earlier tests section, fails on any page error, and saves screenshots and a log.

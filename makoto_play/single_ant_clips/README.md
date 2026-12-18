# Single-ant clips

Short video clips of single cups, cut out of the 25-camera grid recordings of the single-ant
experiments, so that people can see what the ants do. Cutting every cup of every block is far too much
work for the computers; instead a short list names representative ants and moments, and only those are
cut. Anybody can add a row to the list for another cup and time.

## Two steps

```bash
R=Z:/ReiterU/Ants/basler/single_ants          # /bucket/ReiterU/Ants/basler/single_ants on the cluster

# 1. propose the representative cups and moments of a round (a table; edit it before step 2)
python pick_clips.py --records $R/_records --root $R --page $R/_records/index.html --round 6 --out OUT/clips_round6.tsv

# 2. cut the clips of one or more lists
python cut_clips.py --records $R/_records --root $R --page $R/_records/index.html --clips OUT/clips_round6.tsv --out OUT
```

Needs Python with numpy, OpenCV and h5py, and `ffmpeg` on the path. `--page` is the built catalog page
(`makoto_play/single_ant_catalog`): it gives each block's start time, frame time and homographies.
Both scripts write a log into `OUT/logs/`.

The cup is drawn at `--size` px. The default, 2400, is about the cameras' own resolution (37 px per mm;
a cup is about 2,380 px wide in the recording), so nothing is thrown away. `--size 800` gives files a
sixth of the size at a third of the resolution. The text, the bars and the scale bar are drawn in
proportion, so a clip looks the same at every size.

A 30-s clip at 2400 px takes about 20 s for a cup one camera sees whole and about 100 s for a stitched
cup, and is about 7 and 12 MB (at 800 px: 7 s and 40 s, 1.3 and 2 MB; desktop PC, videos read from the
bucket).

## The clip list

Tab-separated, one row per clip; the columns are described at the top of `clip_table.py`. The rows of
`pick_clips.py` carry the rule that chose them in `why`. Rows can be written by hand: any block of
the catalog page, any cup of the round's cup-centre file (`wells`), any start time inside the block.

## How representative ants are chosen (`pick_clips.py`)

- Per group, the cup whose ants rest (min per h) nearest to the group's median in every day and night
  window of the round's rest table. Ants that are not in the group in every window (dead, lost a
  partner, rest not measured) are not candidates.
- A cup that one camera sees whole is taken if it is within 10 % of the nearest cup.
- Per moment (for round 6: light-dark day and night, constant-dark former day and night), a 10-min
  bin in which the tags are read well; within it the 30 s with the longest ("active") or the shortest
  ("rest") tag path.

Round 6 is chosen from its own rest table by window (`ROUNDS` in `pick_clips.py`). Rounds 1 to 5 have no
such table; for them `tagsec_rounds.py` makes the same two tables from the per-second tag positions the
analyses kept (`summary_20261212_revised/raw/tagsec*/tagsec_<block>.npz` and `ids_<block>.tsv`), with
rest = the seconds in which the tag is read and has moved 2 mm or less, per hour. There an ant is a
candidate when its cup holds the same sure tag in every block used, the tag is read in half of every
window or more, and the ant is not marked dead or lost before the last window ends. Each round's windows
(its conditions) are listed in `ROUNDS` of `tagsec_rounds.py`:

| round | groups | moments |
| --- | --- | --- |
| 1 | all ants | light-dark day and night (10-28, the block with lids and a tag census) |
| 2 | all ants | light-dark night and day, constant-dark former night and day |
| 2p | all ants (all had the airflow) | night and day before the airflow, the first hours and the day after it |
| 3 | treated, control | baseline day and night, the night after the perturbation |
| 4 | deprived, control | the day before the tubes, the first night and the day after them |
| 5 | rotated, still, rig | day and night before, day and first night after the manipulation |

In round 4 the ants change cups in the tubes: an ant is followed through the round's table of moves, its
group is that of its cup before, and each clip is cut from the cup it sits in at that time.

## How a cup is cut (`cut_clips.py`, `stitch.py`, `video.py`)

- **Frames.** The recorder's MKV files have no index. The start is found by Matroska cluster, ffmpeg
  decodes from the keyframe before it (there is one every 60 s), and the time stamp of every frame
  used is checked against the frame number asked for. The frame of a time is counted from the block's
  first frame with the block's measured frame time (about 41.687 ms, not 1/24 s).
- **One camera or several.** 25 of the 41 cups lie wholly in one camera's picture and are cut from it.
  The other 16 lie where four pictures meet and are stitched.
- **Floor height.** The homographies are those the catalog page names for the block, so the
  height-corrected file of each round is used. They are fitted to the tags on the ants' backs, not to
  the floor, and some camera pairs have an offset of their own. So each stitched cup is aligned once
  more on its own floor: on the first frame of the clip, the floor texture two cameras share is
  matched, and every camera gets a small shift (and a brightness factor). In round 6, cup 25, the
  cameras are 0.9-1.0 mm apart before and 0.02 mm after; the last frame of the clip is measured again
  as a check.
- **Ants and seams.** Where two cameras meet they are mixed over a narrow band. An ant is higher than
  the floor, so two cameras never agree on it; each ant is therefore drawn from one camera only, a
  patch of 8.5 mm around its tag that follows the tag reads of the tracking pipeline. The ant keeps
  its camera until that camera no longer sees the whole patch.

Output per clip: `<id>.mp4` (H.264, every frame of the stretch at 24 per s, the cup at `--size` px with
a line of text above and a scale bar and clock below) and `<id>.json` (frames, cameras, shifts, how far the cameras were apart, how often the
ants changed camera, how much of the time the tags were read, md5). `manifest.tsv` lists all clips of
the folder. A clip whose row, frames and homographies have not changed is not cut again.

Whatever could not be done as intended is written into `notes` of `<id>.json`, into `manifest.tsv`, and
printed as `NOTE`: a cup that could not be aligned, a camera not tied to the others, a tag that is
read rarely or not at all, part of the cup that no camera sees, ffmpeg errors while decoding. Read
the notes before passing a clip on. One clip that fails does not stop the others; the run then ends
with exit code 1.

`--plain` writes `<id>_plain.mp4` without the fine alignment and with fixed seams, to compare.

## Limits

- A block in which frames were missed is cut only before its first missed frame (from the block's
  `FRAME_DROPS.json`): after it the file frames of some cameras are not the trigger pulses.
- The fine alignment moves each camera's picture without scaling it; over one cup that is enough when
  the floor is flat. It needs a floor texture that matches in one place only: the ribbed floor of the
  round-5 cups matches less surely, so there fewer camera pairs are used, and a fit that does not at
  least halve the distance of the worst pair is not applied. After the round-5 cups were taken out and
  put back, the cameras are about 1.2 mm apart on their floor and the fit leaves 0.3-0.4 mm: these clips
  carry a note.
- The water-pad holder in the middle is higher than the floor and can still show a small step.
- A tag that is not read in the clip gets no patch; that ant can be cut by a seam. The same holds
  while a tag stays unread for more than 2 s (between reads the position is a straight line).
- The detection files are taken to hold 30-min chunks counted from the first frame of the video; a
  file with frames beyond that is refused.
- Two ants closer than 17 mm that no camera sees whole together have a seam between them.

## Tests

```bash
python -m pytest makoto_play/single_ant_clips
```

The tests make their own small videos with ffmpeg; they do not read the bucket.

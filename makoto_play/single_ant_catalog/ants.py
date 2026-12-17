"""Who is in which cup, block by block, with how the ant's colony and group are known.

A round's ants come in one of two forms (rounds.tsv ``census``):

``per_block``: a tag census per block, ``cup_tag_ids_*.tsv`` (one row per cup and ant; its
``colony`` and ``role`` are those of the CUP). The ant is matched, in this order, to:

1. an exchange partner: a ``swapped_in`` row is the ant of the one ``swapped_out`` row with the same
   (non-empty) tag ID in another cup;
2. the ``moves`` table of a block after a manipulation (cup after + tag ID -> cup before), then the
   ant that sat in that cup before with that ID;
3. the same cup and tag ID in the previous block of the round.

A matched ant keeps its colony, role and group. An ant matched to nothing takes, in the round's
first block with a census (round 5's test run has none), the colony of the layout sheet (its
``Colony #`` is the ant's colony) and the group of its cup; later, the colony of its cup, marked as not matched, and the group of its cup (or
"not known" in a block after a manipulation, where the cup no longer tells the group).

``stays``: one table for the whole round, one row per stay of an ant in a cup with the times it
entered and left (``cup_tag_ids_<round>.tsv``, or the round-1 cup history ``.xlsx``). Its
``colony`` and ``role`` are the ANT's. A block gets the stays that overlap its recording.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from records import RecordError, load_history_xlsx, read_tsv

NOT_KNOWN = "not known"


def _time(text):
    """'YYYY-MM-DD HH:MM[:SS[.mmm]]' -> datetime; empty -> None (no limit); anything else is an error."""
    if not text:
        return None
    for fmt, n in (("%Y-%m-%d %H:%M:%S.%f", 23), ("%Y-%m-%d %H:%M:%S", 19), ("%Y-%m-%d %H:%M", 16)):
        if len(text) == n or (n == 23 and len(text) > 20 and text[19] == "."):
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                pass
    raise RecordError(f"bad time {text!r} in an ant table (want YYYY-MM-DD HH:MM[:SS])")


def overlaps(row, t0, t1):
    """True if the row's stay (in_cup_from .. in_cup_until, open ends) overlaps t0 .. t1."""
    a, z, b0, b1 = _time(row.get("in_cup_from")), _time(row.get("in_cup_until")), _time(t0), _time(t1)
    if b0 and z and z <= b0:
        return False
    return not (b1 and a and a >= b1)


def at_a_time(rows):
    """The largest number of ``rows`` (stays of ants in one cup) that hold at the same time."""
    spans = [(_time(r["in_cup_from"]) or datetime.min, _time(r["in_cup_until"]) or datetime.max) for r in rows]
    return max((sum(a <= start < z for a, z in spans) for start, _ in spans), default=0)


def _row(block_key, r, layout_cup, stays):
    return {
        "block": block_key, "cup": int(r["cup"]), "tag_id": r.get("tag_id", ""),
        "status": r.get("status", ""), "in_cup_from": r.get("in_cup_from", ""),
        "in_cup_until": r.get("in_cup_until", ""),
        "cup_colony": layout_cup["colony"] if stays else r.get("colony", ""),
        "cup_role": layout_cup["role"] if stays else r.get("role", ""),
        "best_id": r.get("best_id", ""), "bin_share": r.get("bin_share", ""),
        "grid_row": layout_cup["row"], "grid_col": layout_cup["col"],
        "ant_colony": r.get("colony", "") if stays else "", "ant_role": r.get("role", "") if stays else "",
        "basis": "", "cup_before": None, "groups": {}, "origin": r.get("origin", ""), "note": r.get("note", ""),
    }


def _moves(path):
    """(cup after, tag ID) -> cup before, from a before/after table."""
    out = {}
    for r in read_tsv(path):
        if r.get("cup_after") and r.get("tag_id"):
            out[(int(r["cup_after"]), r["tag_id"])] = int(r["cup_before"])
    return out


def _by_cup(groups, cup):
    return {g: by_cup.get(cup, NOT_KNOWN) for g, by_cup in groups.items()}


def _inherit(occ, prev_occ, basis, cup_before=None):
    occ.update(ant_colony=prev_occ["ant_colony"], ant_role=prev_occ["ant_role"],
               groups=dict(prev_occ["groups"]), basis=basis, cup_before=cup_before)


def _match(occ, ctx):
    """Fill colony, role, group and basis of a census row that did not arrive by an exchange."""
    cup, tag, prev = occ["cup"], occ["tag_id"], ctx["prev"]
    if ctx["moves"] is not None:
        before = ctx["moves"].get((cup, tag)) if tag else None
        if before is None:
            occ.update(ant_colony=occ["cup_colony"], ant_role=occ["cup_role"],
                       basis="not matched: no row in the moves table",
                       groups={g: NOT_KNOWN for g in ctx["groups"]})
            return
        same = [p for p in prev.get(before, []) if p["tag_id"] == tag]
        if same:
            _inherit(occ, same[0], f"moves table: in cup {before} before", before)
        else:
            occ.update(ant_colony=ctx["layout"][before]["colony"], ant_role=ctx["layout"][before]["role"],
                       groups=_by_cup(ctx["groups"], before),
                       basis=f"moves table: in cup {before} before", cup_before=before)
        return
    same = [p for p in prev.get(cup, []) if tag and p["tag_id"] == tag]
    if same:
        _inherit(occ, same[0], f"same cup and ID in {ctx['prev_label']}")
        return
    occ["groups"] = _by_cup(ctx["groups"], cup)
    if ctx["first"] and ctx["layout"][cup]["colony"]:
        occ.update(ant_colony=ctx["layout"][cup]["colony"], ant_role=ctx["layout"][cup]["role"],
                   basis="layout sheet" if tag else "layout sheet (no readable tag)")
    else:
        occ.update(ant_colony=occ["cup_colony"], ant_role=occ["cup_role"],
                   basis="cup's colony (not matched to an earlier ant)")


def _match_exchanges(rows):
    for occ in (o for o in rows if o["status"] == "swapped_in"):
        partners = [o for o in rows if o["status"] == "swapped_out" and occ["tag_id"]
                    and o["tag_id"] == occ["tag_id"] and o["cup"] != occ["cup"]]
        if len(partners) == 1:
            _inherit(occ, partners[0], f"exchange: came from cup {partners[0]['cup']}", partners[0]["cup"])
        else:
            why = "no readable tag" if not occ["tag_id"] else f"{len(partners)} candidates"
            occ.update(ant_colony=occ["cup_colony"], ant_role=occ["cup_role"],
                       groups={g: NOT_KNOWN for g in occ["groups"]},
                       basis=f"exchange partner not identified ({why})")


def _read_table(path, year):
    if Path(path).suffix.lower() == ".xlsx":
        return load_history_xlsx(path, year)
    return read_tsv(path)


def _per_block(round_blocks, layout, records_dir, groups):
    out, prev, prev_label, first = [], {}, "", True
    for blk in round_blocks:
        if not blk["cup_ids"]:
            # A gap in the census breaks the evidence for an adjacent-block match. A block before the
            # round's first census (round 5's test run) leaves the layout sheet to that first census.
            prev, prev_label = {}, blk["key"]
            continue
        rows = [_row(blk["key"], r, layout[int(r["cup"])], False)
                for r in read_tsv(Path(records_dir) / blk["cup_ids"]) if overlaps(r, blk.get("t0"), blk.get("t1"))]
        ctx = {"prev": prev, "prev_label": prev_label, "first": first, "layout": layout, "groups": groups,
               "moves": _moves(Path(records_dir) / blk["moves"]) if blk["moves"] else None}
        first = False
        for occ in rows:
            occ["groups"] = {g: NOT_KNOWN for g in groups}
        for occ in (o for o in rows if o["status"] != "swapped_in"):
            _match(occ, ctx)
        # The departing ant's colony and group must be resolved before its partner inherits them.
        _match_exchanges(rows)
        out.extend(rows)
        prev, prev_label = {}, blk["key"]
        for occ in rows:
            prev.setdefault(occ["cup"], []).append(occ)
    return out


def _stays(round_blocks, layout, records_dir, groups, year, visitors):
    """Rows of a table of stays per block. A visitor (a status in ``visitors``, an ant from another
    cup) is not given the group of the cup it visits."""
    out, tables = [], {}
    for blk in round_blocks:
        if not blk["cup_ids"]:
            continue
        if blk["cup_ids"] not in tables:
            tables[blk["cup_ids"]] = _read_table(Path(records_dir) / blk["cup_ids"], year)
        basis = "cup history" if Path(blk["cup_ids"]).suffix.lower() == ".xlsx" else "ant table"
        for r in tables[blk["cup_ids"]]:
            if not overlaps(r, blk.get("t0"), blk.get("t1")):
                continue
            occ = _row(blk["key"], r, layout[int(r["cup"])], True)
            occ.update(basis=basis, groups={g: NOT_KNOWN for g in groups} if occ["status"] in visitors
                       else _by_cup(groups, occ["cup"]))
            out.append(occ)
    return out


def occupants(round_blocks, layout, records_dir, groups, census="per_block", year=None, visitors=("escaped_in",)):
    """Occupant rows for the blocks of one round, in time order.

    ``round_blocks``: dicts with ``key``, ``cup_ids`` and ``moves`` (paths relative to
    ``records_dir``, may be empty) and the block's recording ``t0`` / ``t1`` (may be None).
    ``groups``: {grouping: {cup: group}} of the round. ``year``: the year of the times in a
    round-1 style history workbook. ``visitors``: statuses of an ant sitting in another cup's place.
    """
    if census == "stays":
        return _stays(round_blocks, layout, records_dir, groups, year, set(visitors))
    return _per_block(round_blocks, layout, records_dir, groups)

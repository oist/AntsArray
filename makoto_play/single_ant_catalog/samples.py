"""The ants in the analyses: how many ants each analysis used, per round and group, and per round over all of them.

Two catalog tables, both or neither (``count_samples.py`` writes them from the analyses' own per-ant tables):

``samples.tsv``, one row per analysis: ``id``, ``title``, ``made`` (YYYY-MM-DD), ``folder`` (below _records),
``tables`` (the per-ant tables the ants are counted from, ';'-separated, below _records), ``counted`` (what makes an
ant count as used) and ``source``.

``sample_ants.tsv``, one row per analysis, round and ant: ``analysis``, ``round``, ``group`` (empty when the analysis
compares no groups), ``ant`` (as the analysis names it) and ``individual`` (the same ant in every analysis and round:
the airflow set 2p reuses the round-2 ants and round 4 the round-3 ants, and they keep their earlier name).

An analysis counts the different individuals of a round; a round counts them over all its analyses; the total
counts every individual once, however many rounds it was in.
"""
from __future__ import annotations

import copy
import re
from pathlib import Path

from records import RecordError, read_tsv, spelled_path

ANALYSIS_COLUMNS = ["id", "title", "made", "folder", "tables", "counted", "source"]
ANT_COLUMNS = ["analysis", "round", "group", "ant", "individual"]
EMPTY = {"analyses": [], "rounds": {}, "total": {"ants": 0, "round_sum": 0}}


def _rows(path, need):
    rows = read_tsv(path)
    if rows and any(c not in rows[0] for c in need):
        raise RecordError(f"{Path(path).name}: needs the columns {need}")
    return rows


def _analyses(path, records):
    out = []
    for i, row in enumerate(_rows(path, ANALYSIS_COLUMNS), start=2):
        where = f"{Path(path).name} line {i} ({row['id']})"
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["made"]):
            raise RecordError(f"{where}: made must be YYYY-MM-DD, not {row['made']!r}")
        tables = [t for t in row["tables"].split(";") if t]
        missing = [p for p in [row["folder"], *tables] if not p or not spelled_path(records, p)]
        if not tables or missing:
            raise RecordError(f"{where}: not found below _records: {missing or 'no table named'}")
        out.append({**{c: row[c] for c in ANALYSIS_COLUMNS}, "tables": tables})
    ids = [a["id"] for a in out]
    if len(ids) != len(set(ids)):
        raise RecordError(f"{Path(path).name}: duplicate analysis ids")
    return out


def _ants(path, ids, rounds):
    """{(analysis, round): {individual: group}}, checked row by row."""
    seen, out = {}, {}
    for i, row in enumerate(_rows(path, ANT_COLUMNS), start=2):
        where = f"{Path(path).name} line {i}"
        if row["analysis"] not in ids:
            raise RecordError(f"{where}: unknown analysis {row['analysis']!r}")
        if row["round"] not in rounds:
            raise RecordError(f"{where}: unknown round {row['round']!r}")
        for col in ("ant", "individual"):
            if not row[col]:
                raise RecordError(f"{where}: empty {col}")
        key = (row["analysis"], row["round"], row["ant"])
        if key in seen:
            raise RecordError(f"{where}: ant {row['ant']!r} twice in {row['analysis']} round {row['round']} "
                              f"(first on line {seen[key]})")
        seen[key] = i
        ants = out.setdefault(key[:2], {})
        if ants.get(row["individual"], row["group"]) != row["group"]:
            raise RecordError(f"{where}: {row['individual']!r} is in two groups of {row['analysis']} "
                              f"round {row['round']}")
        ants[row["individual"]] = row["group"]
    return out


def _groups(ants):
    """[[group, n], ...] in the order of first appearance; [] when the analysis has no groups."""
    counts = {}
    for g in ants.values():
        counts[g] = counts.get(g, 0) + 1
    return [] if set(counts) == {""} else [[g or "no group", n] for g, n in counts.items()]


def summarize(analyses, ants, order):
    """The counts the page shows: per analysis and round, per round over all analyses, and in total."""
    out_analyses, per_round = [], {}
    for a in analyses:
        rounds = [{"round": rid, "n": len(ants[(a["id"], rid)]), "groups": _groups(ants[(a["id"], rid)])}
                  for rid in order if (a["id"], rid) in ants]
        if rounds:
            out_analyses.append({**a, "rounds": rounds})
        for rid in order:
            per_round.setdefault(rid, set()).update(ants.get((a["id"], rid), {}))
    rounds_out, earlier = {}, {}
    for rid in order:
        if not per_round.get(rid):
            continue
        also = [[e, len(per_round[rid] & inds)] for e, inds in earlier.items() if per_round[rid] & inds]
        rounds_out[rid] = {"n": len(per_round[rid]), "also_in": also}
        earlier[rid] = per_round[rid]
    everyone = set().union(*earlier.values()) if earlier else set()
    return {"analyses": out_analyses, "rounds": rounds_out,
            "total": {"ants": len(everyone), "round_sum": sum(r["n"] for r in rounds_out.values())}}


def load_samples(catalog, records, rounds, kept):
    """The analyses of ``samples.tsv`` with their ants of ``sample_ants.tsv``, counted over the ``kept`` rounds.
    ``rounds``: every round of the catalog, in its order (the rows of other rounds are checked, then dropped)."""
    a_path, n_path = Path(catalog) / "samples.tsv", Path(catalog) / "sample_ants.tsv"
    if not a_path.is_file() and not n_path.is_file():
        return copy.deepcopy(EMPTY)
    if not (a_path.is_file() and n_path.is_file()):
        raise RecordError("samples.tsv and sample_ants.tsv go together: one of them is missing")
    analyses = _analyses(a_path, records)
    ants = _ants(n_path, {a["id"] for a in analyses}, set(rounds))
    empty = [a["id"] for a in analyses if not any(k[0] == a["id"] for k in ants)]
    if empty:
        raise RecordError(f"sample_ants.tsv: no ants for {empty}")
    return summarize(analyses, ants, [r for r in rounds if r in kept])

'use strict';
/* Data, indexes and helpers shared by the timeline and the panel. */
const D = JSON.parse(document.getElementById('data').textContent);
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g,
  c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const NR = '<span class="muted">not recorded</span>';
const HOUR = 3600e3, DAY = 24 * HOUR, N_CUPS = 41;

/* Every time in the data is JST wall-clock. It is parsed as if it were UTC, so the
   viewer's own time zone never shifts anything. */
function T(s) {
  if (!s) return null;
  const m = /^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,3}))?)?/.exec(s);
  if (!m) return null;
  return Date.UTC(+m[1], m[2] - 1, +m[3], +m[4], +m[5], +(m[6] || 0), +((m[7] || '0').padEnd(3, '0')));
}
const pad = (n, w = 2) => String(n).padStart(w, '0');
function fmt(ms, style) {
  if (ms == null || !isFinite(ms)) return 'not recorded';
  const d = new Date(ms), Y = d.getUTCFullYear(), M = pad(d.getUTCMonth() + 1), Dd = pad(d.getUTCDate());
  const h = pad(d.getUTCHours()), mi = pad(d.getUTCMinutes()), s = pad(d.getUTCSeconds());
  if (style === 'full') return `${Y}-${M}-${Dd} ${h}:${mi}:${s}.${pad(d.getUTCMilliseconds(), 3)}`;
  if (style === 'sec') return `${Y}-${M}-${Dd} ${h}:${mi}:${s}`;
  if (style === 'short') return `${M}-${Dd} ${h}:${mi}`;
  if (style === 'day') return `${M}-${Dd}`;
  if (style === 'hm') return `${h}:${mi}`;
  return `${Y}-${M}-${Dd} ${h}:${mi}`;
}
const nf = n => (n == null ? 'not recorded' : Number(n).toLocaleString('en-US'));
const hours = (a, b) => (a == null || b == null ? null : (b - a) / HOUR);

/* ---------- indexes ---------- */
const ROUNDS = D.rounds;
const RBY = Object.fromEntries(ROUNDS.map(r => [r.round, r]));
const BLOCKS = D.blocks.map(b => {
  const f = b.facts || {}, s = f.session || {};
  return {...b, t0: T(f.frame0) ?? T(s.trigger), t1: T(f.last_frame) ?? T(s.stop)};
});
const BBY = Object.fromEntries(BLOCKS.map(b => [b.key, b]));
const EVENTS = D.events.map(e => ({...e, t0: T(e.start), t1: T(e.end)})).sort((a, b) => a.t0 - b.t0);
const OCC = D.occupants;
const ALL_CUPS = Array.from({length: N_CUPS}, (_, i) => i + 1);
for (const r of ROUNDS) {
  const bs = r.blocks.map(k => BBY[k]).filter(b => b && b.t0 != null && b.t1 != null);
  r.t0 = bs.length ? Math.min(...bs.map(b => b.t0)) : null;
  r.t1 = bs.length ? Math.max(...bs.map(b => b.t1)) : null;
  r.layout = Object.fromEntries(r.cups.map(c => [c.cup, c]));
  r.colonies = [...new Set(r.cups.map(c => c.colony))];
  r.nAnts = r.cups.reduce((n, c) => n + c.n_ants, 0);
  r.shared = r.nAnts > r.cups.length;   // some cups hold two ants or more (round 6)
}
const cupsChip = r => `${r.cups.length} cups${r.shared ? `, ${r.nAnts} ants` : ''}`;

const KIND = {
  setup: {label: 'set-up', color: 'var(--k-setup)', layer: 'manip'},
  manipulation: {label: 'manipulation', color: 'var(--k-manip)', layer: 'manip'},
  light: {label: 'light change', color: 'var(--k-light)', layer: 'light'},
  death: {label: 'death', color: 'var(--k-death)', layer: 'incid'},
  stopped: {label: 'stops / not read', color: 'var(--k-stopped)', layer: 'incid'},
  tag: {label: 'tag unreadable', color: 'var(--k-tag)', layer: 'incid'},
  escape: {label: 'escape', color: 'var(--k-escape)', layer: 'incid'},
  replacement: {label: 'replacement', color: 'var(--k-repl)', layer: 'incid'},
  exchange: {label: 'exchange', color: 'var(--k-repl)', layer: 'incid'},
  disturbance: {label: 'disturbance', color: 'var(--k-dist)', layer: 'incid'},
  observation: {label: 'observation', color: 'var(--k-obs)', layer: 'incid'},
  housing: {label: 'housing change', color: 'var(--k-housing)', layer: 'manip'},
  weak: {label: 'weak ant', color: 'var(--k-weak)', layer: 'incid'},
  recording: {label: 'recording problem', color: 'var(--k-rec)', layer: 'incid'},
  novideo: {label: 'no video', color: 'var(--k-rec)', layer: 'incid'},
};
const kindChip = k => `<span class="kind" style="background:${KIND[k].color}">${esc(KIND[k].label)}</span>`;
const evCups = e => (e.cups === 'all' ? ALL_CUPS : e.cups);
const touches = (e, cup) => e.cups === 'all' || e.cups.includes(cup);
const evAnt = e => (e.tag_id ? `, ID ${e.tag_id}` : '');
const cupsText = e => (e.cups === 'all' ? 'all cups' : e.cups.length ? `cup${e.cups.length > 1 ? 's' : ''} ${e.cups.join(', ')}${evAnt(e)}` : '');
function evWhen(e) {
  const a = fmt(e.t0, 'short');
  if (e.t1 == null) return a;
  return fmt(e.t1, 'day') === fmt(e.t0, 'day') ? `${a}–${fmt(e.t1, 'hm')}` : `${a} – ${fmt(e.t1, 'short')}`;
}

/* ---------- usable time of a cup ----------
   death and escape last until the next set-up or replacement in that cup (their end, if any, is
   the window in which they happened); stopped, tag, weak and novideo last until their end, or else
   the same. An excluded interval (exclude = 1) is unusable for every cup it names. A novideo
   window is missing data only: the ant stays in the analysis. The ant tables add a state per stay
   (statuses.tsv); in a round with a table of stays, a time no stay covers has no ant listed.
   A cup with two ants has one usable time per ant: an event that names a tag ID is of that ant alone. */
const COND = {death: 'gone', escape: 'gone', stopped: 'stopped', tag: 'notag', weak: 'weak', novideo: 'novideo'};
const UNTIL_END = new Set(['stopped', 'tag', 'weak', 'novideo']);
const CLOSERS = new Set(['setup', 'replacement']);
const PRIO = {unknown: 0, ok: 1, weak: 2, notag: 3, mixed: 4, stopped: 5, novideo: 6, empty: 7, gone: 8, excluded: 9};
const STATE_LABEL = {ok: 'usable', weak: 'use with care (weak ant, or flagged by the tag census)',
  notag: 'no readable tag (identify by cup)', mixed: "another cup's ant in the cup", stopped: 'stops / not read',
  novideo: 'no video (missing data; keep the ant)',
  empty: 'no ant listed (empty, or only a dead ant)', gone: 'dead or escaped', excluded: 'excluded (leave out)',
  unknown: 'no tag census'};
const stateLabel = (st, shared) => (shared && st === 'notag'
  ? "no readable tag (identify by cup, or in a cup of two by the other ant's tag)" : STATE_LABEL[st]);
/* Not the ant's condition: the cup map leaves these out; the usable-time bars show them. */
const NOT_ANT_STATES = new Set(['excluded', 'novideo']);

/* The events of a cup; with ``ant`` (a row of the ant table), without those of another ant of the cup. */
function cupConditions(rid, cup, ant = null) {
  const evs = EVENTS.filter(e => e.round === rid && touches(e, cup) && (!ant || !e.tag_id || e.tag_id === ant.tag_id));
  const out = [];
  for (const e of evs) {
    if (e.exclude) out.push({state: 'excluded', a: e.t0, b: e.t1 ?? e.t0, ev: e});
    const st = COND[e.kind];
    if (!st) continue;
    let b = (e.t1 != null && UNTIL_END.has(e.kind)) ? e.t1 : null;
    if (b == null) {
      // The replacement of one ant of a cup does not end the state of the other.
      const c = evs.find(x => x !== e && CLOSERS.has(x.kind) && x.t0 >= e.t0 && (!x.tag_id || !e.tag_id || x.tag_id === e.tag_id));
      b = c ? c.t0 : Infinity;
    }
    out.push({state: st, a: e.t0, b, ev: e});
  }
  return out;
}

const censusOf = bkey => OCC.filter(o => o.block === bkey);
const occOf = (bkey, cup) => OCC.filter(o => o.block === bkey && o.cup === cup);
/* The ants to look at one by one: the rows of a cup with two ants or more, else [null] (the cup as a whole). */
function antsOf(b, cup) {
  const occ = RBY[b.round].layout[cup].n_ants > 1 ? occOf(b.key, cup) : [];
  return occ.length ? occ : [null];
}
const statusState = s => (D.statuses[s] || {}).state || 'weak';
const statusText = s => (D.statuses[s] || {}).meaning || s;
/* What a time with no stay in the ant table means: no ant listed (round with a table of stays)
   or simply no census (no table for this block). */
const defaultState = b => (b.cup_ids && RBY[b.round].census === 'stays' ? 'empty' : 'unknown');

function cupSegments(b, cup, ant = null) {
  if (b.t0 == null || b.t1 == null) return [];
  const conds = cupConditions(b.round, cup, ant);
  const base = (ant ? [ant] : occOf(b.key, cup)).map(o => ({state: statusState(o.status),
    a: Math.max(b.t0, T(o.in_cup_from) ?? b.t0), b: Math.min(b.t1, T(o.in_cup_until) ?? b.t1)}));
  // The active stays and events are constant between cuts, so one sample determines each segment.
  const cuts = new Set([b.t0, b.t1]);
  for (const s of [...base, ...conds]) for (const t of [s.a, s.b]) if (t > b.t0 && t < b.t1) cuts.add(t);
  const pts = [...cuts].sort((x, y) => x - y), segs = [], dflt = defaultState(b);
  for (let i = 0; i + 1 < pts.length; i++) {
    const a = pts[i], z = pts[i + 1], mid = (a + z) / 2;
    let st = 'unknown', covered = false;
    for (const s of base) {
      if (s.a <= mid && mid < s.b) { covered = true; if (PRIO[s.state] > PRIO[st]) st = s.state; }
    }
    if (!covered) st = dflt;
    for (const s of conds) if (s.a <= mid && mid < s.b && PRIO[s.state] > PRIO[st]) st = s.state;
    if (segs.length && segs[segs.length - 1].state === st) segs[segs.length - 1].b = z;
    else segs.push({state: st, a, b: z});
  }
  return segs;
}
function cupWorst(b, cup, ant = null) {
  // The cup map summarizes the ant's condition. The usable-time bars show exclusions and missing video.
  let st = 'unknown';
  for (const s of cupSegments(b, cup, ant)) if (!NOT_ANT_STATES.has(s.state) && PRIO[s.state] > PRIO[st]) st = s.state;
  return st;
}

/* ---------- frames and chunks ---------- */
function frameAt(b, ms) {
  const f = b.facts || {};
  if (!f.frame0 || !f.ms_per_frame) return null;
  return Math.floor((ms - T(f.frame0)) / f.ms_per_frame);
}
const clockAt = (b, frame) => T(b.facts.frame0) + frame * b.facts.ms_per_frame;
function chunkFrames(b) {
  const p = (b.facts || {}).pipeline;
  return p && p.chunk_sec ? Math.round(p.chunk_sec * 24) : null;
}
function chunkRange(b) {
  const n = (((b.facts || {}).pipeline || {}).n_chunks || []).slice(-1)[0];
  return n ? `000–${pad(n - 1, 3)}` : null;
}
const inBlockTime = (e, b) => e.round === b.round && e.t0 < b.t1 && (e.t1 ?? e.t0) > b.t0;
const exclusionsOf = b => EVENTS.filter(e => e.exclude && inBlockTime(e, b));
const noVideoOf = b => EVENTS.filter(e => e.kind === 'novideo' && !e.exclude && inBlockTime(e, b));
const eventsOfBlock = b => EVENTS.filter(e => e.block === b.key ||
  (!e.block && e.round === b.round && e.t0 >= b.t0 && e.t0 <= b.t1));

/* ---------- record links, copy, CSV ---------- */
/* A copy for people without access to the records (package_page.py): the figures are inside, record files are
   named but not linked, and there are no server paths to copy. */
const STANDALONE = !!D.meta.standalone;
function srcHtml(text) {
  if (STANDALONE) return esc(text);
  const base = D.meta.link_base || '';
  // Only a path with its folder is a link (relative to _records); a bare file name in a sentence stays text.
  return esc(text).replace(/(_records\/)?([\w.-]+\/)+[\w.-]+\.(md|tsv|xlsx|png|npz|py)/g, m => {
    const rel = m.replace(/^_records\//, '');
    return `<a href="${esc(base + rel)}" target="_blank" rel="noopener">${m}</a>`;
  });
}
const srcLine = text => (text ? `<div class="src">Source: ${srcHtml(text)}</div>` : '');
function toast(msg) {
  const t = $('#toast'); t.textContent = msg; t.hidden = false;
  clearTimeout(toast.h); toast.h = setTimeout(() => { t.hidden = true; }, 1600);
}
function copyText(text) {
  const fallback = () => {
    const ta = document.createElement('textarea'); ta.value = text; document.body.appendChild(ta);
    ta.select(); const ok = document.execCommand('copy'); ta.remove();
    toast(ok ? 'Copied' : 'Could not copy: select the text and copy it by hand');
  };
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(text).then(() => toast('Copied'), fallback);
  } else fallback();
}
const copyRow = (label, text) => STANDALONE ? '' : `<div class="copyrow"><span class="muted" style="min-width:64px">${esc(label)}</span>`
  + `<span class="code">${esc(text)}</span><button class="btn small" data-copy="${esc(text)}">copy</button></div>`;

function csvCell(v) {
  let s = v == null ? '' : String(v);
  if (/^[=+\-@\t\r]/.test(s) && !/^-?\d/.test(s)) s = "'" + s;   // keep Excel from running text as a formula
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}
function downloadCsv(name, cols, rows) {
  const text = '﻿' + [cols.join(','), ...rows.map(r => cols.map(c => csvCell(r[c])).join(','))].join('\r\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], {type: 'text/csv;charset=utf-8'}));
  a.download = name; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
}
const CSV = {
  blocks: () => downloadCsv('single_ant_blocks.csv',
    ['key', 'block', 'round', 'phase', 'bucket_path', 'trigger_start_session_log', 'frame0_cam01_clock', 'ms_per_frame',
      'last_frame_cam01_clock', 'session_stop', 'frames_per_camera', 'cameras', 'chunks', 'aruco', 'sleap', 'hmats', 'note', 'source'],
    BLOCKS.map(b => {
      const f = b.facts || {}, s = f.session || {};
      return {...b, trigger_start_session_log: s.trigger, frame0_cam01_clock: f.frame0, ms_per_frame: f.ms_per_frame,
        last_frame_cam01_clock: f.last_frame, session_stop: s.stop, frames_per_camera: (f.frames || []).join(';'),
        cameras: f.n_cameras, chunks: chunkRange(b), aruco: f.aruco_status, sleap: f.sleap_status,
        hmats: b.hmats || 'not recorded'};
    })),
  events: () => downloadCsv('single_ant_events.csv',
    ['id', 'start', 'end', 'time_note', 'round', 'block', 'kind', 'cups', 'tag_id', 'description', 'exclude', 'source'],
    EVENTS.map(e => ({...e, cups: e.cups === 'all' ? 'all' : e.cups.join(';'), exclude: e.exclude ? 1 : 0}))),
  ants: () => downloadCsv('single_ant_ants.csv',
    ['round', 'block', 'cup', 'grid_row', 'grid_col', 'cup_colony', 'cup_role', 'tag_id', 'ant_colony', 'ant_role', 'basis',
      'status', 'status_meaning', 'in_cup_from', 'in_cup_until', 'cup_before', 'origin', 'groups', 'note', 'best_id', 'bin_share'],
    OCC.map(o => ({...o, status_meaning: statusText(o.status),
      groups: Object.entries(o.groups || {}).map(([k, v]) => `${k}=${v}`).join(';')}))),
};

/* ---------- state and URL hash ---------- */
const S = {view: null, layers: {light: true, manip: true, incid: false, proc: false}, shortcut: null, sel: null,
  pointerRound: null,   // the round card under the pointer
  shadedRound: null};   // the round whose span the timeline shows shaded (see drawShade)
function parseHash() {
  let h;
  try { h = decodeURIComponent(location.hash.replace(/^#/, '')); } catch (e) { return null; }   // a malformed link opens the overview
  const m = /^round([\w-]+?)(?:\/([\w-]+?))?(?:\/cup(\d+))?$/.exec(h);
  if (!m || !RBY[m[1]]) return null;
  let b = m[2] || null, c = m[3] ? +m[3] : null;
  if (b && /^cup\d+$/.test(b)) { c = +b.slice(3); b = null; }
  if (b && (!BBY[b] || BBY[b].round !== m[1])) b = null;
  if (c != null && !RBY[m[1]].layout[c]) c = null;
  return {r: m[1], b, c};
}
function hashOf(sel) {
  if (!sel) return '';
  return `#round${sel.r}${sel.b ? '/' + sel.b : ''}${sel.c ? '/cup' + sel.c : ''}`;
}
function go(sel) {
  const h = hashOf(sel);
  if (location.hash !== h) location.hash = h; else route();
}

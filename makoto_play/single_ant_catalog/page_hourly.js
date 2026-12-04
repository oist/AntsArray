'use strict';
/* Hourly rest of the cup's ant (rest series of the ArUco tag): one strip under each usable-time bar of a cup. */
const REST = D.rest || {views: [], entries: []};
const REST_COVERED = new Set(REST.views.flatMap(v => v.blocks));
/* The colours of the rest figures (rest_series_*.png), from 0 to 60 minutes per hour. */
const REST_STOPS = [[0xee, 0xe9, 0xf7], [0xb9, 0xa5, 0xe0], [0x7a, 0x55, 0xc0], [0x3d, 0x1f, 0x7d]];
const REST_OFF = {c: 'not used: the hour of the estimated cut-off or later', p: 'not used: less than half of the hour recorded',
  f: 'not used: tag read in less than 10 % of the hour', n: 'not used'};
const CUT_TEXT = {dead: 'dead', not_read: 'tag not read to the end'};
const CUT_MARK = {dead: '×', not_read: '○'};
const REST_NOTE = 'Rest on the floor = minutes per hour in which the cup\'s own tag is read and moves less than 2 mm/s; '
  + 'it is not sleep, and an ant up the wall is not counted. × and ○ are estimated from the tag reads alone and do not change '
  + 'the usable time above, which comes from the records.';

function restColor(v) {
  const x = Math.max(0, Math.min(1, v / 60)) * (REST_STOPS.length - 1), i = Math.min(Math.floor(x), REST_STOPS.length - 2);
  return `rgb(${REST_STOPS[i].map((a, k) => Math.round(a + (REST_STOPS[i + 1][k] - a) * (x - i))).join(',')})`;
}
const restOf = (b, cup) => REST.entries.filter(e => e.cup === cup && e.blocks.includes(b.key));
const cutText = e => `${CUT_TEXT[e.cut.kind]}, estimate from the tag: last walk ${fmt(T(e.cut.after), 'short')}`
  + (e.cut.still_from ? `, no movement from ${fmt(T(e.cut.still_from), 'short')}` : '');

/* Which ant the strip is, and whether the catalog lists the same ant in this cup and block. */
function restWho(b, e) {
  const occ = occOf(b.key, e.cup), ids = occ.map(o => (o.tag_id ? `ID ${o.tag_id}` : 'an ant with no readable tag'));
  let note = '', warn = false;
  if (!occ.length) { note = ': the catalog lists no ant here in this block; the analysis took this ID'; warn = true; }
  else if (!occ.some(o => o.tag_id === e.tag_id)) { note = `: the catalog lists ${ids.join(', ')} here`; warn = true; }
  const cut = e.cut && T(e.cut.after) < b.t0 ? ` · left out from before this block (${cutText(e)})` : '';
  return `<div class="rslabel${warn ? ' warn' : ''}">Rest, ID ${esc(e.tag_id)}${esc(note)}${esc(cut)}</div>`;
}

function restCells(b, e) {
  const span = b.t1 - b.t0, h0 = T(e.h0), out = [];
  for (let i = 0; i < e.flags.length; i++) {
    const s = h0 + i * HOUR, a = Math.max(s, b.t0), z = Math.min(s + HOUR, b.t1), fl = e.flags[i];
    if (z <= a || fl === '-') continue;
    const pos = `left:${(100 * (a - b.t0) / span).toFixed(3)}%;width:${(100 * (z - a) / span).toFixed(3)}%`;
    const when = `${fmt(s, 'short')}–${fmt(s + HOUR, 'hm')}, ID ${e.tag_id}`;
    out.push(fl === 'u'
      ? `<i style="${pos};background:${restColor(e.rest[i])}"${tipAttr(`${when}\nrest on the floor ${e.rest[i]} min/h\ntag not read ${e.unseen[i]} min/h`)}></i>`
      : `<i class="rs-off" style="${pos}"${tipAttr(`${when}\n${REST_OFF[fl] || REST_OFF.n}`)}></i>`);
  }
  return out.join('');
}

function cutMark(b, e) {
  const t = e.cut && T(e.cut.after);
  if (t == null || t < b.t0 || t > b.t1) return '';
  return `<b class="rscut" style="left:${(100 * (t - b.t0) / (b.t1 - b.t0)).toFixed(3)}%"`
    + `${tipAttr(`${cutText(e)}\nThe usable time above comes from the records only.`)}>${CUT_MARK[e.cut.kind]}</b>`;
}

function restStrip(b, cup) {
  if (!REST.views.length || b.t0 == null || b.t1 == null) return '';
  if (!REST_COVERED.has(b.key)) return '<div class="rsnone">Hourly rest: not computed for this block.</div>';
  const es = restOf(b, cup);
  if (!es.length) return `<div class="rsnone">Hourly rest: this cup is not in the analysis${STANDALONE ? '' : ' (its README says why)'}.</div>`;
  return es.map(e => `${restWho(b, e)}<div class="rsbar">${restCells(b, e)}${cutMark(b, e)}</div>`).join('');
}

/* Once under the bars of a cup, when at least one of its blocks has a strip. */
function restLegend(bs, cup) {
  if (!bs.some(b => b.t0 != null && b.t1 != null && restOf(b, cup).length)) return '';
  const src = REST.views.filter(v => bs.some(b => v.blocks.includes(b.key))).map(v => v.source);
  return `<div class="legend rslegend"><span>Hourly rest on the floor, min per hour:</span><span class="rsscale">0<i></i>60</span>
    <span><i class="rs-off"></i>not used (hover for why)</span><span><b class="rscut">×</b> dead · <b class="rscut">○</b> tag not read to the end: estimates</span></div>
    <p class="muted fignote">${esc(REST_NOTE)}</p>${srcLine([...new Set(src)].join('; '))}`;
}

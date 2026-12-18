'use strict';
/* The side panel, layer 2: a round. Shared pieces (event list, cup map) are used by page_detail.js. */
const COLONY_VARS = ['var(--c1)', 'var(--c2)', 'var(--c3)', 'var(--c4)', 'var(--c5)'];
const GROUP_COLORS = ['var(--g-a)', 'var(--g-b)', 'var(--c4)', 'var(--c2)', 'var(--c3)', 'var(--c5)'];
const groupColor = i => GROUP_COLORS[i % GROUP_COLORS.length];
const tint = (c, p = 45) => `color-mix(in srgb, ${c} ${p}%, var(--surface))`;
const roleText = r => (!r || r === '?' ? 'not given' : r);
/* Ring colour of a colony; a colony that is not one of the round's layout colonies (for example
   "unknown" or "#14 or #10-2" in the round-1 history) gets a neutral ring. */
const colonyVar = (r, c) => (r.colonies.includes(c) ? COLONY_VARS[r.colonies.indexOf(c) % COLONY_VARS.length] : 'var(--axis)');
const goAttr = sel => ` data-go="${esc(hashOf(sel))}" tabindex="0"`;
const STATE_VAR = {ok: 'ok', weak: 'weak', notag: 'notag', mixed: 'mixed', stopped: 'stop', novideo: 'novid', empty: 'empty', gone: 'gone', unknown: 'unk'};
const STATE_ORDER = ['ok', 'weak', 'notag', 'mixed', 'stopped', 'novideo', 'empty', 'gone', 'excluded', 'unknown'];
const antText = o => `ID ${o.tag_id || '(no readable tag)'}, ${o.ant_colony}${o.ant_role ? ' ' + o.ant_role : ''}`;

function statusChip(st) {
  if (st === 'complete') return '<span class="chip"><span class="dot" style="background:var(--good)"></span>complete</span>';
  if (st && st.startsWith('partial')) return `<span class="chip warn"><span class="dot" style="background:var(--warn)"></span>${esc(st)}</span>`;
  return `<span class="chip"><span class="dot" style="background:var(--axis)"></span>${esc(st || 'not recorded')}</span>`;
}
const cupLinks = (e, bkey) => (e.cups === 'all' ? 'all cups' : e.cups.length
  ? (e.cups.length > 1 ? 'cups ' : 'cup ') + e.cups.map(c => `<a${goAttr({r: e.round, b: bkey, c})}>${c}</a>`).join(', ') + esc(evAnt(e)) : '');

function eventList(evs, bkey) {
  if (!evs.length) return '<p class="muted">None recorded.</p>';
  return `<ul class="evlist">${evs.map(e => `<li class="${S.flash === e.id ? 'hl' : ''}" id="ev-${esc(e.id)}">
    <div class="when">${esc(evWhen(e))}${e.time_note ? `<div class="muted">${esc(e.time_note)}</div>` : ''}</div>
    <div>${kindChip(e.kind)}<span class="muted">${cupLinks(e, bkey || e.block || null)}</span>${e.exclude ? '<span class="excl">leave out</span>' : ''}
      <div>${esc(e.description)}</div>${srcLine(`${e.id}: ${e.source}`)}</div></li>`).join('')}</ul>`;
}

function cupLook(r, cup, opts) {
  if (opts.mode === 'group') {
    const names = Object.keys(opts.groups), g = names.find(n => opts.groups[n].cups.includes(cup.cup));
    return {fill: g ? tint(groupColor(names.indexOf(g)), 55) : 'var(--s-unk)', stroke: colonyVar(r, cup.colony),
      tip: `Cup ${cup.cup}: ${cup.colony}, ${roleText(cup.role)}\n${opts.grouping}: ${g || 'no group'}`};
  }
  const occ = occOf(opts.block.key, cup.cup), ants = antsOf(opts.block, cup.cup);
  if (ants.length > 1) {
    const states = ants.map(o => cupWorst(opts.block, cup.cup, o));
    return {fills: states.map(s => `var(--s-${STATE_VAR[s]})`), stroke: colonyVar(r, ants[0].ant_colony),
      tip: `Cup ${cup.cup}: ${ants.length} ants\n${ants.map((o, i) => `${antText(o)}: ${stateLabel(states[i], true)}`).join('\n')}`};
  }
  const st = cupWorst(opts.block, cup.cup);
  const who = occ.length ? occ.map(antText).join(', then ') : (defaultState(opts.block) === 'empty' ? 'no ant listed' : 'no tag census');
  return {fill: `var(--s-${STATE_VAR[st]})`, stroke: colonyVar(r, occ.length ? occ[occ.length - 1].ant_colony : cup.colony),
    tip: `Cup ${cup.cup}: ${who}\n${STATE_LABEL[st]}`};
}

/* The disc of a cup with several ants: one sector per ant in the order of the ant table (of two, the first is the left half). */
function sectors(cx, cy, rad, fills) {
  const at = i => { const a = Math.PI * (0.5 + 2 * i / fills.length); return `${(cx + rad * Math.cos(a)).toFixed(2)},${(cy + rad * Math.sin(a)).toFixed(2)}`; };
  return fills.map((f, i) => `<path class="half" d="M${cx},${cy} L${at(i)} A${rad},${rad} 0 0 1 ${at(i + 1)} Z" style="fill:${f}"/>`).join('');
}

function cupMap(r, opts) {
  const cell = 36, pad = 20, size = pad * 2 + cell * 8;
  const parts = [`<svg class="cupmap" viewBox="0 0 ${size} ${size}" width="${size}" height="${size}" role="img" aria-label="Cup map">`];
  for (const cup of r.cups) {
    const cx = pad + (cup.col - 1) * cell, cy = pad + (cup.row - 1) * cell, look = cupLook(r, cup, opts);
    parts.push(`<g class="cupdot${opts.sel === cup.cup ? ' sel' : ''}"${goAttr({r: r.round, b: opts.block ? opts.block.key : null, c: cup.cup})}`
      + ` role="button" aria-label="Cup ${cup.cup}"${tipAttr(look.tip + '\nClick for the cup')}>`
      + (look.fills ? sectors(cx, cy, 14, look.fills) : '')
      + `<circle class="c" cx="${cx}" cy="${cy}" r="14" style="fill:${look.fills ? 'none' : look.fill};stroke:${look.stroke}" stroke-width="3"/>`
      + `<text x="${cx}" y="${cy + 4}" text-anchor="middle" style="fill:var(--ink)">${cup.cup}</text></g>`);
  }
  parts.push('</svg>');
  const colonies = r.colonies.map(c => `<span><i style="background:var(--surface);border:3px solid ${colonyVar(r, c)};border-radius:50%"></i>${esc(c)}</span>`);
  return parts.join('') + `<div class="legend"><span class="muted">ring = colony${opts.mode === 'state' ? ' of the ant' : ''}:</span>${colonies.join('')}</div>`
    + `<p class="muted" style="font-size:12px">Grid row 1 at the top, column 1 at the left, as in the layout sheet.${
      opts.mode === 'state' && r.shared ? ' A cup drawn in two halves holds two ants, each half with the state of one of them (hover for which).' : ''}</p>`;
}

/* Legend of the cup states; with ``shown``, only those (always with "usable"). ``shared``: a round with cups of two ants. */
function stateLegend(shown, shared) {
  const keep = shown ? new Set(['ok', ...shown]) : null;
  return `<div class="legend">${STATE_ORDER.filter(s => !keep || keep.has(s))
    .map(s => `<span><i class="st-${s}"></i>${esc(stateLabel(s, shared))}</span>`).join('')}</div>`;
}

function groupingsHtml(r) {
  const names = Object.keys(r.groupings);
  if (!names.length) return `<h3>Cups</h3>${cupMap(r, {mode: 'group', groups: {}, grouping: 'groups'})}`;
  return names.map(name => {
    const groups = r.groupings[name];
    const legend = Object.entries(groups).map(([g, v], i) => `<li><span class="chip"><span class="dot" style="background:${groupColor(i)}"></span>${esc(g)}</span>
      ${v.cups.length} cups: ${esc(v.rule)}${srcLine(v.source)}</li>`).join('');
    return `<h3>Groups: ${esc(name)}</h3><ul class="notes" style="list-style:none;padding:0">${legend}</ul>${cupMap(r, {mode: 'group', groups, grouping: name})}`;
  }).join('');
}

function recordingsTable(bs) {
  const rows = bs.map(b => {
    const f = b.facts || {}, flags = exclusionsOf(b).length, gaps = noVideoOf(b).length, h = hours(b.t0, b.t1);
    return `<tr class="click"${goAttr({r: b.round, b: b.key})}><td><b>${esc(b.block)}</b><div class="muted">${esc(b.phase)}</div></td>
      <td class="num nw">${fmt(b.t0, 'short')} →<br>${fmt(b.t1, 'short')}<div class="muted">${h == null ? '' : h.toFixed(1) + ' h'}</div></td>
      <td>${statusChip(f.aruco_status)}</td><td>${statusChip(f.sleap_status)}</td>
      <td>${flags ? `<span class="chip crit">${flags} to leave out</span>` : ''}${gaps ? `<span class="chip warn">no video for some cups</span>` : ''}${figChip(b)}</td></tr>`;
  }).join('');
  return `<table><thead><tr><th>Block</th><th>Recorded (cam01 clock)</th><th>ArUco</th><th>SLEAP</th><th></th></tr></thead><tbody>${rows}</tbody></table>`;
}

function windowFrames(b, e) {
  // The clock of a frame is frame 0 + frame x mean interval; over a long block that runs about a second
  // ahead of the frame count, so the frames are kept within the block's frames.
  const last = Math.max(...((b.facts || {}).frames || [0])) - 1;
  const inBlock = fr => (fr == null ? null : Math.max(0, Math.min(fr, last)));
  const f0 = inBlock(frameAt(b, Math.max(e.t0, b.t0))), f1 = inBlock(frameAt(b, Math.min(e.t1 ?? e.t0, b.t1))), cf = chunkFrames(b);
  return f0 == null ? '' : ` = frames ${nf(f0)}–${nf(f1)}${cf ? ` (chunks ${pad(Math.floor(f0 / cf), 3)}–${pad(Math.floor(f1 / cf), 3)})` : ''}`;
}
const windowBox = (b, e, cls, what) => `<div class="${cls}"><b>${esc(b.block)}: ${what} ${esc(evWhen(e))}</b> (${esc(cupsText(e))})`
  + `${windowFrames(b, e)}<div>${esc(e.description)}</div>${srcLine(`${e.id}: ${e.source}`)}</div>`;
const exclusionLines = b => exclusionsOf(b).map(e => windowBox(b, e, 'critbox', 'leave out')).join('');
/* Missing data, not a leave-out: count the window as not observed (not as zero activity). */
const noVideoLines = b => noVideoOf(b).map(e => windowBox(b, e, 'warnbox', 'no video')).join('');
const NO_VIDEO_HOWTO = 'Keep these ants; treat the window as not observed: leave it out of rates and averages'
  + ' (do not count it as rest or as zero activity), and compare groups over the times seen for all of them.';

function roundUseBox(r, bs) {
  const hms = [...new Set(bs.map(b => b.hmats || ''))];
  const excl = bs.map(exclusionLines).join(''), gaps = bs.map(noVideoLines).join('');
  return `<div class="usebox"><h3>Use this data</h3>
    ${copyRow('records', `${D.meta.records_bucket}/${r.records_dir}/`)}
    <p><b>Identify an ant by:</b> ${esc(r.match_rule)}.</p>${srcLine(r.source)}
    <p><b>Layout sheet:</b> ${srcHtml(r.layout_path)} (one row per cup: colony, role${Object.keys(r.groupings).length ? ', group' : ''}).</p>
    ${r.census === 'stays' ? `<p><b>Ant table:</b> one row per stay of an ant in a cup, with the times it entered and left: ${[...new Set(bs.map(b => b.cup_ids).filter(Boolean))].map(srcHtml).join(', ') || NR}.</p>` : ''}
    ${excl ? `<p><b>Leave out:</b></p>${excl}` : '<p><b>Leave out:</b> no window recorded.</p>'}
    ${gaps ? `<p><b>No video</b> (missing data, not a leave-out). ${esc(NO_VIDEO_HOWTO)}</p>${gaps}` : ''}
    <p><b>Homography for the tags:</b> ${hms.map(h => (h ? srcHtml(h) : NR)).join('; ')}</p>
    <p><b>Before using a cup</b>, open it (click it on a map) for its usable time: deaths, escapes, unreadable tags and exchanges.</p></div>`;
}

function roundView(sel) {
  const r = RBY[sel.r], bs = r.blocks.map(k => BBY[k]);
  return `<h2>${esc(r.label)}</h2>
    <p class="muted">${fmt(r.t0, 'min')} → ${fmt(r.t1, 'min')} · ${bs.length} recordings · ${cupsChip(r)}</p>
    <p>${esc(r.purpose)}</p>${srcLine(r.source)}
    <h3>What was done</h3><ol class="notes">${r.notes.map(n => `<li>${esc(n.text)}${srcLine(n.source)}</li>`).join('')}</ol>
    <h3>Recordings</h3>${recordingsTable(bs)}
    ${roundClips(r)}${roundFigures(r)}${roundSamples(r)}${groupingsHtml(r)}${roundUseBox(r, bs)}`;
}

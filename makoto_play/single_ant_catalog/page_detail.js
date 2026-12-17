'use strict';
/* The side panel, layer 3: one block (recording) or one cup. */
const fact = (k, v) => `<dt>${esc(k)}</dt><dd>${v}</dd>`;
const base = p => (p ? String(p).split('/').pop() : '');

function checkMark(b, item) {
  const c = (b.checks || []).find(x => x.item === item);
  if (!c) return '';
  const what = c.matched ? `\nREADME value = ${c.matched}` : '';
  const which = c.matched && (item === 'start' || item === 'stop') ? ` <span class="muted">(README ${esc(c.readme)} = ${esc(c.matched)})</span>` : '';
  if (c.ok === true) return ` <span class="ok"${tipAttr(`Same as the round README: ${c.readme}${what}`)}>✓ README</span>${which}`;
  if (c.ok === false) return ` <span class="bad"${tipAttr(`README says: ${c.readme}`)}>✗ README differs</span>`;
  return ` <span class="muted"${tipAttr('The round README does not give this value')}>(not in README)</span>`;
}

function lengthText(b) {
  const f = b.facts || {}, frames = f.frames || [];
  const per = frames.length === 1 ? nf(frames[0]) : frames.length ? `differ between cameras: ${frames.map(nf).join(', ')}` : 'not recorded';
  return `${per} frames per camera · ${f.n_cameras || 0} grid cameras${f.global_cam ? ' + 1 overview camera' : ''}`;
}

function chunkText(b) {
  const f = b.facts || {}, cf = chunkFrames(b), rng = chunkRange(b);
  if (!rng || !cf) return NR;
  const n = f.pipeline.n_chunks.slice(-1)[0], last = Math.max(...(f.frames || [0])) - (n - 1) * cf;
  return `${rng} · ${nf(cf)} frames each (${nf(f.pipeline.chunk_sec)} s at a nominal 24 fps)${last > 0 && last !== cf ? `; the last has ${nf(last)}` : ''}`;
}

const CLOSE_TEXT = {true: 'every camera closed cleanly', false: 'not every camera closed cleanly', null: 'clean close not recorded'};
function healthText(f) {
  const lost = Object.entries(f.lost_pulses || {});
  const parts = [CLOSE_TEXT[f.clean_close == null ? null : f.clean_close],
    `${nf(f.missed_frames)} frames missed by the cameras`,
    lost.length ? `lost trigger pulses: ${lost.map(([c, n]) => `${c} ${n}`).join(', ')}` : 'no lost trigger pulses'];
  if (f.realign) parts.push('realigned (REALIGN.json)');
  if (f.frame_drops) parts.push('see FRAME_DROPS.json');
  return parts.join(' · ');
}

function modelsText(f) {
  const d = (f.pipeline || {}).detection || {};
  if (!d.sleap_model_instance) return NR;
  return `${esc(base(d.sleap_model_centroid))} + ${esc(base(d.sleap_model_instance))} · ${esc(d.sleap_module || '')}`
    + ` · at most ${esc(d.sleap_max_instances || '?')} instances per camera frame`;
}

function blockFacts(b) {
  const f = b.facts || {}, s = f.session || {};
  if (!b.facts) return `<p>${NR}: the block folder was not found when the page was built.</p>`;
  const ms = f.ms_per_frame;
  return `<dl class="facts">
    ${fact('Trigger start', `${esc(s.trigger || 'not recorded')} <span class="muted">(session log)</span>${checkMark(b, 'start')}`)}
    ${fact('Frame 0', `${esc(f.frame0)} <span class="muted">(cam01, PC1 clock)</span>${checkMark(b, 'frame 0 clock')}`)}
    ${fact('ms per frame', ms ? `${ms.toFixed(6)} <span class="muted">(cam01 mean; ${(1000 / ms).toFixed(4)} fps, not 24)</span>` : NR)}
    ${fact('Last frame', `${esc(f.last_frame || 'not recorded')} <span class="muted">(cam01 clock)</span>`)}
    ${fact('Session stop', `${esc(s.stop || 'not recorded')} <span class="muted">(session log)</span>${checkMark(b, 'stop')}`
      + (s.pc_stops && s.pc_stops.length ? `<div class="muted">PCs stopped: ${s.pc_stops.map(p => `${esc(p.pc)} ${esc(p.time.slice(11, 19))}`).join(', ')}</div>` : ''))}
    ${fact('Length', `${esc(lengthText(b))}${checkMark(b, 'frames per camera')}<div class="muted">${hours(b.t0, b.t1) == null ? '' : hours(b.t0, b.t1).toFixed(2) + ' h'}</div>`)}
    ${fact('Chunks', `${chunkText(b)}${checkMark(b, 'chunks')}`)}
    ${fact('Recorder health', esc(healthText(f)))}
    ${fact('ArUco', `${statusChip(f.aruco_status)} ${outputsText(f, 'aruco')}`)}
    ${fact('SLEAP', `${statusChip(f.sleap_status)} ${outputsText(f, 'sleap')}`)}
    ${fact('Detection models', modelsText(f))}
    ${fact('Homography', b.hmats ? srcHtml(b.hmats) : `${NR} <span class="muted">(not named in the README for this block)</span>`)}
    ${fact('Session notes', s.notes && s.notes.length ? s.notes.map(n => `${esc(n.time.slice(11, 19))} “${esc(n.text)}”`).join('<br>') : '<span class="muted">none</span>')}
    ${fact('Session mode', esc(s.mode || 'not recorded') + (f.n_session_logs > 1 ? ` <span class="bad">(${f.n_session_logs} session logs in the folder; only ${esc(s.file)} is shown)</span>` : ''))}
  </dl>`;
}

function outputsText(f, kind) {
  const o = f.outputs || {};
  if (!o.expected) return `<span class="muted">${nf(o[kind])} chunk outputs (expected number not recorded)</span>`;
  return `<span class="muted">${nf(o[kind])} of ${nf(o.expected)} chunks</span>`;
}

function pulseWarning(b) {
  const f = b.facts || {}, lost = Object.entries(f.lost_pulses || {});
  if (!lost.length && !f.realign && !f.frame_drops) return '';
  return `<div class="warnbox">Some cameras lost trigger pulses (${esc(lost.map(([c, n]) => `${c}: ${n}`).join(', ') || 'see REALIGN.json / FRAME_DROPS.json')}).
    On those cameras a file frame after the loss is the pulse number minus the frames lost, so the clock and chunk below can be off by that many frames.</div>`;
}

function converter(b) {
  if (!b.facts || !b.facts.frame0 || !b.facts.ms_per_frame) return '';
  return `<div class="conv"><label>clock (JST) <input data-conv="time" data-block="${esc(b.key)}" placeholder="${esc(fmt(b.t0, 'min'))}"></label>
    <span class="muted">→</span><span data-out="time">frame, chunk</span></div>
    <div class="conv"><label>frame <input data-conv="frame" data-block="${esc(b.key)}" placeholder="835123"></label>
    <span class="muted">→</span><span data-out="frame">clock</span></div>`;
}

/* 'HH:MM[:SS]' means the first such clock time within the block; a full date-time is taken as is. */
function blockTime(b, v) {
  const hmMatch = /^(\d{1,2}):(\d{2})(?::(\d{2}))?$/.exec(v);
  if (!hmMatch) return T(v);
  const ofs = ((+hmMatch[1] * 60 + +hmMatch[2]) * 60 + +(hmMatch[3] || 0)) * 1000;
  for (let d = Math.floor(b.t0 / DAY) * DAY; d <= b.t1; d += DAY) if (d + ofs >= b.t0 && d + ofs <= b.t1) return d + ofs;
  return Infinity;
}

function convert(input) {
  const b = BBY[input.dataset.block], out = input.closest('.conv').querySelector('[data-out]'), v = input.value.trim();
  const cf = chunkFrames(b), chunk = fr => (cf ? `, chunk ${pad(Math.floor(fr / cf), 3)}` : ', chunk size not recorded');
  if (!v) { out.textContent = input.dataset.conv === 'time' ? 'frame, chunk' : 'clock'; return; }
  if (input.dataset.conv === 'time') {
    const t = blockTime(b, v);
    if (t == null) { out.textContent = 'type YYYY-MM-DD HH:MM[:SS] or HH:MM[:SS]'; return; }
    const fr = isFinite(t) ? frameAt(b, t) : -1;
    out.textContent = fr < 0 || t > b.t1 ? 'outside this block' : `${fmt(t, 'sec')} = frame ${nf(fr)}${chunk(fr)}`;
  } else {
    const fr = Number(v.replace(/,/g, '')), n = Math.max(...((b.facts || {}).frames || [0]));
    out.textContent = !Number.isInteger(fr) ? 'type a frame number'
      : fr < 0 || fr >= n ? `outside this block (0–${nf(n - 1)})` : `${fmt(clockAt(b, fr), 'full')}${chunk(fr)}`;
  }
}

function censusNote(b) {
  const parts = [], stays = RBY[b.round].census === 'stays';
  if (b.cup_ids) parts.push(`${stays ? 'Ant table (one row per stay, for the whole round)' : 'Tag census'}: ${srcHtml(b.cup_ids)}`);
  else parts.push('<div class="warnbox">No ant table or tag census covers this block (not recorded). The cup colours below come from the events only.</div>');
  if (b.moves) parts.push(`<br>Cup after → cup before: ${srcHtml(b.moves)}`);
  return `<p style="font-size:13px">${parts.join('')}</p>`;
}

function blockUseBox(b, r) {
  const cf = chunkFrames(b), f = b.facts || {};
  return `<div class="usebox"><h3>Use this data</h3>
    ${copyRow('bucket', b.bucket_path)}${copyRow('Windows', b.win_path)}
    <p><b>Clock of a frame</b> = ${esc(f.frame0 || '?')} + frame × ${f.ms_per_frame ? f.ms_per_frame.toFixed(6) : '?'} ms (cam01, PC1 clock, JST).
      ${cf ? `Chunk = frame ÷ ${nf(cf)}, rounded down.` : ''} Detection outputs: <span class="code">data/</span>.</p>
    ${pulseWarning(b)}${converter(b)}
    ${exclusionLines(b) || '<p><b>Leave out:</b> no window recorded for this block.</p>'}
    ${noVideoOf(b).length ? `<p><b>No video</b> (missing data, not a leave-out). ${esc(NO_VIDEO_HOWTO)}</p>${noVideoLines(b)}` : ''}
    <p><b>Identify an ant by:</b> ${esc(r.match_rule)}.</p>
    <p><b>Session log</b> (trigger, stop, notes): <span class="code">${esc((f.session || {}).file || 'not recorded')}</span> in the block folder.</p></div>`;
}

function blockView(sel) {
  const b = BBY[sel.b], r = RBY[b.round];
  return `<h2>${esc(b.block)}</h2>
    <div class="chips"><span class="chip">${esc(r.label)}</span><span class="chip">${esc(b.phase)}</span></div>
    ${b.note ? `<p>${esc(b.note)}</p>` : ''}${srcLine(b.source)}
    ${exclusionLines(b)}${noVideoLines(b)}
    <h3>Recording</h3>${blockFacts(b)}
    ${blockFigures(b)}
    <h3>Events in this block</h3>${eventList(eventsOfBlock(b), b.key)}
    <h3>Cups in this block</h3>${censusNote(b)}${cupMap(r, {mode: 'state', block: b, sel: sel.c})}
    ${stateLegend(r.cups.flatMap(c => antsOf(b, c.cup).map(o => cupWorst(b, c.cup, o))), r.shared)}
    ${blockUseBox(b, r)}`;
}

/* ---------- cup ---------- */
const NOTE_MAX = 220;
function occNote(o) {
  if (!o.note) return '';
  const short = o.note.length > NOTE_MAX ? o.note.slice(0, NOTE_MAX - 1) + '…' : o.note;
  return `<div class="occnote"${o.note.length > NOTE_MAX ? tipAttr(o.note) : ''}>${esc(short)}</div>`;
}

function occRows(r, bs, cup) {
  return bs.map(b => {
    const occ = occOf(b.key, cup);
    if (!occ.length) {
      const why = censusOf(b.key).length ? (defaultState(b) === 'empty' ? 'no ant listed in this cup' : 'no row for this cup')
        : 'no ant table or tag census (not recorded)';
      return `<tr><td>${esc(b.block)}</td><td colspan="6" class="muted">${why}</td></tr>`;
    }
    return occ.map(o => `<tr class="click"${goAttr({r: r.round, b: b.key, c: cup})}><td class="nw">${esc(b.block)}</td>
      <td><b class="nw">${o.tag_id ? 'ID ' + esc(o.tag_id) : '<span class="muted">no readable tag</span>'}</b></td>
      <td>${esc(o.ant_colony)}${o.ant_role ? ' ' + esc(o.ant_role) : ''}<div class="muted" style="font-size:11.5px">${esc(o.basis)}</div></td>
      <td>${esc(Object.values(o.groups || {}).join(', ') || '-')}</td>
      <td><span class="nw"${tipAttr(statusText(o.status))}>${esc(o.status.replace(/_/g, ' '))}</span>${occNote(o)}</td>
      <td class="num">${o.in_cup_from && T(o.in_cup_from) > b.t0 + 60e3 ? 'from ' + esc(o.in_cup_from.slice(5, 19)) : ''}
        ${o.in_cup_until && T(o.in_cup_until) < b.t1 - 60e3 ? 'until ' + esc(o.in_cup_until.slice(5, 19)) : ''}</td>
      <td>${o.cup_before ? `cup ${o.cup_before}` : esc(o.origin || '')}</td></tr>`).join('');
  }).join('');
}

const antLabel = o => (o.tag_id ? `ID ${o.tag_id}` : 'ant with no readable tag');
/* One usable-time bar; in a cup of two ants one for each, with its ID above it. */
function usableBar(b, cup, ant) {
  const span = b.t1 - b.t0;
  const bar = cupSegments(b, cup, ant).map(s => `<i class="st-${s.state}" style="width:${(100 * (s.b - s.a) / span).toFixed(3)}%"`
    + `${tipAttr(`${ant ? antLabel(ant) + ': ' : ''}${stateLabel(s.state, !!ant)}\n${fmt(s.a, 'short')} – ${fmt(s.b, 'short')}`)}></i>`).join('');
  return `${ant ? `<div class="antlabel">${esc(antLabel(ant))}</div>` : ''}<div class="ubar">${bar}</div>`;
}

function usableBars(bs, cup) {
  return bs.map(b => {
    const bars = antsOf(b, cup).map(o => usableBar(b, cup, o)).join('');
    return `<div style="font-size:12.5px;margin-top:6px"><a${goAttr({r: b.round, b: b.key, c: cup})}>${esc(b.block)}</a>
      <span class="muted">${fmt(b.t0, 'short')} → ${fmt(b.t1, 'short')}</span></div>${bars}${restStrip(b, cup)}`;
  }).join('');
}

function cupKeys(bs, cup) {
  const seen = new Map();
  for (const b of bs) for (const o of occOf(b.key, cup)) {
    const key = o.tag_id ? `${o.ant_colony} + ID ${o.tag_id}` : `cup ${cup}, no readable tag (${o.ant_colony})`;
    if (!seen.has(key)) seen.set(key, []);
    seen.get(key).push(b.block);
  }
  return [...seen].map(([k, blocks]) => `<li><b>${esc(k)}</b> <span class="muted">in ${esc(blocks.join(', '))}</span></li>`).join('');
}

function cupView(sel) {
  const r = RBY[sel.r], cup = r.layout[sel.c], bs = r.blocks.map(k => BBY[k]);
  const groups = Object.entries(r.groupings).map(([name, gs]) => {
    const g = Object.keys(gs).find(k => gs[k].cups.includes(sel.c));
    return fact(`Group (${name})`, `${esc(g || 'no group')} <span class="muted">${g ? esc(gs[g].rule) : ''}</span>`);
  }).join('');
  const conds = cupConditions(r.round, sel.c).filter(c => c.state !== 'excluded');
  return `<h2>Cup ${sel.c} <span class="muted">· ${esc(r.label)}</span></h2>
    <dl class="facts">${fact('Grid', `row ${cup.row}, column ${cup.col}`)}${r.shared ? fact('Ants in the cup', cup.n_ants) : ''}${fact('Colony (layout sheet)', esc(cup.colony))}
      ${fact('Role', esc(roleText(cup.role)))}${groups}${cup.note ? fact('Layout note', esc(cup.note)) : ''}</dl>
    <h3>Who is in this cup</h3>
    <table><thead><tr><th>Block</th><th>Tag</th><th>Ant's colony</th><th${tipAttr('Group of the ant: by its cup, or after a move by its cup before')}>Group</th>
      <th>Tag census</th><th>In the cup</th><th>Came from</th></tr></thead>
      <tbody>${occRows(r, bs, sel.c)}</tbody></table>
    <h3>Usable time</h3>${usableBars(bs, sel.c)}${stateLegend(bs.flatMap(b => antsOf(b, sel.c).flatMap(o => cupSegments(b, sel.c, o).map(s => s.state))), cup.n_ants > 1)}${restLegend(bs, sel.c)}
    ${cupFigures(sel)}
    <h3>Events for this cup</h3>${eventList(EVENTS.filter(e => e.round === r.round && e.cups !== 'all' && touches(e, sel.c)), sel.b)}
    <div class="usebox"><h3>Use this data</h3>
      <p><b>Identify an ant by:</b> ${esc(r.match_rule)}. In this cup:</p><ul>${cupKeys(bs, sel.c) || '<li class="muted">no tag census</li>'}</ul>
      ${conds.length ? `<p><b>Not usable or doubtful:</b></p><ul>${conds.map(c => `<li>${c.ev.tag_id ? `ID ${esc(c.ev.tag_id)}: ` : cup.n_ants > 1 ? 'every ant of the cup: ' : ''}${esc(stateLabel(c.state, cup.n_ants > 1))} from ${esc(fmt(c.a, 'short'))}`
        + `${isFinite(c.b) ? ' to ' + esc(fmt(c.b, 'short')) : ' to the end of the round'} (${esc(c.ev.id)})</li>`).join('')}</ul>` : ''}
      <p class="muted">The bars apply the events above and the tag census; a window to leave out applies to every cup.</p></div>`;
}

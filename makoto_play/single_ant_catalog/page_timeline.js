'use strict';
/* The timeline: one SVG, drawn again on every change of view, layer, shortcut or selection. */
const TL = {padL: 6, padR: 6};
const axisSpan = () => ({a: T(D.meta.axis_start), b: T(D.meta.axis_end) + DAY});
const hm = s => { const [h, m] = s.split(':').map(Number); return (h * 60 + m) * 60e3; };
const tipAttr = text => ` data-tip="${esc(text)}"`;
const STATUS_COLOR = s => (s === 'complete' ? 'var(--good)' : s && s.startsWith('partial') ? 'var(--warn)' : 'var(--axis)');

function nightRects(x, a, b, y0, h) {
  const out = [];
  for (const L of D.lights) {
    const from = Math.max(T(L.from), a), until = Math.min(T(L.until), b);
    if (from >= until) continue;
    const label = L.mode === 'LD'
      ? `Night: lights off ${L.lights_off} – on ${L.lights_on} (${L.measured === 'yes' ? 'measured' : 'timer setting, not measured'})`
      : `${L.mode === 'DD' ? 'Constant darkness' : 'Constant light'} (${L.note})`;
    if (L.mode === 'DD') {
      out.push(`<rect x="${x(from)}" y="${y0}" width="${x(until) - x(from)}" height="${h}" style="fill:var(--dd)"${tipAttr(label)}/>`);
      continue;
    }
    if (L.mode !== 'LD') continue;
    for (let d = Math.floor(from / DAY) * DAY - DAY; d < until; d += DAY) {
      const n0 = Math.max(d + hm(L.lights_off), from), n1 = Math.min(d + DAY + hm(L.lights_on), until);
      if (n1 > n0) out.push(`<rect x="${x(n0)}" y="${y0}" width="${x(n1) - x(n0)}" height="${h}" style="fill:var(--night)"${tipAttr(label)}/>`);
    }
  }
  return out.join('');
}

function dayAxis(x, a, b, W, H) {
  const pxDay = (W - TL.padL - TL.padR) / ((b - a) / DAY);
  const step = [1, 2, 7, 14].find(s => s * pxDay >= 38) || 28;
  const out = ['<g class="tl-axis">'];
  for (let d = Math.ceil(a / DAY) * DAY; d <= b; d += DAY) {
    const i = Math.round(d / DAY);
    out.push(`<line x1="${x(d)}" x2="${x(d)}" y1="14" y2="${H}"/>`);
    if (i % step === 0) out.push(`<text x="${x(d) + 2}" y="11">${fmt(d, 'day')}</text>`);
  }
  if (pxDay > 120) {
    for (let t = Math.ceil(a / (6 * HOUR)) * 6 * HOUR; t <= b; t += 6 * HOUR) {
      if (t % DAY) out.push(`<text x="${x(t) + 2}" y="11" style="opacity:.6">${fmt(t, 'hm')}</text>`);
    }
  }
  out.push('</g>');
  return out.join('');
}

function shortcutMatch(b) {
  const sc = SHORTCUTS.find(s => s.key === S.shortcut);
  return sc ? sc.match(b) : null;
}

function blockShape(b, x, a, z, Y) {
  const x0 = x(Math.max(b.t0, a)), x1 = x(Math.min(b.t1, z)), w = Math.max(2, x1 - x0);
  const m = shortcutMatch(b), sel = S.sel && S.sel.b === b.key;
  const cls = ['tl-block', ROUNDS.indexOf(RBY[b.round]) % 2 ? 'r-odd' : '',
    sel ? 'sel' : '', m === true ? 'hl' : m === false ? 'dim' : ''].join(' ');
  const h = hours(b.t0, b.t1);
  const tip = `${b.block}  (${RBY[b.round].label})\n${b.phase}\n${fmt(b.t0, 'min')} → ${fmt(b.t1, 'min')}  (${h.toFixed(1)} h)\nClick for details`;
  const parts = [`<g class="${cls}" data-act="block" data-key="${esc(b.key)}" tabindex="0" role="button" aria-label="${esc(b.block)}"${tipAttr(tip)}>`,
    `<rect class="band" x="${x0}" y="${Y.block}" width="${w}" height="${Y.blockH}" rx="3"/>`];
  for (const e of exclusionsOf(b)) {
    // A window for every cup covers the band; one for some cups is a strip at its foot.
    const e0 = x(Math.max(e.t0, b.t0, a)), e1 = x(Math.min(e.t1 ?? e.t0, b.t1, z)), all = e.cups === 'all';
    const y = all ? Y.block : Y.block + Y.blockH - 6, h = all ? Y.blockH : 6;
    parts.push(`<rect x="${e0}" y="${y}" width="${Math.max(2, e1 - e0)}" height="${h}" fill="url(#hatch)"`
      + `${tipAttr(`Leave out ${evWhen(e)} (${cupsText(e)}): ${e.description}`)}/>`);
  }
  for (const e of noVideoOf(b)) {
    const e0 = x(Math.max(e.t0, b.t0, a)), e1 = x(Math.min(e.t1, b.t1, z));
    parts.push(`<rect x="${e0}" y="${Y.block + Y.blockH - 6}" width="${Math.max(2, e1 - e0)}" height="6" class="tl-novid"`
      + `${tipAttr(`No video ${evWhen(e)} (${cupsText(e)}), missing data: ${e.description}`)}/>`);
  }
  const label = w > 92 ? `R${b.round} · ${fmt(b.t0, 'day')}` : w > 40 ? fmt(b.t0, 'day') : '';
  if (label) parts.push(`<text x="${x0 + 5}" y="${Y.block + 16}">${esc(label)}</text>`);
  parts.push('</g>');
  return parts.join('');
}

function eventShape(e, x, a, z, y, layer) {
  const c = KIND[e.kind].color, x0 = x(Math.max(e.t0, a));
  const tip = `${KIND[e.kind].label}${e.exclude ? ' (leave out)' : ''} · ${evWhen(e)}${e.time_note ? ' (' + e.time_note + ')' : ''}`
    + `\n${cupsText(e)}\n${e.description.length > 260 ? e.description.slice(0, 257) + '…' : e.description}`;
  const parts = [`<g class="tl-ev" data-act="event" data-id="${esc(e.id)}" tabindex="0" role="button" aria-label="${esc(e.id)}"${tipAttr(tip)}>`];
  if (e.t1 != null && x(Math.min(e.t1, z)) - x0 > 3) {
    parts.push(`<rect x="${x0}" y="${y - 3}" width="${x(Math.min(e.t1, z)) - x0}" height="6" rx="2" style="fill:${c};opacity:.55"/>`);
  }
  if (layer === 'manip') parts.push(`<path d="M${x0 - 5},${y - 5} h10 l-5,9 z" style="fill:${c}"/>`);
  else parts.push(`<circle cx="${x0}" cy="${y}" r="4.5" style="fill:${c};stroke:var(--surface);stroke-width:1"/>`);
  parts.push('</g>');
  return parts.join('');
}

function eventRow(x, a, z, y, layer) {
  return EVENTS.filter(e => KIND[e.kind].layer === layer && e.t0 <= z && (e.t1 ?? e.t0) >= a && RBY[e.round])
    .map(e => eventShape(e, x, a, z, y, layer)).join('');
}

function procStrips(x, a, z, y) {
  return BLOCKS.filter(b => b.t0 != null && b.t1 != null && b.t1 >= a && b.t0 <= z).map(b => {
    const f = b.facts || {}, x0 = x(Math.max(b.t0, a)), w = Math.max(2, x(Math.min(b.t1, z)) - x0);
    return `<rect x="${x0}" y="${y}" width="${w}" height="3" style="fill:${STATUS_COLOR(f.aruco_status)}"${tipAttr(`${b.block}\nArUco: ${f.aruco_status || 'not recorded'}`)}/>`
      + `<rect x="${x0}" y="${y + 5}" width="${w}" height="3" style="fill:${STATUS_COLOR(f.sleap_status)}"${tipAttr(`${b.block}\nSLEAP: ${f.sleap_status || 'not recorded'}`)}/>`;
  }).join('');
}

/* The round under the pointer or the keyboard focus in the round cards (shadeTarget): its span, from the
   start of its first recording to the end of its last, shaded over the timeline. It has its own slot
   (#tlshade), drawn last over the bands, and a change of round redraws only that slot, so the focus on a
   timeline element survives. Clicks and tooltips pass through it (pointer-events: none in page.css). */
let TL_GEOM = null;   // the timeline as last drawn: {x, a, z, H}
function drawShade(rid) {
  S.shadedRound = rid;
  const slot = document.getElementById('tlshade');
  if (slot && TL_GEOM) slot.innerHTML = roundShade(rid, TL_GEOM);
}
function roundShade(rid, {x, a, z, H}) {
  const r = rid == null ? null : RBY[rid];
  if (!r || r.t0 == null || r.t1 == null || r.t1 < a || r.t0 > z) return '';
  const x0 = x(Math.max(r.t0, a)), x1 = x(Math.min(r.t1, z));
  const edges = [r.t0 >= a ? x0 : null, r.t1 <= z ? x1 : null].filter(v => v != null)
    .map(v => `<line x1="${v}" x2="${v}" y1="0" y2="${H}"/>`);
  return `<g class="tl-roundshade" data-round="${esc(r.round)}"><rect x="${x0}" y="0" width="${Math.max(2, x1 - x0)}" height="${H}"/>`
    + `${edges.join('')}</g>`;
}

function renderTimeline() {
  const host = $('#tl'), W = Math.max(560, host.clientWidth), {a, b} = S.view;
  const x = t => TL.padL + (t - a) / (b - a) * (W - TL.padL - TL.padR);
  const Y = {manip: 22, block: 32, blockH: 24};
  Y.proc = Y.block + Y.blockH + 3;
  Y.incid = Y.proc + (S.layers.proc ? 12 : 0) + 10;
  const H = Y.incid + (S.layers.incid ? 12 : 0);
  const parts = ['<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
    + '<rect width="6" height="6" fill="rgba(255,255,255,.6)"/><line x1="0" y1="0" x2="0" y2="6" style="stroke:var(--crit)" stroke-width="3"/></pattern></defs>'];
  if (S.layers.light) parts.push(nightRects(x, a, b, 14, H - 14));
  parts.push(dayAxis(x, a, b, W, H));
  parts.push(BLOCKS.filter(k => k.t0 != null && k.t1 != null && k.t1 >= a && k.t0 <= b).map(k => blockShape(k, x, a, b, Y)).join(''));
  if (S.layers.manip) parts.push(eventRow(x, a, b, Y.manip, 'manip'));
  if (S.layers.proc) parts.push(procStrips(x, a, b, Y.proc));
  if (S.layers.incid) parts.push(eventRow(x, a, b, Y.incid, 'incid'));
  parts.push('<g id="tlshade"></g>');
  host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="Timeline of recordings and events">${parts.join('')}</svg>`;
  TL_GEOM = {x, a, z: b, H};
  drawShade(shadeTarget());
  const whole = axisSpan();
  $('#tlrange').textContent = `${fmt(a, 'short')} – ${fmt(b, 'short')}`;
  $('#tlall').hidden = a === whole.a && b === whole.b;
  renderLegend();
}

function renderLegend() {
  const sw = (style, text) => `<span><i style="${style}"></i>${esc(text)}</span>`;
  const out = [sw('background:color-mix(in srgb,var(--info) 55%,var(--surface));border:1px solid var(--info)', 'recording (block)'),
    sw('background:repeating-linear-gradient(45deg,var(--crit) 0 3px,#fff 3px 6px)', 'leave out (full height: all cups; strip: some cups)'),
    sw('background:var(--s-novid)', 'no video for some cups (missing data)')];
  if (S.layers.light) {
    out.push(sw('background:var(--night);border:1px solid var(--axis)', 'night (hover: measured or timer setting)'),
      sw('background:var(--dd);border:1px solid var(--axis)', 'constant darkness'),
      sw('background:none;border:1px dashed var(--axis)', 'no shading = light not recorded'));
  }
  if (S.layers.manip) {
    out.push(sw('background:var(--k-manip)', 'manipulation / set-up'), sw('background:var(--k-housing)', 'housing change'));
  }
  if (S.layers.incid) {
    for (const k of ['death', 'weak', 'stopped', 'tag', 'escape', 'replacement', 'disturbance', 'recording', 'observation']) {
      out.push(sw(`background:${KIND[k].color};border-radius:50%`, KIND[k].label + (k === 'replacement' ? ' / exchange' : '')));
    }
  }
  if (S.layers.proc) {
    out.push(sw('background:var(--good)', 'processed (upper strip ArUco, lower SLEAP)'),
      sw('background:var(--warn)', 'partly'), sw('background:var(--axis)', 'not started'));
  }
  $('#tllegend').innerHTML = out.join('');
}

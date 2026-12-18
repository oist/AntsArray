'use strict';
/* Page set-up: shortcuts, layers, search, cards, routing, tooltips. */
const SHORTCUTS = [
  {key: 'baseline', label: 'Baseline nights', info: 'Blocks whose nights serve as an untreated baseline.',
    match: b => b.shortcuts.includes('baseline')},
  {key: 'ld_dd', label: 'LD → DD', info: 'Blocks around a switch from light-dark to constant darkness.',
    match: b => b.shortcuts.includes('ld_dd')},
  {key: 'pert', label: 'Before / after a perturbation', info: 'Blocks before, during and after a manipulation of the ants.',
    match: b => b.shortcuts.some(s => s.startsWith('pert_'))},
  {key: 'care', label: 'Leave-out windows & incidents', info: 'Blocks with a window to leave out, cups without video, or a death, escape, weak ant or ant that stops.',
    match: b => exclusionsOf(b).length > 0 || noVideoOf(b).length > 0
      || eventsOfBlock(b).some(e => ['death', 'escape', 'stopped', 'weak'].includes(e.kind))},
];
const PERT_ROLE = {pert_before: 'before', pert_during: 'during', pert_after: 'after'};
const LAYERS = [['light', 'Light / dark'], ['manip', 'Manipulations'], ['incid', 'Incidents'], ['proc', 'Processing status']];

function renderShortcuts() {
  const sc = SHORTCUTS.find(s => s.key === S.shortcut);
  const btns = SHORTCUTS.map(s => `<button class="btn${S.shortcut === s.key ? ' on' : ''}" data-sc="${s.key}" aria-pressed="${S.shortcut === s.key}">${esc(s.label)}</button>`);
  let info = '';
  if (sc) {
    const hits = BLOCKS.filter(sc.match);
    const items = hits.map(b => {
      const role = b.shortcuts.map(x => PERT_ROLE[x]).filter(Boolean);
      return `<a${goAttr({r: b.round, b: b.key})}>${esc(b.block)}</a>${sc.key === 'pert' && role.length ? ` <span class="muted">(${esc(role.join(', '))})</span>` : ''}`;
    });
    info = `<div class="info">${esc(sc.info)} ${hits.length ? `${hits.length} block${hits.length > 1 ? 's' : ''}: ${items.join(', ')}` : '<b>None in the rounds on this page.</b>'}</div>`;
  }
  $('#shortcuts').innerHTML = `<span class="lbl">Find blocks for:</span>${btns.join('')}${info}`;
}

function renderLayers() {
  $('#layers').innerHTML = LAYERS.map(([k, label]) =>
    `<label><input type="checkbox" data-layer="${k}"${S.layers[k] ? ' checked' : ''}> ${esc(label)}</label>`).join('');
}

function renderCards() {
  const sc = SHORTCUTS.find(s => s.key === S.shortcut);
  $('#rounds').innerHTML = ROUNDS.map(r => {
    const bs = r.blocks.map(k => BBY[k]), excl = new Set(bs.flatMap(b => exclusionsOf(b).map(e => e.id))).size;
    const dim = sc && !bs.some(sc.match) ? ' dim' : '', sel = S.sel && S.sel.r === r.round ? ' sel' : '';
    return `<button class="card rcard${dim}${sel}" data-round="${esc(r.round)}"${goAttr({r: r.round})}>
      <div class="rt"><b>${esc(r.label)}</b><span class="muted num">${fmt(r.t0, 'day')} → ${fmt(r.t1, 'day')}</span></div>
      <div class="purpose">${esc(r.purpose)}</div>
      <div class="chips"><span class="chip">${cupsChip(r)}</span><span class="chip">${bs.length} recordings</span>${samplesChip(r)}${clipsChip(r)}
        ${r.manipulations ? `<span class="chip"><span class="dot" style="background:var(--k-manip)"></span>${esc(r.manipulations)}</span>` : ''}
        ${excl ? `<span class="chip crit">${excl} window${excl > 1 ? 's' : ''} to leave out</span>` : ''}</div></button>`;
  }).join('');
}

/* The round card under the mouse pointer, or else the one with the keyboard focus, has its span shaded on
   the timeline (drawShade). The focus a mouse click leaves on a card does not count (:focus-visible), nor
   does a tap (no hover; its emulated hover would stay). Asked afresh at every drawing of the timeline, so a
   card replaced by renderCards leaves no stale focus shade. ``focused``: the element that has or gets the
   focus (null while it leaves the cards). */
function shadeTarget(focused = document.activeElement) {
  return S.pointerRound ?? (focused && focused.matches('.rcard:focus-visible') ? focused.dataset.round : null);
}
function updateShade(focused) {
  const rid = shadeTarget(focused);
  if (rid !== S.shadedRound) drawShade(rid);
}
function onCardsPointer(ev) {
  if (ev.pointerType !== 'mouse') return;
  const card = ev.type === 'pointerleave' ? null : ev.target.closest('.rcard');
  S.pointerRound = card ? card.dataset.round : null;
  updateShade();
}

function renderFoot() {
  const m = D.meta;
  $('#foot').innerHTML = `Built ${esc(m.generated)} JST by ${esc(m.generator)}. Sources: the curated tables in
    <span class="code">_records/catalog/</span> (transcribed from the round READMEs; every statement carries its source, see "sources" in the panel),
    the round records (layout sheets, ant tables <span class="code">cup_tag_ids_*.tsv</span>, the round-1 cup history) and, for each block, the camera
    sidecars, the session log and the file names in <span class="code">data/</span>; for the earlier tests, the video names and the small files named
    there. ${STANDALONE ? 'In this copy the figures are included; the record files named as sources and the video clips are not.'
    : `Links to record files are relative to <span class="code">${esc(m.records_bucket)}/</span>.`} Where a value has no record the page says <i>not recorded</i>.`;
  if (STANDALONE) $('.sub').insertAdjacentHTML('beforeend', ` <span class="muted">Copy of the catalog as of ${esc(m.generated)}.</span>`);
  if (m.mock) {
    $('#mockbar').hidden = false;
    $('#mockbar').textContent = `Draft for review (${ROUNDS.map(r => r.label).join(', ')}): not yet published.`;
  }
}

/* ---------- earlier tests (folded) ---------- */
function camRange(cams) {
  const nums = [...new Set(cams.filter(c => /^cam\d+$/.test(c)).map(c => +c.slice(3)))].sort((a, b) => a - b), out = [];
  for (let i = 0; i < nums.length; i++) {
    let j = i;
    while (j + 1 < nums.length && nums[j + 1] === nums[j] + 1) j++;
    out.push(j > i ? `cam${pad(nums[i])}-${pad(nums[j])}` : `cam${pad(nums[i])}`);
    i = j;
  }
  const other = [...new Set(cams.filter(c => !/^cam\d+$/.test(c)).map(c => c || 'unnamed'))];
  return esc([...out, ...other].join(', '));
}
function groupBy(videos, key) {
  const m = new Map();
  for (const v of videos) { const k = key(v); if (!m.has(k)) m.set(k, []); m.get(k).push(v.camera); }
  return [...m];
}
function earlierRecording(rec) {
  const vids = rec.videos;
  const starts = groupBy(vids, v => (v.start || 'not in the name').slice(0, 16));
  const frames = groupBy(vids, v => (v.frames == null ? 'no frame-count file' : nf(v.frames)));
  const c = rec.conditions, listed = vids.filter(v => v.condition);
  let cond = NR;
  if (c && !listed.length) {
    cond = `<span class="bad">conditions.txt here (it names ${esc(c.names)}) has no line for any of these videos</span>`;
  } else if (c) {
    cond = groupBy(listed, v => v.condition).map(([k, cs]) => `${esc(k)}: ${camRange(cs)}`).join('; ');
    const missing = vids.filter(v => !v.condition);
    if (missing.length) cond += `<div class="muted">no line in conditions.txt for ${camRange(missing.map(v => v.camera))}</div>`;
    if (!c.names_this_folder) cond += `<div class="bad">the file names ${esc(c.names)}</div>`;
  }
  const same = (D.same_recordings || []).filter(p => p.a === rec.rel || p.b === rec.rel)
    .map(p => `<div class="warnbox">Same cameras and start times as <span class="code">${esc(p.a === rec.rel ? p.b : p.a)}</span>${p.sizes_equal ? ', and the same file sizes: most likely a copy' : ' (file sizes differ)'}.</div>`).join('');
  const o = rec.outputs;
  return `<tr><td><span class="code">${esc(rec.rel)}</span>${same}</td>
    <td class="num">${starts.map(([s, cs]) => `${esc(s)}${starts.length > 1 ? ` <span class="muted">(${camRange(cs)})</span>` : ''}`).join('<br>')}</td>
    <td>${camRange(vids.map(v => v.camera))}</td>
    <td class="num">${frames.map(([n, cs]) => `${esc(n)}${frames.length > 1 ? ` <span class="muted">(${camRange(cs)})</span>` : ''}`).join('<br>')}</td>
    <td class="num">SLEAP ${nf(o.slp)} .slp / ${nf(o.sleap_h5)} h5 · ArUco ${nf(o.aruco_h5)}</td><td>${cond}</td></tr>`;
}
function earlierCard(e) {
  const f = e.facts;
  const body = !f ? `<p>${NR}: the folder was not found when the page was built.</p>`
    : `<table><thead><tr><th>Recording (folder)</th><th>Start (video names)</th><th>Cameras</th><th>Frames per camera</th>
        <th>Detection outputs</th><th>Condition per video</th></tr></thead><tbody>${f.recordings.map(earlierRecording).join('')}</tbody></table>
       <p class="muted" style="font-size:12px">Other contents: ${[...f.other_dirs, ...Object.entries(f.other_files).map(([x, n]) => `${n} ${x} file${n > 1 ? 's' : ''}`)].map(esc).join(', ') || 'none'}.</p>`;
  return `<div class="card etest" id="earlier-${esc(e.folder)}"><h3>${esc(e.label)} <span class="muted code">${esc(e.folder)}</span></h3>
    <p>${esc(e.note)}</p><div class="src" style="display:block">Source: <span class="code">${esc(e.source)}</span></div>
    ${copyRow('bucket', `${D.meta.single_ants_bucket}/${e.folder}`)}${body}</div>`;
}
function renderEarlier() {
  const E = D.earlier || [];
  if (!E.length) { $('#earlier').innerHTML = ''; return; }
  const starts = E.flatMap(e => (e.facts ? e.facts.recordings.map(r => r.start).filter(Boolean) : [])).sort();
  const span = starts.length ? ` (recordings from ${starts[0].slice(0, 10)} to ${starts[starts.length - 1].slice(0, 10)})` : '';
  $('#earlier').innerHTML = `<details class="earlier"><summary>Earlier tests: ${E.length} folders${esc(span)}</summary>
    <div class="warnbox">These folders have no sidecars, session logs or README. What was in the arenas and what was done is recorded only
      where a note below says so. Start times come from the video names (the clock of the recording PC); the frame rate is not recorded.</div>
    ${E.map(earlierCard).join('')}</details>`;
}

/* ---------- search ---------- */
function searchHits(q) {
  q = q.trim().toLowerCase();
  if (!q) return [];
  const out = [];
  const date = /^(?:(\d{4})-?)?(\d{1,2})-(\d{1,2})$/.exec(q) || /^(\d{4})(\d{2})(\d{2})$/.exec(q);
  if (date) {
    const whole = axisSpan(), years = date[1] ? [+date[1]] : [new Date(whole.a).getUTCFullYear(), new Date(whole.b).getUTCFullYear()];
    const days = years.map(y => Date.UTC(y, date[2] - 1, +date[3]));
    const d0 = days.find(d => d >= whole.a && d < whole.b) ?? days[0];
    for (const b of BLOCKS) if (b.t0 < d0 + DAY && b.t1 > d0) out.push({go: {r: b.round, b: b.key}, text: `${b.block}`, sub: `${RBY[b.round].label}, ${b.phase}`});
    for (const e of EVENTS) if (e.t0 >= d0 && e.t0 < d0 + DAY) out.push({go: {r: e.round, b: e.block || null}, ev: e.id, text: `${fmt(e.t0, 'short')} ${KIND[e.kind].label}`, sub: e.description});
    return out;
  }
  const cup = /^(?:cup|c)\s*(\d+)$/.exec(q), id = /^(?:id|tag)\s*(\d+)$/.exec(q), num = /^\d+$/.test(q) ? +q : null;
  const idq = id ? id[1] : num != null ? String(num) : null;
  if (idq) {
    const seen = new Set();
    for (const o of OCC) {
      if (o.tag_id !== idq) continue;
      const k = `${o.round}|${o.ant_colony}|${o.block}|${o.cup}`;
      if (seen.has(k)) continue;
      seen.add(k);
      out.push({go: {r: o.round, b: o.block, c: o.cup}, text: `ID ${o.tag_id} (${o.ant_colony}): cup ${o.cup}`, sub: `${RBY[o.round].label}, ${BBY[o.block].block}`});
    }
  }
  const c = cup ? +cup[1] : (!id && num >= 1 && num <= N_CUPS ? num : null);
  if (c) {
    for (const r of ROUNDS) if (r.layout[c]) out.push({go: {r: r.round, c}, text: `Cup ${c} in ${r.label}`, sub: `${r.layout[c].colony}, ${roleText(r.layout[c].role)}`});
  }
  if (!out.length && q.length >= 3) {
    for (const e of EVENTS) if (e.description.toLowerCase().includes(q)) out.push({go: {r: e.round, b: e.block || null}, ev: e.id, text: `${fmt(e.t0, 'short')} ${KIND[e.kind].label}`, sub: e.description});
  }
  return out;
}

function renderSearch() {
  const q = $('#q').value, box = $('#qres'), hits = searchHits(q).slice(0, 40);
  if (!q.trim()) { box.hidden = true; return; }
  box.innerHTML = hits.length ? hits.map(h => `<button data-go="${esc(hashOf(h.go))}"${h.ev ? ` data-flash="${esc(h.ev)}"` : ''}>${esc(h.text)}`
    + `<div class="muted" style="font-size:12px">${esc(h.sub.length > 120 ? h.sub.slice(0, 117) + '…' : h.sub)}</div></button>`).join('')
    : '<div class="none">Nothing found. Try a date (11-18), a cup (cup 12) or a tag ID (ID 81).</div>';
  box.hidden = false;
}

/* ---------- routing ---------- */
function renderPanel(sel) {
  const r = RBY[sel.r], crumbs = [`<a${goAttr({r: sel.r})}>${esc(r.label)}</a>`];
  if (sel.b) crumbs.push(`<a${goAttr({r: sel.r, b: sel.b})}>${esc(BBY[sel.b].block)}</a>`);
  if (sel.c) crumbs.push(`<span>cup ${sel.c}</span>`);
  $('#crumbs').innerHTML = crumbs.join('<span class="muted">›</span>');
  $('#pbody').innerHTML = sel.c ? cupView(sel) : sel.b ? blockView(sel) : roundView(sel);
  const flash = S.flash && document.getElementById('ev-' + S.flash);
  if (flash) flash.scrollIntoView({block: 'center'}); else $('#pbody').scrollTop = 0;
  document.body.classList.add('panel-open');
  $('#panel').setAttribute('aria-hidden', 'false');
}

function route() {
  const sel = parseHash();
  closeFigure();
  S.sel = sel;
  $('#tip').hidden = true;
  if (sel) {
    const r = RBY[sel.r];
    if (S.zoomRound !== sel.r && r.t0 != null) {
      const padT = Math.max(6 * HOUR, (r.t1 - r.t0) * 0.06);
      S.view = {a: r.t0 - padT, b: r.t1 + padT};
      S.zoomRound = sel.r;
    }
    renderPanel(sel);
  } else {
    document.body.classList.remove('panel-open');
    $('#panel').setAttribute('aria-hidden', 'true');
  }
  S.flash = null;
  renderCards();
  renderTimeline();
}

/* ---------- events ---------- */
function onClick(ev) {
  const t = ev.target;
  const fig = t.closest('[data-fig]');
  if (fig && !t.closest('a')) { openFigure(fig.dataset.fig, $$('[data-fig]', fig.closest('.figs')).map(e => e.dataset.fig)); return; }
  const sc = t.closest('[data-sc]');
  if (sc) { S.shortcut = S.shortcut === sc.dataset.sc ? null : sc.dataset.sc; renderShortcuts(); renderCards(); renderTimeline(); return; }
  const cp = t.closest('[data-copy]');
  if (cp) { copyText(cp.dataset.copy); return; }
  const csv = t.closest('[data-csv]');
  if (csv) { CSV[csv.dataset.csv](); t.closest('details').open = false; return; }
  const act = t.closest('[data-act]');
  if (act) {
    if (act.dataset.act === 'block') { const b = BBY[act.dataset.key]; go({r: b.round, b: b.key}); return; }
    const e = EVENTS.find(x => x.id === act.dataset.id);
    S.flash = e.id;
    go({r: e.round, b: e.block || null});
    return;
  }
  const g = t.closest('[data-go]');
  if (g) {
    if (g.dataset.flash) S.flash = g.dataset.flash;
    $('#qres').hidden = true;
    const h = g.dataset.go;
    if (location.hash === h) route(); else location.hash = h;
    return;
  }
  if (!t.closest('.search')) $('#qres').hidden = true;
}

function onKey(ev) {
  if (!$('#viewer').hidden) { viewerKey(ev); return; }
  if (ev.key === 'Escape') {
    if (!$('#qres').hidden) { $('#qres').hidden = true; return; }
    if (S.sel) location.hash = '';
    return;
  }
  if ((ev.key === 'Enter' || ev.key === ' ') && ev.target.matches && ev.target.matches('[data-go],[data-act],[data-fig]') && ev.target.tagName !== 'BUTTON') {
    ev.preventDefault();
    ev.target.dispatchEvent(new MouseEvent('click', {bubbles: true}));
  }
}

function onTip(ev) {
  const tip = $('#tip'), el = ev.target.closest && ev.target.closest('[data-tip]');
  if (!el) { tip.hidden = true; return; }
  tip.textContent = el.dataset.tip;
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(ev.clientX + 14, window.innerWidth - w - 8) + 'px';
  tip.style.top = (ev.clientY + 16 + h > window.innerHeight ? ev.clientY - h - 10 : ev.clientY + 16) + 'px';
}

function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem('sa-catalog-theme'); } catch (e) { saved = null; }
  const dark = saved ? saved === 'dark' : window.matchMedia && matchMedia('(prefers-color-scheme: dark)').matches;
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  $('#theme').addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('sa-catalog-theme', next); } catch (e) { /* file:// may refuse storage; the theme still switches */ }
    renderTimeline();
  });
}

function init() {
  S.view = axisSpan();
  initTheme();
  initViewer();
  initClips();
  renderShortcuts(); renderLayers(); renderFoot(); renderSamples(); renderEarlier();
  document.addEventListener('click', onClick);
  document.addEventListener('keydown', onKey);
  document.addEventListener('mousemove', onTip);
  document.addEventListener('input', ev => { if (ev.target.matches('[data-conv]')) convert(ev.target); });
  $('#layers').addEventListener('change', ev => { S.layers[ev.target.dataset.layer] = ev.target.checked; renderTimeline(); });
  for (const type of ['pointerover', 'pointerleave']) $('#rounds').addEventListener(type, onCardsPointer);
  $('#rounds').addEventListener('focusin', ev => updateShade(ev.target));
  $('#rounds').addEventListener('focusout', () => updateShade(null));
  $('#q').addEventListener('input', renderSearch);
  $('#q').addEventListener('focus', renderSearch);
  $('#tlall').addEventListener('click', () => { S.view = axisSpan(); S.zoomRound = null; renderTimeline(); });
  $('#pclose').addEventListener('click', () => { location.hash = ''; });
  $('#showsrc').addEventListener('change', ev => document.body.classList.toggle('show-src', ev.target.checked));
  window.addEventListener('hashchange', route);
  let rt = null;
  window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(renderTimeline, 120); });
  route();
}
init();

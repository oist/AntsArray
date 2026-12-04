'use strict';
/* Quick-look figures (figures.tsv): cards in the side panel and a viewer over the whole page. */
const FIGS = D.figures || [];
const FBY = Object.fromEntries(FIGS.map(f => [f.id, f]));
const FIG_NOTE = 'Quick looks made during the experiments, not final results. Each names its measure; movement or rest of a tag is not sleep.';
const figUrl = f => (D.images || {})[f.path] || (D.meta.link_base || '') + f.path;
const figsOfRound = rid => FIGS.filter(f => f.rounds.includes(rid));
const figsOfBlock = bkey => FIGS.filter(f => f.blocks.includes(bkey));
const wholeRoundFigs = rid => figsOfRound(rid).filter(f => !f.blocks.length);
/* Figures that show every cup on its own: those of the open block, and those of the whole round. */
const figsOfCup = sel => figsOfRound(sel.r).filter(f => f.per_cup && (!sel.b || !f.blocks.length || f.blocks.includes(sel.b)));
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

/* True when the blocks a figure names follow one another in its rounds, so "first to last" names them all. */
function consecutiveBlocks(f) {
  const order = f.rounds.flatMap(r => RBY[r].blocks), at = f.blocks.map(k => order.indexOf(k));
  return at.every((v, i) => v >= 0 && (i === 0 || v === at[i - 1] + 1));
}
function figScope(f) {
  if (!f.blocks.length) return f.rounds.length > 1 ? f.rounds.map(r => RBY[r].label).join(' + ') : 'whole round';
  const names = f.blocks.map(k => (BBY[k] ? BBY[k].block : k));
  return names.length > 2 && consecutiveBlocks(f) ? `${names.length} blocks, ${names[0]} to ${names[names.length - 1]}` : names.join(', ');
}
/* Whole-round figures first, then by the start of the first block a figure names. */
function figStart(f) {
  const starts = f.blocks.map(k => (BBY[k] && BBY[k].t0 != null ? BBY[k].t0 : Infinity));
  return starts.length ? Math.min(...starts) : -Infinity;
}
const byScope = figs => [...figs].sort((a, b) => (figStart(a) === figStart(b) ? 0 : figStart(a) < figStart(b) ? -1 : 1));

function figCard(f) {
  return `<figure class="fig" data-fig="${esc(f.id)}" tabindex="0" role="button" aria-label="Enlarge the figure: ${esc(f.title)}">
    <div class="figimg"><img loading="lazy" src="${esc(figUrl(f))}" alt=""></div>
    <figcaption><b>${esc(f.title)}</b>
      <div class="muted">${esc(figScope(f))} · made ${esc(f.made)}</div>
      <div>${esc(f.shows)}</div>
      <div class="muted">Measure: ${esc(f.measure)}</div>${srcLine(`${f.id}: ${f.source}`)}</figcaption></figure>`;
}
function figSection(title, figs, lead) {
  if (!figs.length) return '';
  return `<h3>${esc(title)}</h3><p class="muted fignote">${esc(lead || FIG_NOTE)}</p><div class="figs">${figs.map(figCard).join('')}</div>`;
}
const roundFigures = r => figSection('Figures', byScope(figsOfRound(r.round)));
const blockFigures = b => figSection('Figures of this block', figsOfBlock(b.key))
  + figSection('Figures of the whole round', wholeRoundFigs(b.round), 'They cover this block together with the other blocks of the round.');
const cupFigures = sel => figSection('Figures that show this cup', byScope(figsOfCup(sel)),
  `Each shows the cups one by one: look for cup ${sel.c} (a caption says so when the rows are named another way). ${FIG_NOTE}`);
function figChip(b) {
  const n = figsOfBlock(b.key).length;
  return n ? `<span class="chip">${plural(n, 'figure')}</span>` : '';
}

/* ---------- viewer ---------- */
const V = {list: [], i: 0, zoom: false, back: null};
function setZoom(on) {
  V.zoom = on;
  $('#viewer').classList.toggle('zoom', on);
  $('#vzoom').textContent = on ? 'Fit to window' : 'Actual size';
}
function showFigure() {
  const f = FBY[V.list[V.i]], img = $('#vimg');
  $('#vbody').classList.remove('miss');
  $('#vtitle').textContent = f.title;
  $('#vsub').textContent = `${figScope(f)} · ${f.measure} · made ${f.made}`;
  img.alt = f.title;
  img.src = figUrl(f);
  $('#vopen').href = figUrl(f);
  if (STANDALONE) {                                    // a browser does not open an embedded image in a new tab
    $('#vopen').download = f.path.split('/').pop();
    $('#vopen').textContent = 'Save the figure';
  }
  $('#vcount').textContent = `${V.i + 1} / ${V.list.length}`;
  $('#vprev').disabled = V.i === 0;
  $('#vnext').disabled = V.i === V.list.length - 1;
  if (document.activeElement && document.activeElement.disabled) $('#vclose').focus();   // the arrow just used went grey
  setZoom(false);
}
function openFigure(id, list) {
  if (!FBY[id]) return;
  V.back = document.activeElement;
  V.list = list.includes(id) ? list : [id];
  V.i = V.list.indexOf(id);
  $('#viewer').hidden = false;
  showFigure();
  $('#vclose').focus();
}
function closeFigure() {
  if ($('#viewer').hidden) return;
  $('#viewer').hidden = true;
  $('#vimg').removeAttribute('src');
  if (V.back && document.contains(V.back)) V.back.focus();
  V.back = null;
}
function stepFigure(d) {
  const n = V.i + d;
  if (n < 0 || n >= V.list.length) return;
  V.i = n;
  showFigure();
}
/* Keys while the viewer is open: it is modal, so Tab stays inside it. */
function viewerKey(ev) {
  if (ev.altKey || ev.ctrlKey || ev.metaKey) return;   // Alt+Left stays the browser's Back
  if (ev.key === 'Escape') { closeFigure(); return; }
  if (ev.key === 'ArrowLeft' || ev.key === 'ArrowRight') {
    ev.preventDefault();                               // at actual size the arrows would also scroll the image
    stepFigure(ev.key === 'ArrowLeft' ? -1 : 1);
    return;
  }
  if (ev.key !== 'Tab') return;
  const stops = $$('#viewer button:not([disabled]), #viewer a[href]'), at = stops.indexOf(document.activeElement);
  ev.preventDefault();
  stops[(at + (ev.shiftKey ? -1 : 1) + stops.length) % stops.length].focus();
}
/* A figure file that is not there (the page was copied without its records folder) says so in place. */
function onImgError(ev) {
  const img = ev.target;
  if (!img || img.tagName !== 'IMG' || !img.getAttribute('src')) return;
  const box = img.closest('.figimg, .vbody');
  if (!box) return;
  box.dataset.miss = `Figure file not found: ${img.getAttribute('src')}`;
  box.classList.add('miss');
}
function initViewer() {
  $('#vclose').addEventListener('click', closeFigure);
  $('#vprev').addEventListener('click', () => stepFigure(-1));
  $('#vnext').addEventListener('click', () => stepFigure(1));
  $('#vzoom').addEventListener('click', () => setZoom(!V.zoom));
  $('#vbody').addEventListener('click', ev => (ev.target.id === 'vimg' ? setZoom(!V.zoom) : closeFigure()));
  document.addEventListener('error', onImgError, true);
}

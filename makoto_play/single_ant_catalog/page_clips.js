'use strict';
/* Video clips of single cups (clips.tsv): players in the side panel of their round. */
const CLIPS = D.clips || [];
const CLIP_NOTE = 'Short films of cups chosen to stand for their group, cut out of the grid-camera videos; each says why it was chosen. '
  + 'A cup that lies where the pictures of four cameras meet is put together from them, and each ant is drawn from one camera.';
const clipUrl = c => (D.meta.link_base || '') + c.path;
const clipsOfRound = rid => CLIPS.filter(c => c.round === rid);
const two = n => String(n).padStart(2, '0');

function clipCard(c) {
  const who = c.tags.length ? `ID${c.tags.length > 1 ? 's' : ''} ${c.tags.join(' + ')}` : 'tag ID not known';
  const cams = c.cameras.length > 1 ? `put together from cameras ${c.cameras.map(two).join(', ')}`
    : c.cameras.length ? `camera ${two(c.cameras[0])}` : 'camera not recorded';
  const block = BBY[c.key] ? BBY[c.key].block : c.block;
  return `<figure class="clip" data-clip="${esc(c.id)}">
    <div class="clipvid"><video controls muted playsinline preload="metadata" src="${esc(clipUrl(c))}" aria-label="${esc(`${c.kind}, cup ${c.cup}`)}"></video></div>
    <figcaption><b>${esc(c.kind)}</b>
      <div class="muted">cup ${c.cup} · ${esc(who)} · ${esc(c.start)} JST · ${c.seconds} s · ${esc(c.light)}</div>
      <div class="muted">${esc(block)} · ${esc(cams)} · cut ${esc(c.made)}</div>
      ${c.notes.map(n => `<div class="clipnote">Note: ${esc(n)}</div>`).join('')}
      <details><summary>Why this cup and this moment</summary><div>${esc(c.why)}</div>${srcLine(`${c.id}: ${c.source}`)}</details>
    </figcaption></figure>`;
}
function roundClips(r) {
  const cs = clipsOfRound(r.round);
  if (!cs.length) return '';
  const groups = [...new Set(cs.map(c => c.group))];
  return `<h3>Video clips</h3><p class="muted fignote">${esc(CLIP_NOTE)}</p>` + groups.map(g =>
    `<div class="clipgroup">${esc(g)}</div><div class="clips">${cs.filter(c => c.group === g).map(clipCard).join('')}</div>`).join('');
}
function clipsChip(r) {
  const n = clipsOfRound(r.round).length;
  return n ? `<span class="chip">${n} video clip${n === 1 ? '' : 's'}</span>` : '';
}
/* A film that is not there says so in place: the copy for people without the records folder holds no films. */
function onClipError(ev) {
  const v = ev.target;
  if (!v || v.tagName !== 'VIDEO' || !v.getAttribute('src')) return;
  const box = v.closest('.clipvid');
  if (!box) return;
  const file = v.getAttribute('src');
  box.dataset.miss = STANDALONE
    ? `This copy holds no films. To play this one, put the folder "clips" with ${file.split('/').pop()} next to this page.`
    : `The video cannot be played: the file is not there, or this browser cannot show it (${file})`;
  box.classList.add('miss');
  box.setAttribute('role', 'status');
  box.setAttribute('aria-label', box.dataset.miss);
}
function initClips() {
  // Media errors don't bubble. Capture them here to cover players created on round changes.
  document.addEventListener('error', onClipError, true);
}

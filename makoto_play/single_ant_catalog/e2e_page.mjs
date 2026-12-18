// End-to-end check of the catalog page as collaborators open it: from file://, in headless Chrome.
//
//   node makoto_play/single_ant_catalog/e2e_page.mjs <index.html> <out_dir> [chrome.exe]
//
// Drives the page through the DevTools protocol (Node built-ins only: fetch, WebSocket), clicks
// through the three layers, the figures and their viewer, the layer switches, a shortcut, the
// search, the hash links, the frame/clock converter and the CSV export, fails on any page error,
// and saves screenshots and a log (e2e_log_<stamp>.txt) to <out_dir>.
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const [page, outDir, chromeArg] = process.argv.slice(2);
if (!page || !outDir) { console.error('usage: node e2e_page.mjs <index.html> <out_dir> [chrome.exe]'); process.exit(2); }
const CHROME = chromeArg || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PORT = 9300 + Math.floor(Math.random() * 500);
fs.mkdirSync(outDir, {recursive: true});
const stamp = new Date().toISOString().replace(/[-:]/g, '').replace('T', '_').slice(0, 15);
const logLines = [];
const log = s => { console.log(s); logLines.push(s); };
const sleep = ms => new Promise(r => setTimeout(r, ms));

const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'sa-catalog-e2e-'));
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  '--no-first-run', '--no-default-browser-check', '--window-size=1500,950', 'about:blank'], {stdio: 'ignore'});

async function target() {
  for (let i = 0; i < 50; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
      const t = list.find(x => x.type === 'page');
      if (t) return t.webSocketDebuggerUrl;
    } catch { /* Chrome still starting */ }
    await sleep(200);
  }
  throw new Error('Chrome did not open a debugging port');
}

const ws = new WebSocket(await target());
await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
let seq = 0;
const pending = new Map(), errors = [], waiters = [];
ws.onmessage = m => {
  const msg = JSON.parse(m.data);
  if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); return; }
  if (msg.method === 'Runtime.exceptionThrown') errors.push(msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text);
  if (msg.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(msg.params.type)) errors.push(msg.params.args.map(a => a.value).join(' '));
  if (msg.method === 'Log.entryAdded' && msg.params.entry.level === 'error') errors.push(msg.params.entry.text);
  for (const w of waiters.splice(0)) w(msg);
};
const send = (method, params = {}) => new Promise((res, rej) => {
  const id = ++seq;
  pending.set(id, msg => (msg.error ? rej(new Error(`${method}: ${msg.error.message}`)) : res(msg.result)));
  ws.send(JSON.stringify({id, method, params}));
});
async function js(expr) {
  const r = await send('Runtime.evaluate', {expression: expr, awaitPromise: true, returnByValue: true});
  if (r.exceptionDetails) throw new Error(`page threw: ${r.exceptionDetails.exception?.description || r.exceptionDetails.text}`);
  return r.result.value;
}
async function shot(name) {
  const r = await send('Page.captureScreenshot', {format: 'png'});
  fs.writeFileSync(path.join(outDir, `${name}.png`), Buffer.from(r.data, 'base64'));
}
let failed = 0;
function check(name, ok, detail = '') {
  log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  (' + detail + ')' : ''}`);
  if (!ok) failed++;
}
const click = sel => js(`(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return false;
  e.dispatchEvent(new MouseEvent('click', {bubbles: true})); return true; })()`);
const settle = () => js('new Promise(r => setTimeout(r, 120))');

await send('Runtime.enable'); await send('Page.enable'); await send('Log.enable');
await send('Emulation.setDeviceMetricsOverride', {width: 1500, height: 950, deviceScaleFactor: 1, mobile: false});
const url = pathToFileURL(path.resolve(page)).href;
log(`page: ${url}`);
await send('Page.navigate', {url});
await new Promise(res => { const w = m => (m.method === 'Page.loadEventFired' ? res() : waiters.push(w)); waiters.push(w); });
await settle();

// Layer 1
const l1 = await js(`({cards: $$('.rcard').length, rounds: ROUNDS.length, blocks: $$('.tl-block').length, nBlocks: BLOCKS.filter(b => b.t0 != null).length,
  layers: Object.fromEntries($$('[data-layer]').map(i => [i.dataset.layer, i.checked])), incidMarks: $$('#tl circle').length,
  jst: document.querySelector('.sub').textContent.includes('JST'), panel: document.body.classList.contains('panel-open')})`);
check('one card per round', l1.cards === l1.rounds, `${l1.cards} cards`);
check('every block on the timeline', l1.blocks === l1.nBlocks, `${l1.blocks} bands`);
check('default layers: light + manipulations only', l1.layers.light && l1.layers.manip && !l1.layers.incid && !l1.layers.proc);
check('no incident markers by default', l1.incidMarks === 0);
check('page says JST', l1.jst);
check('panel closed at start', !l1.panel);
await shot('1_overview');

// Layer 1: a round card under the pointer (or the keyboard focus) shades the round's span on the timeline
const mouseTo = (x, y) => send('Input.dispatchMouseEvent', {type: 'mouseMoved', x, y});
const SHADE = `(() => { const g = $('#tl .tl-roundshade'); if (!g) return null; const r = g.querySelector('rect');
  return {round: g.dataset.round, x0: +r.getAttribute('x'), x1: +r.getAttribute('x') + +r.getAttribute('width'),
    pe: getComputedStyle(g).pointerEvents}; })()`;
const bandSpan = rid => `(() => { const bands = RBY[${JSON.stringify(rid)}].blocks.map(k => $('#tl .tl-block[data-key="' + k + '"] rect.band')).filter(Boolean);
  return {x0: Math.min(...bands.map(r => +r.getAttribute('x'))), x1: Math.max(...bands.map(r => +r.getAttribute('x') + +r.getAttribute('width')))}; })()`;
const hovered = [];
for (const rid of await js('ROUNDS.filter(r => r.t0 != null).map(r => r.round)')) {
  const c = await js(`(() => { const e = $('.rcard[data-round="${rid}"]'); if (!e) return null; e.scrollIntoView({block: 'center'});
    const b = e.getBoundingClientRect(); return {x: b.left + b.width / 2, y: b.top + b.height / 2}; })()`);
  if (c) { await mouseTo(c.x, c.y); await settle(); }
  const sh = c && await js(SHADE), sp = await js(bandSpan(rid));
  hovered.push({rid, ok: !!sh && sh.round === rid && Math.abs(sh.x0 - sp.x0) < 0.6 && Math.abs(sh.x1 - sp.x1) < 0.6 && sh.pe === 'none', sh, sp});
}
check('hovering a round card shades the span of its recordings on the timeline', hovered.length > 0 && hovered.every(h => h.ok),
  hovered.filter(h => !h.ok).map(h => JSON.stringify(h)).join('; ') || `${hovered.length} rounds`);
check('hovering does not open the panel', await js(`!document.body.classList.contains('panel-open') && location.hash === ''`));
await js('window.scrollTo(0, 0)');
const noShade = () => js(`$('#tl .tl-roundshade') === null`);
const cardCentre = rid => js(`(() => { const e = $('.rcard[data-round="${rid}"]'); e.scrollIntoView({block: 'nearest'});
  const b = e.getBoundingClientRect(); return {x: b.left + b.width / 2, y: b.top + b.height / 2}; })()`);
const firstRid = await js('ROUNDS[0].round'), lastRid = await js('ROUNDS[ROUNDS.length - 1].round');
let c0 = await cardCentre(firstRid);
await mouseTo(c0.x, c0.y); await settle();
const through = await js(`(() => { const band = $('#tl .tl-block[data-key="' + RBY[${JSON.stringify(firstRid)}].blocks[0] + '"] rect.band');
  const b = band.getBoundingClientRect(), hit = document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2);
  return {shade: $('#tl .tl-roundshade') !== null, block: !!(hit && hit.closest('.tl-block'))}; })()`);
check('the pointer reaches the timeline through the shade', through.shade && through.block, JSON.stringify(through));
const gap = await js(`(() => { const [a, b] = $$('.rcard').map(e => e.getBoundingClientRect()), x = (a.right + b.left) / 2, y = a.top + a.height / 2;
  return {x, y, isGap: document.elementFromPoint(x, y) === $('#rounds')}; })()`);
await mouseTo(gap.x, gap.y); await settle();
check('the shade goes in the gap between two cards', gap.isGap && await noShade(), JSON.stringify(gap));
const shotRound = await js(`(() => { const cs = $$('.rcard').filter(e => e.getBoundingClientRect().bottom < innerHeight);
  const e = cs[cs.length - 1]; if (!e) return null; const b = e.getBoundingClientRect();
  return {x: b.left + b.width / 2, y: b.top + b.height / 2, round: e.dataset.round}; })()`);
if (shotRound) { await mouseTo(shotRound.x, shotRound.y); await settle(); await shot('1b_round_hover'); }
await mouseTo(5, 5); await settle();
check('the shade goes when the pointer leaves the cards', await noShade());
// Keyboard: real Tab presses (the focus a mouse click leaves on a card does not shade).
const tab = async (shift = false) => {
  for (const type of ['keyDown', 'keyUp']) {
    await send('Input.dispatchKeyEvent', {type, key: 'Tab', code: 'Tab', windowsVirtualKeyCode: 9, nativeVirtualKeyCode: 9, modifiers: shift ? 8 : 0});
  }
  await settle();
};
await js(`$$('.rcard')[0].focus()`);
await tab();
const focusRound = await js(`document.activeElement.matches('.rcard') ? document.activeElement.dataset.round : null`);
const fsh = await js(SHADE);
check('keyboard focus on a round card shades its span', !!fsh && fsh.round === focusRound, fsh ? fsh.round : 'no shade');
await tab(true); await tab(true);
const back = await js(`({inTl: $('#tl').contains(document.activeElement), tag: document.activeElement.tagName})`);
check('Shift+Tab from the first card reaches the timeline, and the shade goes', back.inTl && await noShade(), JSON.stringify(back));
c0 = await cardCentre(firstRid);
await mouseTo(c0.x, c0.y); await settle();
check('the pointer on a card keeps the focus on the timeline', await js(`$('#tl').contains(document.activeElement)`) && !(await noShade()));
await mouseTo(5, 5); await js('document.activeElement.blur()'); await settle();
// A real click on the first card opens its round and zooms the timeline to it.
c0 = await cardCentre(firstRid);
await mouseTo(c0.x, c0.y); await settle();
for (const type of ['mousePressed', 'mouseReleased']) await send('Input.dispatchMouseEvent', {type, x: c0.x, y: c0.y, button: 'left', clickCount: 1});
await settle();
const zsh = await js(SHADE), zsp = await js(bandSpan(firstRid));
check('zoomed in: the clicked round is shaded under the pointer', !!zsh && zsh.round === firstRid
  && Math.abs(zsh.x0 - zsp.x0) < 0.6 && Math.abs(zsh.x1 - zsp.x1) < 0.6, JSON.stringify({zsh, zsp}));
const cl = await cardCentre(lastRid);
await mouseTo(cl.x, cl.y); await settle();
check('zoomed in: a round outside the view draws no shade', await js(`S.view.a > RBY[${JSON.stringify(lastRid)}].t1 || S.view.b < RBY[${JSON.stringify(lastRid)}].t0`) && await noShade());
await mouseTo(5, 5); await settle();
check('after a click the shade goes with the pointer', await noShade());
await js('window.scrollTo(0, 0)');

// Layer 2: round card
const first = await js('ROUNDS[0].round');
await click('.rcard'); await settle();
const l2 = await js(`({hash: location.hash, open: document.body.classList.contains('panel-open'), h2: $('#pbody h2').textContent,
  notes: $$('#pbody ol.notes li').length, rows: $$('#pbody tr.click').length, cups: $$('#pbody .cupdot').length})`);
check('round card opens the panel', l2.open && l2.hash === `#round${first}`, l2.hash);
check('round panel: what was done, recordings, cup map', l2.notes >= 3 && l2.rows >= 1 && l2.cups >= 41, `${l2.notes} notes, ${l2.rows} blocks, ${l2.cups} cups`);
await shot('2_round');

// Layer 3: block, then cup
await click('#pbody tr.click'); await settle();
const l3 = await js(`({hash: location.hash, facts: $$('#pbody .facts dt').length, checks: $$('#pbody .ok').length, bad: $$('#pbody .bad').length})`);
check('block row opens the block', /^#round[\w-]+\/\w+$/.test(l3.hash), l3.hash);
check('block facts shown, no README mismatch', l3.facts >= 10 && l3.bad === 0, `${l3.facts} facts, ${l3.checks} README matches`);
await shot('3_block');
await click('#pbody .cupdot[aria-label="Cup 12"]'); await settle();
const l4 = await js(`({hash: location.hash, h2: $('#pbody h2').textContent, rows: $$('#pbody tbody tr').length, bars: $$('#pbody .ubar').length})`);
check('cup on the map opens the cup', /\/cup12$/.test(l4.hash) && l4.h2.startsWith('Cup 12'), l4.hash);
check('cup: occupants and usable-time bars', l4.rows >= 1 && l4.bars >= 1, `${l4.rows} rows, ${l4.bars} bars`);
await shot('4_cup');

// Hash links straight to a place
for (const h of await js('[...ROUNDS.map(r => "#round" + r.round), ...BLOCKS.map(b => `#round${b.round}/${b.key}`), ...ROUNDS.map(r => `#round${r.round}/cup4`)]')) {
  await js(`location.hash = ${JSON.stringify(h)}`); await settle();
  const ok = await js(`document.body.classList.contains('panel-open') && location.hash === ${JSON.stringify(h)} && $('#pbody h2') !== null`);
  check(`hash link ${h}`, ok);
}
if (await js(`!!BBY['20261118_b01']`)) {
  await js(`location.hash = '#round3/20261118_b01/cup12'`); await settle();
  check('deep link #round3/20261118_b01/cup12', await js(`$('#crumbs').textContent.includes('cup 12') && $('#crumbs').textContent.includes('20261118/block01')`));
  await js(`location.hash = '#round3/20261118_b01'`); await settle();
  const conv = await js(`(() => { const i = $('[data-conv="time"]'); i.value = '19:35'; i.dispatchEvent(new Event('input', {bubbles: true}));
    return i.closest('.conv').querySelector('[data-out]').textContent; })()`);
  check('clock -> frame: 11-18 19:35 is frame 835,123 (README)', conv.endsWith('= frame 835,123, chunk 019'), conv);
  const back = await js(`(() => { const i = $('[data-conv="frame"]'); i.value = '835123'; i.dispatchEvent(new Event('input', {bubbles: true}));
    return i.closest('.conv').querySelector('[data-out]').textContent; })()`);
  check('frame -> clock: frame 835,123 falls in 11-18 19:34:59-19:35:00', back.startsWith('2026-11-18 19:34:59.9') || back.startsWith('2026-11-18 19:35:00'), back);
  await js(`location.hash = '#round3/cup99'`); await settle();
  check('a cup number outside 1-41 falls back to the round', await js(`$('#pbody h2').textContent.startsWith('Round 3')`));
  check('leave-out window in frames as in the README', await js(`$('#pbody .critbox').textContent.includes('frames 835,123\u2013935,875')`));
}

// Rounds 1, 2 and the airflow set: cup states from the tables of stays, leave-out frames, README marks
const states = (key, cup) => js(`BBY[${JSON.stringify(key)}] ? cupSegments(BBY[${JSON.stringify(key)}], ${cup}).map(s => s.state) : null`);
if (await js(`!!BBY['20261026_b03']`)) {
  const s = await states('20261026_b03', 2);
  check('round 1, cup 2: an escaped-in ant shows as another cup\'s ant', s.includes('mixed') && s.includes('ok'), s.join(','));
  await js(`location.hash = '#round1/20261027_b01/cup1'`); await settle();
  check('round 1, cup 1: the occupant row says where the ant came from', await js(`$('#pbody tbody').textContent.includes('own cup on 10-26: cup 6')`));
  await shot('9_round1_cup1');
}
if (await js(`!!BBY['20261108_b01']`)) {
  const s = await states('20261108_b01', 26), t = await states('20261106_b01', 26);
  check('round 2, cup 26: left out after the escape (README: use only up to 13:52 on 11-07)', s.every(x => x === 'excluded'), s.join(','));
  check('round 2, cup 26: usable before the escape on 11-07', t[0] === 'ok' && t[t.length - 1] === 'excluded', t.join(','));
  const nv = await states('20261106_b01', 13);
  check('round 2, cup 13: no video after the PC2 crash, kept in the analysis (not excluded)',
    nv[nv.length - 1] === 'novideo' && !nv.includes('excluded') && await js(`cupWorst(BBY['20261106_b01'], 13) !== 'novideo'`), nv.join(','));
  await js(`location.hash = '#round2/20261106_b01'`); await settle();
  check('round 2: the PC2 crash is a no-video window, not a leave-out', await js(`$$('#pbody .warnbox').some(x => x.textContent.includes('R2-08'))
    && !$$('#pbody .critbox').some(x => x.textContent.includes('R2-08'))`));
  await js(`location.hash = '#round2/20261106_b01/cup13'`); await settle();
  await js(`$$('#pbody h3').find(h => h.textContent === 'Usable time').scrollIntoView()`); await settle();
  await shot('10_round2_cup13_novideo');
  await js(`location.hash = '#round2/20261105_b02'`); await settle();
  check('round 2: cup 34 handling window in frames', await js(`$('#pbody .critbox').textContent.includes('frames 492,360–502,435')`));
  check('round 2 block: README marks and no mismatch', await js(`$$('#pbody .ok').length >= 3 && $$('#pbody .bad').length === 0`));
}
if (await js(`!!BBY['20261112_b01']`)) {
  const a = await states('20261112_b01', 13), b = await states('20261112_b02', 13);
  check('airflow set, cup 13: left out while the dead round-2 ant is in it, usable after', a.every(x => x === 'excluded') && b[0] === 'ok', `${a} | ${b}`);
}
// Round 6: cups with two ants have one usable time per ant, and the map shows both
if (await js(`!!BBY['20261214_b01']`)) {
  const antStates = (key, cup, tag) => js(`cupSegments(BBY['${key}'], ${cup}, occOf('${key}', ${cup}).find(o => o.tag_id === '${tag}')).map(s => s.state).join(',')`);
  check('round 6: 55 ants in 41 cups', await js(`RBY['6'].nAnts === 55 && occOf('20261211_b01', 24).length === 2 && $$('.rcard').some(c => c.textContent.includes('41 cups, 55 ants'))`));
  const dead = await antStates('20261214_b01', 24, '20'), left = await antStates('20261214_b01', 24, '81');
  check('round 6, cup 24: the death of ID 20 leaves ID 81 usable', dead === 'ok,gone' && left === 'ok', `ID 20: ${dead} | ID 81: ${left}`);
  const both = [await antStates('20261214_b01', 12, '26'), await antStates('20261214_b01', 12, '87')];
  check('round 6, cup 12: an event without a tag ID is of both ants', both.every(x => x === 'gone'), both.join(' | '));
  await js(`location.hash = '#round6/20261214_b01'`); await settle();
  const map = await js(`({halves: $$('#pbody .cupmap .half').length, tip: $('#pbody .cupdot[aria-label="Cup 24"]').dataset.tip, bad: $$('#pbody .bad').length})`);
  check('round 6 block: 14 cups drawn in two halves, both ants named', map.halves === 28 && map.tip.includes('ID 81') && map.tip.includes('ID 20') && map.bad === 0, map.tip.split('\n').join(' | '));
  await js(`$('#pbody .cupmap').scrollIntoView({block: 'center'})`); await settle();
  await shot('16_round6_block_map');
  await js(`location.hash = '#round6/20261214_b01/cup24'`); await settle();
  const cup = await js(`({bars: $$('#pbody .ubar').length, labels: $$('#pbody .antlabel').map(x => x.textContent), doubt: $('#pbody .usebox').textContent})`);
  check('round 6, cup 24: one bar per ant and block', cup.bars === 4 && cup.labels.filter(x => x === 'ID 20').length === 2, `${cup.bars} bars: ${cup.labels.join(', ')}`);
  check('round 6, cup 24: the doubtful times name the ant', cup.doubt.includes('ID 20: dead or escaped'));
  await js(`$$('#pbody h3').find(h => h.textContent === 'Usable time').scrollIntoView()`); await settle();
  await shot('17_round6_cup24');
  await js(`location.hash = '#round6/cup31'`); await settle();
  check('round 6, cup 31: the tag is read again in the dark block', (await antStates('20261214_b01', 31, '94')) === 'notag,ok' && await js(`$$('#pbody .antlabel').length === 0`));
}
if (await js(`(D.earlier || []).length > 0`)) {
  await js(`location.hash = ''`); await settle();
  await js(`$('details.earlier').open = true`); await settle();
  const e = await js(`({cards: $$('.etest').length, n: D.earlier.length, rows: $$('.etest tbody tr').length,
    copy: $('#earlier').textContent.includes('most likely a copy')})`);
  check('earlier tests: one card per folder', e.cards === e.n && e.rows >= e.n, `${e.cards} cards, ${e.rows} recordings`);
  check('earlier tests: the copied recording is flagged', e.copy);
  await js(`$('#earlier-test_1').scrollIntoView()`); await settle();
  await shot('8_earlier');
  await js(`window.scrollTo(0, 0)`);
  await js(`$('details.earlier').open = false`);
}

// Ants in the analyses (samples.tsv + sample_ants.tsv): every number on the page is the one of the data
await js(`location.hash = ''`); await settle();
const sm = await js(`(() => {
  const SD = D.samples || {analyses: [], rounds: {}}, rs = ROUNDS.filter(r => SD.rounds[r.round]).map(r => r.round);
  const t = $('#samples table.samples');
  if (!t || !SD.analyses.length) return {n: SD.analyses.length, table: !!t};
  const cells = $$('tbody tr', t).map(tr => [tr.dataset.analysis, $$('td', tr).slice(1).map(td => td.textContent.trim())]);
  const want = SD.analyses.map(a => [a.id, rs.map(rid => { const x = a.rounds.find(y => y.round === rid); return x ? String(x.n) : '–'; })]);
  const foot = $$('tfoot td', t).map(td => td.textContent.trim());
  return {n: SD.analyses.length, table: true, heads: $$('thead [data-go]', t).map(a => a.dataset.go).join(' ') === rs.map(r => '#round' + r).join(' '),
    cells: JSON.stringify(cells) === JSON.stringify(want), foot: JSON.stringify(foot) === JSON.stringify(rs.map(rid => String(SD.rounds[rid].n))),
    total: $('#samples').textContent.includes(SD.total.ants + ' different ants'),
    chips: ROUNDS.every(r => !SD.rounds[r.round] || $('.rcard[data-round="' + r.round + '"]').textContent.includes(SD.rounds[r.round].n + ' ants analysed'))};
})()`);
check('overview: the ants of every analysis, one column per round', sm.n > 0 && sm.table && sm.heads && sm.cells, JSON.stringify(sm));
check('overview: per round each ant counted once over its analyses, and the total of all rounds', sm.foot && sm.total);
check('round cards: the number of ants analysed', sm.chips);
await js(`$('#samples') && $('#samples').scrollIntoView()`); await settle();
await shot('1c_samples');
await js(`window.scrollTo(0, 0)`);
const srid = await js(`(ROUNDS.find(r => (D.samples || {analyses: []}).analyses.filter(a => a.rounds.some(x => x.round === r.round)).length > 1
  && D.samples.analyses.some(a => (a.rounds.find(x => x.round === r.round) || {groups: []}).groups.length)) || ROUNDS[0]).round`);
await click(`#samples thead [data-go="#round${srid}"]`); await settle();
const sp = await js(`(() => {
  const rid = ${JSON.stringify(srid)}, SD = D.samples || {analyses: [], rounds: {}}, rows = $$('#pbody table.samples tbody tr');
  const want = SD.analyses.filter(a => a.rounds.some(x => x.round === rid)).map(a => [a, a.rounds.find(x => x.round === rid)]);
  const same = rows.length === want.length && rows.every((tr, i) => { const [a, x] = want[i], td = $$('td', tr);
    return tr.dataset.analysis === a.id && td[1].textContent.trim() === String(x.n)
      && x.groups.every(([g, n]) => td[2].textContent.includes(g + ' ' + n)); });
  return {hash: location.hash, rows: rows.length, want: want.length, same, groups: want.some(([, x]) => x.groups.length),
    links: $$('#pbody table.samples a[href]').length, standalone: STANDALONE,
    lead: !!SD.rounds[rid] && $('#pbody').textContent.includes(SD.rounds[rid].n + ' different ants')};
})()`);
check('a round in the overview opens its panel: the ants of each of its analyses, by group', sp.hash === `#round${srid}` && sp.same && sp.groups && sp.lead, JSON.stringify(sp));
check('round panel: the per-ant tables of the analyses are linked (named only in the copy)', sp.standalone ? sp.links === 0 : sp.links >= sp.want, `${sp.links} links`);
await shot('1d_round_samples');
await js(`location.hash = ''`); await settle();

// Video clips (clips.tsv): a player per clip in the panel of its round, a chip on the round card
const crid = await js(`(ROUNDS.find(r => (D.clips || []).some(c => c.round === r.round)) || {round: null}).round`);
if (crid === null) {
  check('video clips: none in the data, none on the page', (await js(`$$('.rcard .chip').filter(e => /video clip/.test(e.textContent)).length`)) === 0);
} else {
  await js(`location.hash = ${JSON.stringify('#round' + crid)}`); await settle();
  const cp = await js(`(async () => {
    const rid = ${JSON.stringify(crid)}, want = D.clips.filter(c => c.round === rid), cards = $$('#pbody .clip');
    const same = cards.length === want.length && cards.every((el, i) => el.dataset.clip === want[i].id
      && el.querySelector('video').getAttribute('src') === (D.meta.link_base || '') + want[i].path
      && el.textContent.includes('cup ' + want[i].cup) && el.textContent.includes(want[i].start) && el.textContent.includes(want[i].why));
    const state = await Promise.all(cards.map(el => new Promise(done => {
      const v = el.querySelector('video');
      if (el.querySelector('.clipvid.miss')) return done(-1);
      if (v.readyState >= 1) return done(v.videoWidth);
      v.addEventListener('loadedmetadata', () => done(v.videoWidth), {once: true});
      v.addEventListener('error', () => done(-1), {once: true});
      setTimeout(() => done(0), 20000);
    })));
    return {n: cards.length, want: want.length, same, groups: $$('#pbody .clipgroup').length,
      chip: $$('.rcard').some(e => e.textContent.includes(want.length + ' video clip')),
      played: state.filter(w => w > 0).length, missing: state.filter(w => w < 0).length,
      said: $$('#pbody .clipvid.miss').length, standalone: STANDALONE};
  })()`);
  check('round panel: one player per video clip of the round, in the order of the list, with its cup, start time and reason',
    cp.same && cp.groups >= 1, JSON.stringify(cp));
  check('round card: a chip counts the video clips of the round', cp.chip, JSON.stringify(cp));
  check('video clips: every film loads (in the copy: loads from the folder next to it, or the player says that it is not there)',
    cp.standalone ? cp.played + cp.missing === cp.want && cp.said === cp.missing : cp.played === cp.want, JSON.stringify(cp));
  await js(`$('#pbody .clipgroup').scrollIntoView()`); await settle();
  await shot('1e_round_clips');
  await js(`location.hash = ''`); await settle();
}
// ... and the films of every other round that has clips
for (const rid of await js(`ROUNDS.filter(r => (D.clips || []).some(c => c.round === r.round)).map(r => r.round)`)) {
  if (rid === crid) continue;
  await js(`location.hash = ${JSON.stringify('#round' + rid)}`); await settle();
  const st = await js(`(async () => {
    const want = D.clips.filter(c => c.round === ${JSON.stringify(rid)}).length, cards = $$('#pbody .clip');
    const state = await Promise.all(cards.map(el => new Promise(done => {
      const v = el.querySelector('video');
      if (el.querySelector('.clipvid.miss')) return done(-1);
      if (v.readyState >= 1) return done(v.videoWidth);
      v.addEventListener('loadedmetadata', () => done(v.videoWidth), {once: true});
      v.addEventListener('error', () => done(-1), {once: true});
      setTimeout(() => done(0), 20000);
    })));
    return {want, n: cards.length, played: state.filter(w => w > 0).length, missing: state.filter(w => w < 0).length,
      said: $$('#pbody .clipvid.miss').length, standalone: STANDALONE};
  })()`);
  check(`video clips of round ${rid}: a player per clip, and every film loads (or, in the copy, says that it is not there)`,
    st.n === st.want && (st.standalone ? st.played + st.missing === st.want && st.said === st.missing : st.played === st.want), JSON.stringify(st));
  await js(`location.hash = ''`); await settle();
}

// Figures: cards in the round, block and cup panels, and the viewer over the page
if (await js(`FIGS.length > 0`)) {
  const fr = await js(`FIGS.find(f => f.blocks.length).rounds[0]`);
  await js(`location.hash = '#round' + ${JSON.stringify(fr)}`); await settle();
  const loaded = () => js(`Promise.all($$('#pbody .figimg img').map(i => { i.loading = 'eager';
    return i.complete ? i.naturalWidth > 0 : new Promise(r => { i.onload = () => r(true); i.onerror = () => r(false); }); }))`);
  const rf = await js(`({cards: $$('#pbody .fig').length, want: figsOfRound(${JSON.stringify(fr)}).length, chips: $$('#pbody tr.click .chip').filter(c => /figure/.test(c.textContent)).length})`);
  check('round panel: one card per figure of the round', rf.cards === rf.want && rf.cards > 0, `${rf.cards} cards, ${rf.chips} block rows with a figure chip`);
  const imgs = await loaded();
  check('round panel: every figure file loads', imgs.length > 0 && imgs.every(Boolean), `${imgs.filter(Boolean).length} of ${imgs.length}`);
  await js(`$('#pbody .figs').scrollIntoView()`); await settle();
  await shot('11_round_figures');
  await click('#pbody .fig'); await settle();
  const v1 = await js(`({open: !$('#viewer').hidden, title: $('#vtitle').textContent, src: $('#vimg').getAttribute('src'), href: $('#vopen').getAttribute('href'),
    count: $('#vcount').textContent, prevOff: $('#vprev').disabled, hash: location.hash})`);
  check('a figure card opens the viewer', v1.open && v1.title.length > 0 && v1.src === v1.href && (/\.png$/.test(v1.src) || v1.src.startsWith('data:image/png;base64,')),`${v1.count}: ${v1.title}`);
  check('the viewer keeps the panel where it was', v1.hash === `#round${fr}` && v1.prevOff);
  await js(`new Promise(r => { const i = $('#vimg'); if (i.complete) r(); else i.onload = i.onerror = r; })`); await settle();
  check('the viewer shows the image', await js(`$('#vimg').naturalWidth > 0 && !$('#vbody').classList.contains('miss')`));
  await shot('12_viewer');
  if (rf.cards > 1) {
    await js(`document.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight'}))`); await settle();
    check('arrow key steps to the next figure', await js(`$('#vcount').textContent.startsWith('2 /') && $('#vtitle').textContent !== ${JSON.stringify(v1.title)}`));
  }
  await click('#vzoom'); await settle();
  check('actual size and back', await js(`$('#viewer').classList.contains('zoom') && $('#vzoom').textContent === 'Fit to window'`));
  await js(`document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape'}))`); await settle();
  check('Escape closes the viewer and leaves the panel open', await js(`$('#viewer').hidden && document.body.classList.contains('panel-open')`));
  // Real key presses: the key-up of the Space that opened the viewer must not press its close button.
  const press = async (key, code, vk, text) => {
    for (const type of ['keyDown', 'keyUp']) {
      await send('Input.dispatchKeyEvent', {type, key, code, windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk, ...(text && type === 'keyDown' ? {text} : {})});
    }
    await settle();
  };
  await js(`$('#pbody .fig').focus()`);
  await press(' ', 'Space', 32, ' ');
  check('Space on a focused card opens the viewer, and it stays open', await js(`!$('#viewer').hidden && document.activeElement.id === 'vclose'`));
  await press('Escape', 'Escape', 27);
  check('the Escape key closes it and focus goes back to the card', await js(`$('#viewer').hidden && document.activeElement.classList.contains('fig')`));
  const fb = await js(`(() => { const f = FIGS.find(x => x.blocks.length && x.per_cup); return f ? {r: f.rounds[0], b: f.blocks[0], id: f.id} : null; })()`);
  if (fb) {
    await js(`location.hash = ${JSON.stringify(`#round${fb.r}/${fb.b}`)}`); await settle();
    check('block panel: its figures', await js(`$$('#pbody .fig').some(e => e.dataset.fig === ${JSON.stringify(fb.id)})`));
    await js(`$('#pbody .figs').scrollIntoView()`); await settle();
    await shot('13_block_figures');
    await js(`location.hash = ${JSON.stringify(`#round${fb.r}/${fb.b}/cup12`)}`); await settle();
    const cf = await js(`({ids: $$('#pbody .fig').map(e => e.dataset.fig), perCup: $$('#pbody .fig').every(e => FBY[e.dataset.fig].per_cup)})`);
    check('cup panel: only figures that show the cups one by one', cf.ids.includes(fb.id) && cf.perCup, cf.ids.join(', '));
    await click('#pbody .fig'); await settle();
    await js(`location.hash = ${JSON.stringify(`#round${fb.r}`)}`); await settle();
    check('going elsewhere closes the viewer', await js(`$('#viewer').hidden`));
  }
}

// A copy made by package_page.py: nothing on it may need a file or a server path
if (await js(`STANDALONE`)) {
  const bad = [];
  let loaded = 0;
  for (const h of await js('[...ROUNDS.map(r => "#round" + r.round), ...BLOCKS.map(b => `#round${b.round}/${b.key}`), ...ROUNDS.map(r => `#round${r.round}/cup4`)]')) {
    await js(`location.hash = ${JSON.stringify(h)}`); await settle();
    const r = await js(`({links: $$('#pbody a[href]').length, paths: /\\/bucket\\/|ReiterU/.test(document.body.innerText),
      outside: $$('img[src]').filter(i => !i.getAttribute('src').startsWith('data:')).length})`);
    if (r.links || r.paths || r.outside) bad.push(h);
  }
  loaded = await js(`Promise.all(FIGS.map(f => new Promise(r => { const i = new Image(); i.onload = () => r(i.naturalWidth > 0); i.onerror = () => r(false); i.src = figUrl(f); }))).then(a => a.filter(Boolean).length)`);
  check('stand-alone copy: no file links, outside images or server paths in any panel', bad.length === 0, bad.join(' '));
  check('stand-alone copy: every figure is inside the file', loaded === await js('FIGS.length'), `${loaded} figures`);
}

// Hourly rest strips under the usable-time bars of a cup (rest series of the ArUco tag)
if (await js(`REST.entries.length > 0 && !!BBY['20261116_b01']`)) {
  await js(`location.hash = '#round3/cup1'`); await settle();
  const r1 = await js(`({bars: $$('#pbody .ubar').length, strips: $$('#pbody .rsbar').length, first: $('#pbody .rsbar i').dataset.tip,
    legend: !!$('#pbody .rslegend') && $('#pbody').textContent.includes('it is not sleep')})`);
  check('cup panel: one rest strip under each usable-time bar', r1.strips === r1.bars && r1.strips > 0, `${r1.strips} strips, ${r1.bars} bars`);
  check('rest strip: the hour value of the series (cup 1, ID 34, 11-16 21:00: 44.6 min/h)',
    r1.first.startsWith('11-16 21:00') && r1.first.includes('rest on the floor 45 min/h'), r1.first.split('\n').join(' | '));
  check('rest strip: legend and caution', r1.legend);
  check('rest strip: no warning where the analysis and the catalog name the same ant', await js(`$$('#pbody .rslabel.warn').length === 0`));
  await js(`$$('#pbody h3').find(h => h.textContent === 'Usable time').scrollIntoView()`); await settle();
  await shot('14_cup_rest_strips');
  await js(`location.hash = '#round3/cup36'`); await settle();
  const r36 = await js(`({marks: $$('#pbody .rsbar .rscut').map(m => m.textContent + ' ' + m.dataset.tip.split(String.fromCharCode(10))[0]),
    labels: $$('#pbody .rslabel').map(l => l.textContent)})`);
  check('rest strip: the estimated death of cup 36 (ID 17, last walk 11-18 01:36)',
    r36.marks.length === 1 && r36.marks[0].startsWith('×') && r36.marks[0].includes('last walk 11-18 01:36'), r36.marks.join(' | '));
  check('rest strip: the replacement ant of cup 36 gets its own strip', r36.labels.some(l => l.includes('ID 40')), r36.labels.join(' | '));
  await js(`$$('#pbody h3').find(h => h.textContent === 'Usable time').scrollIntoView()`); await settle();
  await shot('15_cup36_estimate');
}
if (await js(`REST.entries.length > 0 && !!BBY['20261126_b01']`)) {
  await js(`location.hash = '#round4/cup1'`); await settle();
  check('rest strip: a block the series does not cover says so', await js(`$$('#pbody .rsnone').some(x => x.textContent.includes('not computed'))`));
}
if (await js(`REST.entries.length > 0 && !!BBY['20261029_b01']`)) {
  await js(`location.hash = '#round1/cup5'`); await settle();
  check('rest strip: a cup left out of the analysis says so, with no legend',
    await js(`$$('#pbody .rsnone').some(x => x.textContent.includes('not in the analysis')) && !$('#pbody .rslegend')`));
  await js(`location.hash = '#round1/cup1'`); await settle();
  check('rest strip: an ant the catalog does not list is flagged', await js(`$$('#pbody .rslabel.warn').some(x => x.textContent.includes('the catalog lists no ant here'))`));
}

// Layers, shortcut, search (over the whole period: the timeline keeps the zoom of the round opened last)
await js(`location.hash = ''`); await settle();
await click('#tlall'); await settle();
await js(`(() => { for (const k of ['incid', 'proc']) { const i = $('[data-layer="' + k + '"]'); i.checked = true; i.dispatchEvent(new Event('change', {bubbles: true})); } })()`);
await settle();
const lay = await js(`({marks: $$('#tl .tl-ev circle').length, strips: $$('#tl rect[data-tip*="ArUco"]').length})`);
check('incidents layer draws markers', lay.marks > 0, `${lay.marks} markers`);
check('processing layer draws strips', lay.strips > 0, `${lay.strips} strips`);
await shot('5_layers');
await click('[data-sc="baseline"]'); await settle();
const sc = await js(`({hl: $$('.tl-block.hl').length, dim: $$('.tl-block.dim').length})`);
check('shortcut highlights matching blocks', sc.hl > 0 && sc.dim > 0, `${sc.hl} highlighted, ${sc.dim} dimmed`);
await shot('6_shortcut');
await click('[data-sc="baseline"]');
for (const [q, min] of [['81', 1], ['cup 12', 1], ['11-18', 1], ['ID 30', 1], ['11-12', 1], ['10-27', 1]]) {
  const n = await js(`(() => { $('#q').value = ${JSON.stringify(q)}; $('#q').dispatchEvent(new Event('input')); return $$('#qres button').length; })()`);
  check(`search "${q}"`, n >= min, `${n} results`);
}
await click('#qres button'); await settle();
check('search result opens the panel', await js(`document.body.classList.contains('panel-open')`));
await js(`document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape'}))`); await settle();
await js(`document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape'}))`); await settle();
check('Escape closes the panel', await js(`!document.body.classList.contains('panel-open')`));

// CSV export (capture the blob instead of downloading)
const csv = await js(`(async () => { const out = {}; const orig = URL.createObjectURL; const blobs = [];
  URL.createObjectURL = b => { blobs.push(b); return 'blob:x'; };
  HTMLAnchorElement.prototype.click = function () {};
  for (const k of ['blocks', 'events', 'ants']) { CSV[k](); out[k] = (await blobs[blobs.length - 1].text()).split('\\r\\n').length - 1; }
  URL.createObjectURL = orig; return {...out, nb: BLOCKS.length, ne: EVENTS.length, na: OCC.length}; })()`);
check('blocks.csv has one row per block', csv.blocks === csv.nb, `${csv.blocks}`);
check('events.csv has one row per event', csv.events === csv.ne, `${csv.events}`);
check('ants.csv has one row per occupant', csv.ants === csv.na, `${csv.ants}`);

// Dark theme
await click('#theme'); await settle();
check('dark theme', await js(`document.documentElement.dataset.theme === 'dark'`));
await js(`location.hash = '#round' + ROUNDS[ROUNDS.length - 1].round`); await settle();
await shot('7_dark_round');

check('no page errors or warnings', errors.length === 0, errors.slice(0, 5).join(' | '));
log(failed ? `${failed} check(s) FAILED` : 'all checks passed');
fs.writeFileSync(path.join(outDir, `e2e_log_${stamp}.txt`), logLines.join('\n') + '\n');
ws.close(); chrome.kill();
setTimeout(() => { try { fs.rmSync(profile, {recursive: true, force: true}); } catch { /* Chrome may still hold files */ } process.exit(failed ? 1 : 0); }, 500);

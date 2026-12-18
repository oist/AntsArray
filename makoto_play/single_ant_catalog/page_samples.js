'use strict';
/* The ants in the analyses (samples.tsv + sample_ants.tsv, counted by samples.py): how many ants each analysis
   used, per round and group. The overview shows the analyses by round, a round card the ants of its round over
   all its analyses, and the round panel its analyses one by one with what counts as a used ant. */
const SAMPLES = D.samples || {analyses: [], rounds: {}, total: {ants: 0, round_sum: 0}};
const SAMPLE_ROUNDS = ROUNDS.filter(r => SAMPLES.rounds[r.round]);
const sampleOf = (a, rid) => a.rounds.find(x => x.round === rid);
const groupsText = groups => groups.map(([g, n]) => `${g} ${n}`).join(' · ');
const roundLabel = rid => (RBY[rid] ? RBY[rid].label : `round ${rid}`);
const DASH = '<span class="muted">–</span>';

function samplesChip(r) {
  const s = SAMPLES.rounds[r.round];
  return s ? `<span class="chip">${plural(s.n, 'ant')} analysed</span>` : '';
}

/* "33 of them were in Round 3 already", for a round that reuses ants of an earlier one. */
const alsoText = s => s.also_in.map(([rid, k]) => `${k} of them ${k === 1 ? 'was' : 'were'} in ${roundLabel(rid)} already`).join('; ');

function samplesTotal() {
  const t = SAMPLES.total, reused = SAMPLE_ROUNDS.filter(r => SAMPLES.rounds[r.round].also_in.length);
  const why = reused.length ? ` The rounds add up to ${t.round_sum}, because ${reused.map(r => SAMPLES.rounds[r.round].also_in
    .map(([rid, k]) => `${r.label} reused ${plural(k, 'ant')} of ${roundLabel(rid)}`).join(', ')).join(' and ')}; each is counted once here.` : '';
  return `<p><b>All rounds: ${plural(t.ants, 'different ant')}</b> in at least one analysis.${esc(why)}</p>`;
}

function renderSamples() {
  const host = $('#samples');
  if (!SAMPLES.analyses.length) { host.hidden = true; host.innerHTML = ''; return; }
  const head = SAMPLE_ROUNDS.map(r => `<th class="num"><a${goAttr({r: r.round})}>${esc(r.label)}</a></th>`).join('');
  const rows = SAMPLES.analyses.map(a => `<tr data-analysis="${esc(a.id)}"><td>${esc(a.title)} <span class="muted">(${esc(a.made)})</span></td>${
    SAMPLE_ROUNDS.map(r => {
      const x = sampleOf(a, r.round);
      if (!x) return `<td class="num">${DASH}</td>`;
      return `<td class="num"${x.groups.length ? ` data-tip="${esc(groupsText(x.groups))}"` : ''}>${x.n}</td>`;
    }).join('')}</tr>`).join('');
  const any = SAMPLE_ROUNDS.map(r => `<td class="num"><b>${SAMPLES.rounds[r.round].n}</b></td>`).join('');
  host.hidden = false;
  host.innerHTML = `<h2>Ants in the analyses</h2>
    <p class="muted">How many ants each analysis used, by round. An ant counts once in a round, however many analyses
      used it. Point at a number for its groups; open a round for what counts as a used ant in each analysis and for the tables.</p>
    <div class="tblwrap"><table class="samples"><thead><tr><th>Analysis (made)</th>${head}</tr></thead><tbody>${rows}</tbody>
      <tfoot><tr><th>In any analysis</th>${any}</tr></tfoot></table></div>${samplesTotal()}`;
}

function roundSamples(r) {
  const s = SAMPLES.rounds[r.round];
  if (!s) return '';
  const rows = SAMPLES.analyses.filter(a => sampleOf(a, r.round)).map(a => {
    const x = sampleOf(a, r.round);
    return `<tr data-analysis="${esc(a.id)}"><td><b>${esc(a.title)}</b><div class="muted">made ${esc(a.made)}</div></td>
      <td class="num">${x.n}</td><td class="grp">${x.groups.length ? x.groups.map(([g, n]) => `<div>${esc(g)} ${n}</div>`).join('') : DASH}</td>
      <td>${esc(a.counted)}<div class="muted">Counted from ${a.tables.map(srcHtml).join(', ')}</div>${srcLine(`${a.id}: ${a.source}`)}</td></tr>`;
  }).join('');
  return `<h3>Ants in the analyses</h3>
    <p><b>${plural(s.n, 'different ant')}</b> in at least one analysis of this round${s.also_in.length ? ` (${esc(alsoText(s))})` : ''}.</p>
    <table class="samples"><thead><tr><th>Analysis</th><th>Ants</th><th>By group</th><th>An ant counts when</th></tr></thead>
      <tbody>${rows}</tbody></table>`;
}

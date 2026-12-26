(() => {
const $ = (id) => document.getElementById(id);
const form = $('dx-form'), input = $('dx-repo'), go = $('dx-go'), out = $('dx-out'), status = $('dx-status'), picks = [...$('dx-picks').children];
const esc = (v) => String(v).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const nf = (v, d = 0) => v.toLocaleString('en-US', { maximumFractionDigits: d });
const size = (mib) => mib >= 1024 ? `${nf(mib / 1024, 2)} GiB` : `${nf(mib, mib < 10 ? 1 : 0)} MiB`;
const params = (n) => n >= 1e9 ? `${nf(n / 1e9, 2)}B` : `${nf(n / 1e6, 1)}M`;
const facts = (rows) => `<dl class="facts">${rows.filter(Boolean).map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>`;
const card = (title, tag, big, unit, text, rows, extra = '') => `<div class="dx-card"><h3>${esc(title)}<span class="tag">${esc(tag)}</span></h3><p class="big">${esc(big)}<span>${esc(unit)}</span></p><p>${esc(text)}</p>${facts(rows)}${extra}</div>`;
let ctl = null;

function anatomyCard(a) {
  const kind = { moe: 'Mixture of experts', hybrid: 'Hybrid', dense: 'Dense', ternary: 'Ternary' }[a.type] + (a.is_moe && a.is_hybrid ? ', hybrid layers' : '');
  const m = a.measured, g = a.grouped;
  return card('Durable Object layout', 'Estimated', nf(a.ms_per_token), 'ms/token', `${nf(a.hops_per_token)} hops, one after another, for every token. ${a.hops_formula === 'L + 2' ? 'One hop per layer, plus embedding and head.' : a.is_moe ? 'Expert layers take a second hop.' : 'Layers too big for one object take a second hop.'}`, [
    ['Type', `${kind} (${a.model_type})`],
    ['Layers, width, vocab', `${nf(a.num_hidden_layers)}, ${a.hidden_size ? nf(a.hidden_size) : 'unknown'}, ${a.vocab_size ? nf(a.vocab_size) : 'unknown'}`],
    a.is_moe && ['Experts', `${a.num_local_experts ?? 'unknown'} per layer, ${a.num_experts_per_tok ?? 'unknown'} used per token`],
    ['Parameters', a.is_moe ? `${params(a.total_params)}, ${params(a.active_params_per_token)} used per token` : params(a.total_params)],
    [a.type === 'ternary' ? 'Packed size in R2' : '4-bit size in R2', size(a.packed.mib)],
    ['Hops per token', `${nf(a.hops_per_token)} (${a.hops_formula.replaceAll('*', ' × ')})`],
    ['Durable Objects', `${nf(a.durable_objects)} at up to ${a.slice_mib} MiB each`],
    ['Peak memory per object', `about ${nf(a.est_peak_ram_mib)} of ${a.ram_ceiling_mib} MiB`],
    ['Cold wake', `about ${nf(a.cold_wake_s, 1)} s`],
    g && ['If small layers share objects', `${nf(g.durable_objects)} objects, ${nf(g.hops_per_token)} hops, ${nf(g.ms_per_token)} ms/token`],
    m && ['Measured run', `${m.ms_per_token} ms/token on ${m.durable_objects} objects, ${m.where}`]
  ]);
}

function healthCard(h) {
  const t = h.trainability, m = h.metrics, dt = Object.entries(h.header.dtypes).filter(([, v]) => v >= .1).map(([k, v]) => `${k} ${nf(v, 1)}%`).join(', ');
  const pct = (v) => v == null ? 'not measured' : `${nf(v, 2)}%`;
  const text = h.verified ? 'Trainability score from a real weight-xray scan of sampled weights. The status is the worst single check, so a high score can still say FAIL.'
    : `Starting guess only: the median score of the models we have scanned, which ran from ${nf(t.range[0])} to ${nf(t.range[1])}. Headers cannot show dead neurons or outliers. Run the scan for a real score.`;
  const rows = h.verified ? [
    ['weight-xray status', h.overall_status],
    ['Dead neurons', pct(m.exact_dead_pct)],
    ['Outliers', `${m.outliers.status}, ${nf(m.outliers.metrics.max_spike_ratio, 1)}× spike`],
    ['Effective rank', `${m.effective_rank.status}, lowest ${nf(m.effective_rank.metrics.min_stable_rank, 1)}`],
    ['Norms', `${m.norm_gammas.status}, largest ${nf(m.norm_gammas.metrics.max_abs_gamma, 1)}`],
    ['Routers', m.moe_routers.status === 'SKIP' ? 'none (dense)' : `${m.moe_routers.status}, not part of the score`],
    ['Stored as', dt]
  ] : [...h.checks.map((c) => [c.name, `${c.status}. ${c.note}`]), ['Stored as', dt]];
  return card('Weight health', h.verified ? 'Verified' : 'Estimated', nf(t.score), h.verified ? `/100 ${t.band.toLowerCase()}` : '/100 unscanned', text, rows,
    `<div class="dx-cmd"><code>${esc(h.command)}</code><button type="button" class="link" data-copy="${esc(h.command)}">Copy</button></div>`);
}

function pruneCard(p, moe) {
  const known = p.basis === 'sampled weights';
  const text = known ? (p.dead_pct.high ? 'The scan found some dead neurons, but too few in any one place to remove at 128 alignment.' : 'The scan found no dead neurons, so there is nothing to trim for free.')
    : 'Most models we scanned had no dead neurons, so expect nothing. The upper figure uses the worst rate we have seen.';
  return card('Ragged pruning', known ? 'Verified' : 'Estimated', size(p.savings_mib.typical).split(' ')[0], `${size(p.savings_mib.typical).split(' ')[1]} likely saved`, text, [
    [moe ? 'Expert weights' : 'Feed-forward weights', `${size(p.ffn_mib)}, ${nf(p.ffn_share_pct)}% of the model`],
    ['Dead neurons', known ? `${nf(p.dead_pct.high, 2)}% of sampled` : `${nf(p.dead_pct.typical, 2)}% typical, ${nf(p.dead_pct.high, 2)}% worst seen`],
    ['Most it could save', size(p.savings_mib.high)],
    p.ffn_width && [`Width of each ${p.unit}`, nf(p.ffn_width)],
    p.min_dead_pct_at_128_align && ['Dead share needed to save at 128 alignment', `${nf(p.min_dead_pct_at_128_align, 1)}% of one ${p.unit}`],
    ['Can trim unevenly', moe ? 'Yes, expert by expert' : 'Yes, layer by layer']
  ]);
}

function lobeCard(l) {
  if (!l.cartridge_bytes) return card('.lobe cartridge', 'Estimated', 'n/a', '', l.reason, []);
  return card('.lobe cartridge', l.loads_today ? 'Verified' : 'Estimated', nf(l.cartridge_kib, 1), 'KiB', l.reason, [
    ['Loads today', l.loads_today ? 'Yes' : 'No'],
    ['Room on the head object', l.fits ? `Yes, ${nf(l.headroom_mib)} MiB free` : 'No'],
    ['Rank', l.rank],
    ['Stacked at once', `up to ${l.max_stack}`]
  ]);
}

function ggufCard(g, file) {
  return card('GGUF header', g.metadata_complete ? 'Complete' : 'Partial', `v${g.version}`, `${nf(g.tensor_count)} tensors`, 'Zero-download HTTP Range scan of the first 64 KiB of the GGUF file.', [
    ['File', file],
    ['Architecture', g.architecture || 'unknown'],
    ['KV metadata read', `${nf(g.kv_parsed)} of ${nf(g.kv_count)}`],
    g.vocab_size && ['Vocab size', nf(g.vocab_size)],
    g.file_type != null && ['GGUF file_type', String(g.file_type)]
  ]);
}

function render(d) {
  const r = d.read;
  const third = d.prune ? pruneCard(d.prune, d.anatomy.is_moe) : d.gguf ? ggufCard(d.gguf, d.file) : '';
  const jsonHref = `/api/dissect?repo=${encodeURIComponent(d.repo)}${d.file ? `&gguf=${encodeURIComponent(d.file)}` : ''}`;
  out.innerHTML = `<div class="dx-grid">${d.anatomy ? anatomyCard(d.anatomy) : ''}${healthCard(d.health)}${third}${lobeCard(d.lobe)}</div>
    <div class="dx-foot"><span>Read ${nf(r.header_bytes / 1024)} KiB of headers from ${r.files_read} of ${r.files_total} ${r.files_total === 1 ? 'file' : 'files'}${d.file ? ` (${esc(d.file)})` : ''}${r.exact ? '' : d.gguf ? ' (tokenizer array truncated at 64 KiB)' : '. The rest was filled in from matching layers'}. The table above uses 30 MiB per object, so its counts differ.</span><a class="link" href="${jsonHref}">JSON</a><a class="link" href="https://huggingface.co/${esc(d.repo)}">Hugging Face</a></div>`;
  out.hidden = false;
}

const mark = () => picks.forEach((b) => b.setAttribute('aria-pressed', String(b.textContent === input.value.trim())));
const say = (text, bad = false) => { status.textContent = text; status.classList.toggle('bad', bad); input.setAttribute('aria-invalid', String(bad)); };

async function run() {
  const repo = input.value.trim().replace(/^https?:\/\/(www\.)?huggingface\.co\//, '').replace(/^\/+|[?#].*$/g, '').split('/').slice(0, 2).join('/');
  input.value = repo; mark();
  ctl?.abort(); const mine = ctl = new AbortController();
  go.disabled = true; out.setAttribute('aria-busy', 'true'); say(`Reading ${repo || 'repo'}…`);
  try {
    const res = await fetch(`/api/dissect?repo=${encodeURIComponent(repo)}`, { signal: mine.signal });
    const d = await res.json();
    if (!res.ok) throw new Error(d.message);
    render(d); say(`${d.repo}: ${params(d.anatomy.total_params)} parameters, ${nf(d.anatomy.hops_per_token)} hops per token.`);
    history.replaceState(null, '', `?repo=${d.repo}#dissect`);
  } catch (e) {
    if (mine !== ctl) return;
    out.hidden = true; say(e instanceof SyntaxError || e instanceof TypeError ? 'Could not reach the dissect service. Try again.' : e.message, true);
  } finally {
    if (mine === ctl) { go.disabled = false; out.removeAttribute('aria-busy'); }
  }
}

form.onsubmit = (e) => { e.preventDefault(); run(); };
input.oninput = mark;
$('dx-picks').onclick = (e) => { const b = e.target.closest('button'); if (b) { input.value = b.textContent; run(); } };
out.onclick = async (e) => {
  const b = e.target.closest('[data-copy]'); if (!b) return;
  try { await navigator.clipboard.writeText(b.dataset.copy); b.textContent = 'Copied'; } catch { b.textContent = 'Copy failed'; }
  setTimeout(() => { b.textContent = 'Copy'; }, 1500);
};
mark();
const linked = new URLSearchParams(location.search).get('repo');
if (linked) { input.value = linked; run(); }
})();

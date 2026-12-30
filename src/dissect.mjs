// Open Weight Dissection Bench: reads config.json + safetensors headers over HTTP Range and works out how a
// checkpoint would sit on Durable Objects. Never downloads tensor data, so nothing here can see weight values.

import { planLobeExecution } from './lobe-pager.mjs';

export const REPO_RE = /^[a-zA-Z0-9._-]+\/[a-zA-Z0-9._-]+$/;
const HF = 'https://huggingface.co';
const MIB = 1048576;
const FIRST_RANGE = 65536;
const MAX_HEADER = 4 * MIB;
const MAX_SHARDS = 16;

export const MODEL = {
  q4BytesPerParam: 0.5625,      // q4_0 blocks: 4 bits + shared scale. Same constant as the 51-model table.
  ternaryBytesPerParam: 0.25,   // BitNet t2 projections; embeddings stay q4.
  sliceMib: 60,                 // weights per DO. 60 MiB slices ran on edge (receipt E2, 13 pairs).
  runtimeMib: 28,               // Wasm, KV and buffers: 58.13 MiB peak measured on 30 MiB slices.
  ramCeilingMib: 128,
  // Relative least squares over the 42 non-ternary rows in public/data.js: 7% median error, 23% worst.
  msPerHop: 5.3, msPerActiveB: 10.84,
  ternaryMsPerHop: 6.43, ternaryMsPerActiveB: 0.14, // same fit over the 9 ternary rows: 10% median, 22% worst
  // Least squares over all 51 rows in public/data.js.
  coldBaseS: 0.377, coldSPerMib: 0.00181
};

// Warm medians already published on the page.
export const MEASURED = {
  'liquidai/lfm2-1.2b': { ms_per_token: 90, durable_objects: 19, where: 'local workerd' },
  'unsloth/gemma-3-270m-it': { ms_per_token: 65, durable_objects: 7, where: 'local workerd' },
  'microsoft/bitnet-b1.58-2b-4t': { ms_per_token: 96, durable_objects: 17, where: 'local workerd' },
  // Median of the 20 warm edge runs in public/data.js (13 pairs at 60 MiB). The fastest was 397.
  'nvidia/nemotron-labs-cascade-3-30b-a3b': { ms_per_token: 587, durable_objects: 1489, where: 'Cloudflare edge' }
};

export class DissectError extends Error {
  constructor(status, code, message) { super(message); this.status = status; this.code = code; }
}

export function validateRepo(raw) {
  const repo = String(raw ?? '').trim();
  const bad = !repo || repo.length > 200 || !REPO_RE.test(repo) || repo.split('/').some((p) => /^\.+$/.test(p));
  if (bad) throw new DissectError(400, 'invalid_repo', 'Use a Hugging Face repo ID like LiquidAI/LFM2-1.2B.');
  return repo;
}

/* ---------- safetensors ---------- */
const DTYPE_BITS = { F64: 64, I64: 64, U64: 64, F32: 32, I32: 32, U32: 32, F16: 16, BF16: 16, I16: 16, U16: 16, F8_E4M3: 8, F8_E5M2: 8, I8: 8, U8: 8, BOOL: 8, F4: 4 };
const FLOATS = new Set(['F64', 'F32', 'F16', 'BF16', 'F8_E4M3', 'F8_E5M2']);

export function headerLength(bytes) {
  if (bytes.byteLength < 8) throw new DissectError(422, 'bad_safetensors', 'The safetensors file is too short to hold a header.');
  const n = Number(new DataView(bytes.buffer, bytes.byteOffset, 8).getBigUint64(0, true));
  if (n < 2 || n > MAX_HEADER) throw new DissectError(422, 'bad_safetensors', `Safetensors header length ${n} is outside the ${MAX_HEADER} byte limit.`);
  return n;
}

export function parseSafetensorsHeader(bytes) {
  const n = headerLength(bytes);
  if (bytes.byteLength < 8 + n) throw new DissectError(422, 'bad_safetensors', 'The safetensors header is truncated.');
  let json;
  try { json = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + n))); }
  catch { throw new DissectError(422, 'bad_safetensors', 'The safetensors header is not valid JSON.'); }
  const out = [];
  for (const [name, t] of Object.entries(json)) {
    if (name === '__metadata__') continue;
    if (!t || !Array.isArray(t.shape) || typeof t.dtype !== 'string') throw new DissectError(422, 'bad_safetensors', 'The safetensors header has a malformed tensor entry.');
    out.push({ name, dtype: t.dtype, shape: t.shape });
  }
  return out;
}

/* ---------- config ---------- */
const num = (...v) => { for (let x of v) { if (Array.isArray(x)) x = x[0]; if (typeof x === 'number' && Number.isFinite(x)) return x; } return null; };

export function readConfig(root) {
  const c = root.text_config || root.llm_config || root.language_config || root;
  const q = root.quantization_config || c.quantization_config || root.quantization || null;
  const group = q?.config_groups && Object.values(q.config_groups)[0];
  const method = q ? String(q.quant_method || (root.quantization ? 'mlx' : 'unknown')).toLowerCase() : null;
  const bits = !q ? null : method === 'mxfp4' ? 4 : method === 'bitnet' ? 2
    : num(q.bits, q.w_bit, group?.weights?.num_bits, q.load_in_4bit ? 4 : null, q.load_in_8bit ? 8 : null);
  const experts = num(c.n_routed_experts, c.num_local_experts, c.num_experts, c.moe_num_primary_experts, c.moe_num_experts, c.ffn_config?.moe_num_experts);
  const layerTypes = Array.isArray(c.layer_types) ? c.layer_types : [];
  const modelType = String(c.model_type || root.model_type || 'unknown');
  return {
    modelType,
    architecture: String(root.architectures?.[0] || c.architectures?.[0] || 'unknown'),
    layers: num(c.num_hidden_layers, c.n_layer, c.n_layers, c.num_layers),
    hidden: num(c.hidden_size, c.n_embd, c.d_model),
    vocab: num(c.vocab_size, root.vocab_size),
    experts: experts > 1 ? experts : null,
    expertsPerTok: experts > 1 ? num(c.num_experts_per_tok, c.experts_per_token, c.moe_num_active_primary_experts, c.moe_topk, c.moe_k, c.moe_top_k, c.ffn_config?.moe_top_k) : null,
    ffnWidth: num(experts > 1 ? c.moe_intermediate_size ?? c.moe_ffn_hidden_size : null, c.intermediate_size, c.n_inner, c.ffn_dim),
    encoder: !!(root.is_encoder_decoder || c.is_encoder_decoder) || (root.architectures || []).some((x) => /MaskedLM|EncoderModel|Classification/.test(x)),
    tied: c.tie_word_embeddings ?? root.tie_word_embeddings ?? null,
    hybrid: layerTypes.some((t) => /conv|mamba|linear|recurrent|ssm/i.test(t)) || /mamba|lfm2|jamba|falcon_h1|nemotron_h|zamba|bamba|recurrent|granitemoehybrid/i.test(modelType),
    quant: q ? { method, bits } : null
  };
}

/* ---------- tensor roles ---------- */
const SIDE = /inv_freq|absmax|quant_map|quant_state|nested_|zero_point|qzeros|g_idx|weight_shape|[._]q?scales?$|\.biases$/;
const OTHER = /vision|visual|audio|image_|multi_modal|mm_projector|(^|[._])mtp([._]|$)/i;

export function roleOf(name) {
  if (SIDE.test(name)) return 'side';
  if (OTHER.test(name)) return 'other';
  if (/(^|\.)(experts|switch_mlp)\.|block_sparse_moe\.(input|output)_linear/.test(name)) return 'expert';
  if (/(^|\.)(lm_head|embed_out)\.|^output\.weight$/.test(name)) return 'head';
  if (/(^|\.)(embed_tokens|embeddings?|wte|word_embeddings|tok_embeddings)\.(q?weight|weight_packed)$/.test(name)) return 'embed';
  if (/router|\.gate\.|gate_inp/.test(name)) return 'router';
  if (/norm|(^|\.)ln_/i.test(name)) return 'norm';
  return 'body';
}
const layerOf = (name) => { const m = /(?:^|\.)(?:layers|h|blocks|block)\.(\d+)\./.exec(name); return m ? +m[1] : null; };
const MIXER = /attn|attention|mamba|\.conv\.|q_proj|qkv|conv1d|A_log|\.temporal_block\./i;
const FFN = /mlp|feed_forward|ffn|block_sparse_moe|\.fc[12]\./i;

function paramCount(t, quant) {
  const n = t.shape.reduce((a, b) => a * b, 1);
  if (FLOATS.has(t.dtype)) return n;
  if (!quant) return /^(U8|I8)$/.test(t.dtype) ? n : 0; // stray integer buffers are not parameters
  return quant.bits ? n * (DTYPE_BITS[t.dtype] || 8) / quant.bits : n;
}

export function tally(tensors, cfg) {
  const r = { roles: { embed: 0, head: 0, router: 0, norm: 0, body: 0, expert: 0, other: 0 }, dtypes: {}, bytes: 0, layers: new Map(), tensors: tensors.length, ffn: 0, normTensors: 0, routerTensors: 0, lowBitSensitive: 0, packed: 0 };
  let maxExpert = -1;
  for (const t of tensors) {
    const n = t.shape.reduce((a, b) => a * b, 1);
    r.bytes += n * (DTYPE_BITS[t.dtype] || 8) / 8;
    const l = layerOf(t.name);
    // Layers past num_hidden_layers are draft heads (DeepSeek-V3 MTP), not part of the decode path.
    const role = cfg.layers && l !== null && l >= cfg.layers && roleOf(t.name) !== 'side' ? 'other' : roleOf(t.name);
    if (role === 'side') continue;
    const p = paramCount(t, cfg.quant);
    r.roles[role] += p;
    r.dtypes[t.dtype] = (r.dtypes[t.dtype] || 0) + p;
    if (role === 'other') continue;
    if (!FLOATS.has(t.dtype)) r.packed += p;
    if (role === 'norm') r.normTensors++;
    if (role === 'router') r.routerTensors++;
    if ((role === 'norm' || role === 'router') && (DTYPE_BITS[t.dtype] || 8) <= 8) r.lowBitSensitive++;
    if (l === null || role === 'embed' || role === 'head') continue;
    if (!r.layers.has(l)) r.layers.set(l, { trunk: 0, expert: 0, mixer: false });
    const L = r.layers.get(l);
    if (role === 'expert') {
      L.expert += p; r.ffn += p;
      const e = /experts\.(\d+)\./.exec(t.name); if (e) maxExpert = Math.max(maxExpert, +e[1]);
    } else {
      L.trunk += p;
      if (MIXER.test(t.name)) L.mixer = true; else if (role === 'body' && FFN.test(t.name)) r.ffn += p;
    }
  }
  r.expertsSeen = maxExpert + 1;
  return r;
}

/* ---------- DO anatomy ---------- */
const round = (v, d = 0) => { const k = 10 ** d; return Math.round(v * k) / k; };
export const estimateMs = (hops, activeB, ternary = false) => Math.round((ternary ? MODEL.ternaryMsPerHop : MODEL.msPerHop) * hops + (ternary ? MODEL.ternaryMsPerActiveB : MODEL.msPerActiveB) * activeB);

export function anatomy(cfg, t) {
  const ternary = cfg.quant?.method === 'bitnet';
  const bodyBpp = ternary ? MODEL.ternaryBytesPerParam : MODEL.q4BytesPerParam;
  const mib = (p, bpp = bodyBpp) => p * bpp / MIB;
  const slices = (m) => m > 0 ? Math.ceil(m / MODEL.sliceMib) : 0;

  const layers = [...t.layers.values()];
  const L = layers.length;
  if (!L || !t.roles.embed || cfg.encoder) throw new DissectError(422, 'unsupported_layout', 'No decoder layers and token embedding found in the safetensors headers. The bench covers text generation models.');
  const moe = t.roles.expert > 0;
  const experts = moe ? cfg.experts || t.expertsSeen || null : null;
  const perTok = moe ? cfg.expertsPerTok : null;

  const dropHead = cfg.tied === true && t.roles.head > 0;
  const head = dropHead ? 0 : t.roles.head;
  const tied = head === 0;
  const body = t.roles.body + t.roles.norm + t.roles.router + t.roles.expert;
  const params = t.roles.embed + head + body;
  const active = params - (tied ? 0 : t.roles.embed) - t.roles.expert + (moe && experts && perTok ? t.roles.expert * perTok / experts : t.roles.expert);

  // One stage per layer. Experts add a second stage unless the whole layer is experts (Nemotron-H).
  // A dense layer too big for one slice splits into attention then FFN.
  const anyMixer = layers.some((l) => l.mixer);
  let expertStages = 0, splitStages = 0, layerDos = 0, peak = 0, maxLayer = 0;
  for (const l of layers) {
    const tm = mib(l.trunk), em = mib(l.expert), ts = slices(tm), es = slices(em);
    if (l.expert && (l.mixer || !anyMixer)) expertStages++;
    if (!l.expert && ts > 1) splitStages++;
    layerDos += ts + es;
    peak = Math.max(peak, ts ? tm / ts : 0, es ? em / es : 0);
    maxLayer = Math.max(maxLayer, tm + em);
  }
  const embedMib = mib(t.roles.embed, MODEL.q4BytesPerParam), headMib = mib(head, MODEL.q4BytesPerParam);
  const ends = slices(embedMib) + slices(headMib);
  const headSlice = tied ? embedMib / slices(embedMib) : headMib / slices(headMib);
  peak = Math.max(peak, embedMib / slices(embedMib), headSlice);
  const hops = L + expertStages + splitStages + 2;
  const dos = layerDos + ends + 1;
  const packedMib = embedMib + headMib + mib(body);
  const activeB = active / 1e9;

  const group = moe || !maxLayer ? 1 : Math.min(L, Math.floor(MODEL.sliceMib / maxLayer));
  const grouped = group > 1 ? (() => { const g = Math.ceil(L / group); return { layers_per_do: group, durable_objects: g + ends + 1, hops_per_token: g + 2, ms_per_token: estimateMs(g + 2, activeB, ternary) }; })() : null;
  const formula = expertStages === L ? '2*L + 2' : `L + ${expertStages ? `${expertStages} expert stages + ` : ''}${splitStages ? `${splitStages} split layers + ` : ''}2`;

  return {
    type: ternary ? 'ternary' : moe ? 'moe' : cfg.hybrid ? 'hybrid' : 'dense',
    is_moe: moe, is_hybrid: cfg.hybrid,
    model_type: cfg.modelType, architecture: cfg.architecture,
    num_hidden_layers: L, hidden_size: cfg.hidden, vocab_size: cfg.vocab,
    num_local_experts: experts, num_experts_per_tok: perTok, moe_layers: layers.filter((l) => l.expert).length,
    total_params: Math.round(params), active_params_per_token: Math.round(active), other_params: Math.round(t.roles.other),
    tied_embeddings: tied, duplicate_head_dropped: dropHead,
    packed: { format: ternary ? 'ternary 2-bit + q4 embeddings' : 'q4', mib: round(packedMib, 1), gib: round(packedMib / 1024, 2) },
    hops_per_token: hops, hops_formula: formula,
    durable_objects: dos,
    slice_mib: MODEL.sliceMib, est_peak_ram_mib: round(peak + MODEL.runtimeMib, 1), ram_ceiling_mib: MODEL.ramCeilingMib,
    cold_wake_s: round(MODEL.coldBaseS + MODEL.coldSPerMib * packedMib, 1),
    ms_per_token: estimateMs(hops, activeB, ternary),
    grouped,
    largest_layer_mib: round(maxLayer, 1), head_slice_mib: round(headSlice, 1)
  };
}

/* ---------- weight health ---------- */
const clip = (x) => Math.max(0, Math.min(1, x));
const logdown = (x, good, bad) => clip(1 - Math.log(Math.max(x, good) / good) / Math.log(bad / good));
export const band = (s) => s >= 75 ? 'HIGH' : s >= 50 ? 'MID' : s >= 25 ? 'LOW' : 'FAIL';

// Trainability Score v1, ported from sota-hillclimb/xray_triage/score.py. Keep the two in step.
export function trainabilityV1(m) {
  const o = m.outliers.metrics, r = m.effective_rank.metrics, g = m.norm_gammas.metrics;
  const bad = (o.fail_tensors + 0.5 * Math.max(0, o.warn_tensors - o.fail_tensors)) / o.tensors_scanned;
  const O = 0.5 * logdown(o.max_spike_ratio, 20, 100) + 0.5 * clip(1 - bad / 0.5);
  const R = 0.5 * clip(Math.log(Math.max(r.min_stable_rank, 2) / 2) / Math.log(15)) + 0.5 * clip((r.min_rank_99_ratio - 0.5) / 0.45);
  const G = 0.45 * logdown(g.max_abs_gamma, 5, 500) + 0.35 * logdown(g.max_dead_pct, 1, 25) + 0.2 * clip(1 - g.max_negative_pct / 10);
  const Q = g.nonfinite_total || m.quant_corruption.status === 'FAIL' ? 0 : m.quant_corruption.status === 'WARN' ? 0.9 : 1;
  const f = (x) => Math.max(x, 0.01);
  const score = 100 * Q * f(O) ** 0.3 * f(R) ** 0.35 * f(G) ** 0.35;
  return { score: round(score, 1), components: { outliers: round(O, 3), effective_rank: round(R, 3), norm_gammas: round(G, 3), quant: Q } };
}

export const findVerified = (repo, table) => table.models.find((m) => m.repo.toLowerCase() === repo.toLowerCase()) || null;

export function health(repo, cfg, t, a, table) {
  const command = `weight-xray health ${repo} --out ./xray --mode quick`;
  const base = Object.values(t.dtypes).reduce((x, y) => x + y, 0) || 1;
  const header = {
    dtypes: Object.fromEntries(Object.entries(t.dtypes).filter(([, v]) => v).sort((x, y) => y[1] - x[1]).map(([k, v]) => [k, round(v / base * 100, 2)])),
    bits_per_param: round(t.bytes * 8 / base, 2),
    norm_tensors: t.normTensors, router_tensors: t.routerTensors, low_bit_norm_or_router_tensors: t.lowBitSensitive,
    quantization: cfg.quant
  };
  const v = findVerified(repo, table);
  if (v) {
    const s = trainabilityV1(v);
    return {
      verified: true, source: 'weight-xray.json', overall_status: v.overall_status,
      xray_role: 'binary-health-veto', h4_note: 'Binary health veto only (H4: Spearman rho=-0.10 vs param count rho=+1.00). Rank spines with a fixed-budget LoRA probe.',
      trainability: { score: s.score, band: band(s.score), basis: 'score v1 on sampled weights', components: s.components },
      metrics: {
        exact_dead_pct: v.exact_dead_pct, effective_dead_pct: v.effective_dead_pct, near_zero_pct: v.near_zero_pct, zero_elem_pct: v.zero_elem_pct, neg_zero_share_pct: v.neg_zero_share_pct,
        outliers: v.outliers, moe_routers: v.moe_routers, effective_rank: v.effective_rank, norm_gammas: v.norm_gammas, quant_corruption: v.quant_corruption
      },
      audit_note: v.audit_note, receipts: v.receipts, tool: table.tool, header, command
    };
  }
  // Headers show precision and layout, not values. Start from the median scanned score and only mark down.
  const known = table.models.map((m) => trainabilityV1(m).score).sort((x, y) => x - y);
  const mid = known.length % 2 ? known[known.length >> 1] : (known[known.length / 2 - 1] + known[known.length / 2]) / 2;
  const checks = [], add = (name, status, note, factor = 1) => { checks.push({ name, status, note }); return factor; };
  let k = 1;
  const packedShare = t.packed / Math.max(1, a.total_params);
  const f8 = ((t.dtypes.F8_E4M3 || 0) + (t.dtypes.F8_E5M2 || 0)) / base;
  k *= packedShare > 0.05 ? add('Weight precision', 'WARN', `${round(packedShare * 100)}% of parameters are packed integers. Train from the BF16 original.`, 0.5)
    : f8 > 0.05 ? add('Weight precision', 'WARN', `${round(f8 * 100)}% of parameters are FP8. Upcast before training.`, 0.8)
    : add('Weight precision', 'PASS', 'Floating point weights, 16-bit or wider.');
  k *= !t.normTensors ? add('Norm layers', 'WARN', 'No norm tensors found by name.', 0.8)
    : t.lowBitSensitive ? add('Norms and routers', 'FAIL', `${t.lowBitSensitive} norm or router tensors are stored at 8 bits or less.`, 0.5)
    : add('Norms and routers', 'PASS', `${t.normTensors} norm and ${t.routerTensors} router tensors, all 16-bit or wider.`);
  if (a.is_moe && !t.routerTensors) k *= add('MoE routers', 'WARN', 'Expert tensors found but no router by name.', 0.8);
  const score = round(mid * k, 1);
  return {
    verified: false, source: 'safetensors headers', overall_status: 'ESTIMATE',
    xray_role: 'binary-health-veto', h4_note: 'Binary health veto only (H4: Spearman rho=-0.10 vs param count rho=+1.00). Rank spines with a fixed-budget LoRA probe.',
    trainability: { score, band: null, basis: `median of ${known.length} scanned models, marked down for header problems`, range: [known[0], known.at(-1)] },
    checks, header, command
  };
}

/* ---------- prune + lobe ---------- */
export function prune(repo, cfg, t, a, h, table) {
  const bpp = a.type === 'ternary' ? MODEL.ternaryBytesPerParam : MODEL.q4BytesPerParam;
  const ffnMib = t.ffn * bpp / MIB;
  const row = h.verified ? findVerified(repo, table) : null;
  const aligned = row?.pruning_estimate?.ragged_128_gib;
  const rates = table.models.map((m) => m.exact_dead_pct).filter((x) => typeof x === 'number');
  const own = h.verified ? h.metrics.exact_dead_pct : null;
  const known = typeof own === 'number', high = known ? own : Math.max(...rates);
  const typical = known ? own : [...rates].sort((x, y) => x - y)[rates.length >> 1];
  const width = a.is_moe || cfg.ffnWidth ? cfg.ffnWidth : null;
  return {
    basis: known ? 'sampled weights' : h.verified ? (row?.audit_status === 'health_only' ? 'not audited: health-only scan' : 'not measured: fused layout') : 'estimated',
    unit: a.is_moe ? 'expert' : 'layer',
    ffn_mib: round(ffnMib, 1), ffn_share_pct: round(ffnMib / a.packed.mib * 100, 1),
    dead_pct: { typical: round(typical, 2), high: round(high, 2) }, savings_mib: { typical: known && typeof aligned === 'number' ? round(aligned * 1024, 1) : round(ffnMib * typical / 100, 1), high: round(ffnMib * high / 100, 1) },
    ffn_width: width, min_dead_pct_at_128_align: width ? round(Math.min(100, 128 / width * 100), 1) : null,
    note: a.is_moe ? 'Experts are separate slices, so each can keep its own width.' : 'One FFN per layer, so each layer can keep its own width but there are no experts to trim.'
  };
}

export function lobeFit(repo, a) {
  const H = a.hidden_size;
  if (!H) return { fits: false, loads_today: false, reason: 'hidden_size is missing from config.json.' };
  // SPEC.md v2: 20 B header, about 484 B JSON, A and B as f32, 64-dim centroid, CRC32.
  const bytes = 20 + 484 + 2 * 2 * H * 4 + 64 * 4 + 4;
  const used = a.head_slice_mib + MODEL.runtimeMib + 4 * bytes / MIB;
  const today = repo.toLowerCase() === 'liquidai/lfm2-1.2b';
  return {
    fits: used < MODEL.ramCeilingMib, loads_today: today, rank: 2, cartridge_bytes: bytes, cartridge_kib: round(bytes / 1024, 1),
    max_stack: 4, head_do_ram_mib: round(used, 1), headroom_mib: round(MODEL.ramCeilingMib - used, 1),
    reason: today ? 'Published cartridges are bound to this model and load as they are.' : 'There is room, but published cartridges are bound to LFM2-1.2B. This model needs its own spine hash and newly minted cartridges.'
  };
}

/* ---------- execution plan ---------- */
// How to run the 4-bit spine for a one-token verdict and for a 128-token reply. See src/lobe-pager.mjs.
export function executionPlan(a) {
  const mib = (b) => round(b / MIB, 1);
  const plan = (outputTokens) => {
    const p = planLobeExecution({
      totalBytes: a.packed.mib * MIB, layers: a.num_hidden_layers, largestLayerBytes: a.largest_layer_mib * MIB,
      hiddenSize: a.hidden_size ?? undefined, activeExpertRatio: a.active_params_per_token / a.total_params, outputTokens
    });
    const out = { output_tokens: outputTokens, strategy: p.strategy, durable_objects: p.strategy === 'k_do_pipeline' ? a.durable_objects : 1 };
    if (p.strategy === 'sqlite_layer_stream') Object.assign(out, { staging: p.staging, scratchpad_mib: mib(p.scratchpadBytes), sqlite_read_ms_per_pass: p.sqliteIoMsPerPass, sqlite_read_ms_total: p.sqliteIoMsTotal });
    return out;
  };
  return { basis: 'estimated', note: 'SQLite time is reads only, at 165 MB/s. Compute is extra.', one_token: plan(1), reply: plan(128) };
}

/* ---------- fetch ---------- */
async function readUpTo(res, max) {
  const reader = res.body.getReader(), parts = [];
  let n = 0;
  while (n < max) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); n += value.byteLength;
  }
  await reader.cancel().catch(() => {});
  const out = new Uint8Array(Math.min(n, max));
  let at = 0;
  for (const p of parts) { const s = p.subarray(0, out.length - at); out.set(s, at); at += s.length; if (at === out.length) break; }
  return { bytes: out, truncated: n > max };
}

function hub(fetcher, repo) {
  const get = async (file, headers = {}) => {
    let res;
    try { res = await fetcher(`${HF}/${repo}/resolve/main/${file}`, { headers: { 'user-agent': 'edge-model-catalog-dissect/1', ...headers }, signal: AbortSignal.timeout(12000) }); }
    catch (e) { console.warn('hub fetch failed', file, String(e)); throw new DissectError(504, 'hub_unreachable', 'Could not reach Hugging Face. Try again.'); }
    if (res.ok) return res;
    await res.body?.cancel().catch(() => {});
    if (res.status === 404) return null;
    if (res.status === 401 || res.status === 403) throw new DissectError(404, 'not_public', 'That repo does not exist, or it is private or gated. Try a public mirror.');
    if (res.status === 429) throw new DissectError(503, 'hub_rate_limited', 'Hugging Face is rate limiting us. Try again in a minute.');
    throw new DissectError(502, 'hub_error', `Hugging Face returned HTTP ${res.status}.`);
  };
  const json = async (file, max) => {
    const res = await get(file);
    if (!res) return null;
    const { bytes, truncated } = await readUpTo(res, max);
    try { if (!truncated) return JSON.parse(new TextDecoder().decode(bytes)); } catch { /* fall through */ }
    throw new DissectError(422, 'bad_json', `${file} is too large or is not valid JSON.`);
  };
  const header = async (file) => {
    const path = file.split('/').map(encodeURIComponent).join('/');
    // A server that ignores Range sends the whole file, so skip to `start` and stop at `end` either way.
    const range = async (start, end) => {
      const res = await get(path, { range: `bytes=${start}-${end - 1}` });
      if (!res) return null;
      if (res.status === 206) return (await readUpTo(res, end - start)).bytes;
      return (await readUpTo(res, end)).bytes.subarray(start);
    };
    const first = await range(0, FIRST_RANGE);
    if (!first) return null;
    const total = 8 + headerLength(first);
    if (total <= first.length) return { tensors: parseSafetensorsHeader(first), bytes: first.length };
    const rest = await range(first.length, total);
    const all = new Uint8Array(first.length + (rest?.length || 0));
    all.set(first); if (rest) all.set(rest, first.length);
    return { tensors: parseSafetensorsHeader(all), bytes: all.length };
  };
  return { json, header };
}

async function pool(items, n, fn) {
  const out = new Array(items.length); let i = 0;
  await Promise.all(Array.from({ length: Math.min(n, items.length) }, async () => { while (i < items.length) { const k = i++; out[k] = await fn(items[k]); } }));
  return out;
}

export function pickShards(files, max = MAX_SHARDS, required = []) {
  const s = [...new Set(files)].sort();
  if (s.length <= max) return s;
  const req = [...new Set(required)].filter((f) => s.includes(f));
  const picked = new Set(req);
  const target = Math.max(max, req.length);
  for (let i = 0; i < max && picked.size < target; i++) {
    picked.add(s[Math.round(i * (s.length - 1) / (max - 1))]);
  }
  return [...picked].sort();
}

// Shards we skip repeat the same layer shapes, so fill them in from a tensor with the same name pattern.
export function fillFromPatterns(tensors, names) {
  const key = (n) => n.replace(/\d+/g, '#'), seen = new Set(tensors.map((t) => t.name)), shape = new Map(tensors.map((t) => [key(t.name), t]));
  const filled = []; let unresolved = 0;
  for (const n of names) {
    if (seen.has(n)) continue;
    const t = shape.get(key(n));
    if (t) filled.push({ name: n, dtype: t.dtype, shape: t.shape }); else unresolved++;
  }
  return { tensors: tensors.concat(filled), inferred: filled.length, unresolved };
}

async function listGgufFiles(repo, fetcher) {
  try {
    const res = await fetcher(`${HF}/api/models/${repo}/tree/main`, {
      headers: { 'user-agent': 'edge-model-catalog-dissect/1' },
      signal: AbortSignal.timeout(10000)
    });
    if (!res.ok) return [];
    const items = await res.json();
    if (!Array.isArray(items)) return [];
    return items
      .filter((x) => x?.type === 'file' && typeof x.path === 'string' && /\.gguf$/i.test(x.path) && !x.path.includes('..'))
      .map((x) => x.path)
      .sort();
  } catch {
    return [];
  }
}

// Files that sit beside a model but are not the model: vision projectors, LoRA adapters, importance matrices, draft heads.
const GGUF_SIDE_FILE = /(^|[\/._-])(mmproj|lora|imatrix|mtp|draft)([\/._-]|$)/i;

export function pickDefaultGguf(files) {
  if (!files.length) return null;
  const main = files.filter((f) => !GGUF_SIDE_FILE.test(f));
  const pool = main.length ? main : files;
  const end = (q) => new RegExp(`${q}(-00001-of-\\d{5})?\\.gguf$`, 'i');
  const prefs = [end('q4_k_m'), end('q4_k_s'), end('q4_0'), end('p?tq1_0'), end('q8_0'), /q4/i];
  for (const re of prefs) {
    const hit = pool.find((f) => re.test(f));
    if (hit) return hit;
  }
  return pool[0];
}

export async function dissect(rawRepo, { fetcher = (...a) => fetch(...a), table }) {
  const repo = validateRepo(rawRepo), h = hub(fetcher, repo);
  const [config, index] = await Promise.all([h.json('config.json', MIB), h.json('model.safetensors.index.json', 24 * MIB)]);
  if (!config || typeof config !== 'object') {
    const ggufs = await listGgufFiles(repo, fetcher);
    const picked = pickDefaultGguf(ggufs);
    if (picked) {
      const out = await dissectGguf(repo, picked, { fetcher, table });
      return { ...out, gguf_files: ggufs.slice(0, 25) };
    }
    throw new DissectError(404, 'no_config', 'No config.json or .gguf files on the main branch.');
  }

  let tensors, read;
  if (index?.weight_map) {
    const names = Object.keys(index.weight_map), all = new Set(Object.values(index.weight_map));
    if (![...all].every((f) => typeof f === 'string' && /^[\w.\/-]+\.safetensors$/.test(f) && !f.includes('..'))) throw new DissectError(422, 'bad_index', 'The safetensors index lists an unexpected file name.');
    const required = [];
    for (const [name, shard] of Object.entries(index.weight_map)) {
      const role = roleOf(name);
      if (role === 'embed' || role === 'head' || (role === 'norm' && layerOf(name) === null)) required.push(shard);
    }
    const files = pickShards([...all], MAX_SHARDS, required);
    const got = await pool(files, 6, h.header);
    if (got.some((x) => !x)) throw new DissectError(422, 'missing_shard', 'The index lists a safetensors file that is not in the repo.');
    const f = fillFromPatterns(got.flatMap((x) => x.tensors), names);
    tensors = f.tensors;
    read = { files_read: files.length, files_total: all.size, header_bytes: got.reduce((s, x) => s + x.bytes, 0), tensors_inferred: f.inferred, tensors_unresolved: f.unresolved, index_total_size: typeof index.metadata?.total_size === 'number' ? index.metadata.total_size : null };
  } else {
    const one = await h.header('model.safetensors');
    if (!one) {
      const ggufs = await listGgufFiles(repo, fetcher);
      const picked = pickDefaultGguf(ggufs);
      if (picked) {
        const out = await dissectGguf(repo, picked, { fetcher, table });
        return { ...out, gguf_files: ggufs.slice(0, 25) };
      }
      throw new DissectError(422, 'no_safetensors', 'No model.safetensors or .gguf files on the main branch.');
    }
    tensors = one.tensors;
    read = { files_read: 1, files_total: 1, header_bytes: one.bytes, tensors_inferred: 0, tensors_unresolved: 0, index_total_size: null };
  }

  const cfg = readConfig(config), t = tally(tensors, cfg), a = anatomy(cfg, t), w = health(repo, cfg, t, a, table);
  const p = prune(repo, cfg, t, a, w, table);
  const l = lobeFit(repo, a);
  const measured = MEASURED[repo.toLowerCase()] || null;
  return {
    repo, revision: 'main', verified: w.verified,
    provenance: {
      anatomy: measured ? 'measured' : 'estimated',
      health: w.verified ? 'scanned' : 'estimated',
      prune: p.basis === 'sampled weights' ? 'scanned' : p.basis.startsWith('not ') ? 'not_audited' : 'estimated',
      lobe: l.loads_today ? 'measured' : 'estimated'
    },
    anatomy: { ...a, measured },
    health: w,
    prune: p,
    lobe: l,
    execution: executionPlan(a),
    read: { ...read, tensors: tensors.length, checkpoint_bytes: Math.round(t.bytes), exact: read.tensors_inferred === 0 && read.tensors_unresolved === 0 }
  };
}


/* ---------- ±0.0 exact dead-neuron + 32-neuron block sparsity ---------- */
export function analyzeSignedZeroSparsity(bytes, dtype = 'BF16', blockSize = 32) {
  const buf = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const dt = String(dtype).toUpperCase();
  const elemBytes = dt === 'F32' ? 4 : (dt === 'BF16' || dt === 'F16') ? 2 : 0;
  if (!elemBytes) throw new DissectError(422, 'unsupported_dtype', `Unsupported float dtype for signed-zero scan: ${dtype}`);
  const count = Math.floor(buf.byteLength / elemBytes);
  if (count === 0) return { dtype: dt, count: 0, pos_zero: 0, neg_zero: 0, exact_zero_pct: 0, neg_zero_share_pct: 0, block_size: blockSize, all_zero_blocks_pct: 0, ragged_recommended: false };

  let posZero = 0, negZero = 0, allZeroBlocks = 0, totalBlocks = 0;
  for (let bStart = 0; bStart < count; bStart += blockSize) {
    const bEnd = Math.min(count, bStart + blockSize);
    let blockAllZero = (bEnd - bStart) === blockSize;
    for (let i = bStart; i < bEnd; i++) {
      let isZero = false, isNeg = false;
      if (elemBytes === 4) {
        const u = dv.getUint32(i * 4, true);
        isZero = (u & 0x7fffffff) === 0;
        isNeg = (u >>> 31) === 1;
      } else {
        const u = dv.getUint16(i * 2, true);
        isZero = (u & 0x7fff) === 0;
        isNeg = (u >>> 15) === 1;
      }
      if (isZero) {
        if (isNeg) negZero++; else posZero++;
      } else {
        blockAllZero = false;
      }
    }
    if ((bEnd - bStart) === blockSize) {
      totalBlocks++;
      if (blockAllZero) allZeroBlocks++;
    }
  }
  const exactZero = posZero + negZero;
  const exactZeroPct = round((exactZero / count) * 100, 3);
  const negZeroSharePct = exactZero > 0 ? round((negZero / exactZero) * 100, 2) : 0;
  const allZeroBlocksPct = totalBlocks > 0 ? round((allZeroBlocks / totalBlocks) * 100, 3) : 0;
  return {
    dtype: dt,
    count,
    pos_zero: posZero,
    neg_zero: negZero,
    exact_zero_pct: exactZeroPct,
    neg_zero_share_pct: negZeroSharePct,
    block_size: blockSize,
    all_zero_blocks_pct: allZeroBlocksPct,
    ragged_recommended: exactZeroPct >= 5 && allZeroBlocksPct < exactZeroPct * 0.25,
  };
}

/* ---------- Zero-download HTTP Range GGUF v2/v3 header dissector ---------- */
// A real GGUF header is not 64 KiB: tokenizer.ggml.tokens, token_type and merges run to 8-11 MiB on a
// 128k-vocab model. We grow the Range request until the whole metadata block and tensor table parse, up to
// a cap a 128 MiB Worker can hold, and never read tensor data beyond the last header step.
export const GGUF_HEADER_CAP = 32 * MIB;
export const GGUF_RANGE_STEPS = [65536, 262144, MIB, 2 * MIB, 4 * MIB, 6 * MIB, 8 * MIB, 10 * MIB, 12 * MIB, 16 * MIB, 24 * MIB, 32 * MIB];
const GGUF_VAL_SCALAR = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
const GGUF_KEEP_SUFFIX = /(\.block_count|\.embedding_length|\.context_length|\.feed_forward_length|\.expert_feed_forward_length|\.expert_count|\.expert_used_count|\.attention\.head_count|\.attention\.head_count_kv|\.vocab_size|\.attention\.sliding_window|\.attention\.sliding_window_pattern|\.full_attention_interval|\.attention\.recurrent_layers|\.shortconv\.l_cache|\.ssm\.conv_kernel|\.ssm\.state_size)$/;
const GGUF_HYBRID_KEY = /(\.ssm\.|shortconv|sliding_window|full_attention_interval|attention\.recurrent_layers|linear_attn|recurrent)/;
const GGUF_HYBRID_ARCH = /mamba|lfm2|lfm3|jamba|falcon_h1|nemotron_h|granite|qwen3next|qwen35|qwen4exp|rwkv|zamba|minicpm/i;
const GGUF_TERNARY_NAME = /ternary|tq1_0|tq2_0|ptq1|1\.58|tri[-_ ]?1/i;
const GGUF_SPLIT_RE = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i;
const GGUF_MAX_PARTS = 32;
const GGUF_MAX_TENSORS = 200000;

// ggml tensor type ids (ggml.h). Sizes are the block payload; real byte spans come from the tensor offsets.
export const GGUF_TENSOR_TYPES = {
  0: { name: 'f32', block: 1, size: 4 },
  1: { name: 'f16', block: 1, size: 2 },
  2: { name: 'q4_0', block: 32, size: 18 },
  3: { name: 'q4_1', block: 32, size: 20 },
  6: { name: 'q5_0', block: 32, size: 22 },
  7: { name: 'q5_1', block: 32, size: 24 },
  8: { name: 'q8_0', block: 32, size: 34 },
  9: { name: 'q8_1', block: 32, size: 36 },
  10: { name: 'q2_k', block: 256, size: 84 },
  11: { name: 'q3_k', block: 256, size: 110 },
  12: { name: 'q4_k', block: 256, size: 144 },
  13: { name: 'q5_k', block: 256, size: 176 },
  14: { name: 'q6_k', block: 256, size: 210 },
  15: { name: 'q8_k', block: 256, size: 292 },
  16: { name: 'iq2_xxs', block: 256, size: 66 },
  17: { name: 'iq2_xs', block: 256, size: 74 },
  18: { name: 'iq3_xxs', block: 256, size: 98 },
  19: { name: 'iq1_s', block: 256, size: 50 },
  20: { name: 'iq4_nl', block: 32, size: 18 },
  21: { name: 'iq3_s', block: 256, size: 110 },
  22: { name: 'iq2_s', block: 256, size: 82 },
  23: { name: 'iq4_xs', block: 256, size: 136 },
  24: { name: 'i8', block: 1, size: 1 },
  25: { name: 'i16', block: 1, size: 2 },
  26: { name: 'i32', block: 1, size: 4 },
  27: { name: 'i64', block: 1, size: 8 },
  28: { name: 'f64', block: 1, size: 8 },
  29: { name: 'iq1_m', block: 256, size: 56 },
  30: { name: 'bf16', block: 1, size: 2 },
  34: { name: 'tq1_0', block: 256, size: 54 },
  35: { name: 'tq2_0', block: 256, size: 66 }
};
const GGUF_TERNARY_TYPES = new Set([34, 35]);
const GGUF_FILE_TYPES = { 0: 'f32', 1: 'f16', 2: 'q4_0', 3: 'q4_1', 7: 'q8_0', 8: 'q5_0', 9: 'q5_1', 10: 'q2_k', 11: 'q3_k_s', 12: 'q3_k_m', 13: 'q3_k_l', 14: 'q4_k_s', 15: 'q4_k_m', 16: 'q5_k_s', 17: 'q5_k_m', 18: 'q6_k', 19: 'iq2_xxs', 20: 'iq2_xs', 21: 'q2_k_s', 22: 'iq3_xs', 23: 'iq3_xxs', 24: 'iq1_s', 25: 'iq4_nl', 26: 'iq3_s', 27: 'iq3_m', 28: 'iq2_s', 29: 'iq2_m', 30: 'iq4_xs', 31: 'iq1_m', 32: 'bf16', 36: 'tq1_0', 37: 'tq2_0' };
const alignUp = (n, a) => Math.ceil(n / a) * a;

// Split GGUFs are named <stem>-00001-of-0000N.gguf. Read every part, always starting from part 1.
export function ggufSplitParts(file) {
  const m = GGUF_SPLIT_RE.exec(file);
  if (!m) return [file];
  const total = Number(m[3]);
  if (!(total > 1) || total > GGUF_MAX_PARTS) return [file];
  return Array.from({ length: total }, (_, i) => `${m[1]}-${String(i + 1).padStart(5, '0')}-of-${m[3]}.gguf`);
}

export function parseGgufHeader(bytes) {
  const buf = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (buf.byteLength < 24) throw new DissectError(422, 'bad_gguf', 'GGUF header truncated (< 24 bytes).');
  const magic = String.fromCharCode(buf[0], buf[1], buf[2], buf[3]);
  if (magic !== 'GGUF') throw new DissectError(422, 'bad_gguf', `Invalid GGUF magic: ${magic}`);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const dec = new TextDecoder();
  const version = dv.getUint32(4, true);
  if (version < 2 || version > 3) throw new DissectError(422, 'bad_gguf', `Unsupported GGUF version: ${version}`);
  const tensorCount = Number(dv.getBigUint64(8, true));
  const kvCount = Number(dv.getBigUint64(16, true));

  let off = 24;
  let vocabFromTokens = null;
  let cut = false;
  const skipStr = () => {
    if (off + 8 > buf.byteLength) { cut = true; return false; }
    const len = Number(dv.getBigUint64(off, true));
    off += 8;
    if (len < 0 || off + len > buf.byteLength) { cut = true; return false; }
    off += len;
    return true;
  };
  // Strings are only decoded when the key is one we keep: tokenizer arrays and chat templates are skipped in place.
  const readStr = () => {
    if (off + 8 > buf.byteLength) { cut = true; return null; }
    const len = Number(dv.getBigUint64(off, true));
    off += 8;
    if (len < 0 || len > 4 * MIB || off + len > buf.byteLength) { cut = true; return null; }
    const s = dec.decode(buf.subarray(off, off + len));
    off += len;
    return s;
  };
  const readVal = (type, key) => {
    const keep = key.startsWith('general.') || GGUF_KEEP_SUFFIX.test(key);
    if (type === 8) {
      if (!keep) return skipStr() ? '' : null;
      return readStr();
    }
    if (type === 9) {
      if (off + 12 > buf.byteLength) { cut = true; return null; }
      const elemType = dv.getUint32(off, true);
      const count = Number(dv.getBigUint64(off + 4, true));
      off += 12;
      if (key === 'tokenizer.ggml.tokens' && count > 0) vocabFromTokens = count;
      if (elemType in GGUF_VAL_SCALAR) {
        const skip = GGUF_VAL_SCALAR[elemType] * count;
        if (skip < 0 || off + skip > buf.byteLength) { cut = true; return null; }
        off += skip;
        return `[array:${count}]`;
      }
      if (elemType === 8) {
        for (let i = 0; i < count; i++) if (!skipStr()) return null;
        return `[strings:${count}]`;
      }
      cut = true;
      return null;
    }
    const sz = GGUF_VAL_SCALAR[type];
    if (!sz || off + sz > buf.byteLength) { cut = true; return null; }
    let v;
    if (type === 4) v = dv.getUint32(off, true);
    else if (type === 5) v = dv.getInt32(off, true);
    else if (type === 6) v = round(dv.getFloat32(off, true), 6);
    else if (type === 7) v = buf[off] !== 0;
    else if (type === 10) v = Number(dv.getBigUint64(off, true));
    else if (type === 11) v = Number(dv.getBigInt64(off, true));
    else if (type === 12) v = round(dv.getFloat64(off, true), 6);
    else v = buf[off];
    off += sz;
    return v;
  };

  const metadata = {};
  let parsedKv = 0;
  for (let i = 0; i < kvCount; i++) {
    const key = readStr();
    if (key === null || off + 4 > buf.byteLength) { cut = true; break; }
    const vtype = dv.getUint32(off, true);
    off += 4;
    const val = readVal(vtype, key);
    if (val === null) break;
    parsedKv++;
    if (typeof val !== 'string' || !val.startsWith('[')) {
      if (key.startsWith('general.') || GGUF_KEEP_SUFFIX.test(key)) metadata[key] = val;
    }
  }
  const metadataComplete = parsedKv === kvCount && !cut;

  // Tensor table: name, dims, ggml type id, byte offset from the data section start.
  const tensors = [];
  let tensorsParsed = 0;
  if (metadataComplete && tensorCount <= GGUF_MAX_TENSORS) {
    for (let i = 0; i < tensorCount; i++) {
      const name = readStr();
      if (name === null) break;
      if (off + 4 > buf.byteLength) { cut = true; break; }
      const nDims = dv.getUint32(off, true);
      off += 4;
      if (nDims > 8 || off + nDims * 8 + 12 > buf.byteLength) { cut = true; break; }
      const dims = [];
      let params = 1;
      for (let d = 0; d < nDims; d++) { const v = Number(dv.getBigUint64(off, true)); off += 8; dims.push(v); params *= v; }
      const type = dv.getUint32(off, true); off += 4;
      const offset = Number(dv.getBigUint64(off, true)); off += 8;
      tensors.push({ name, dims, params, type, offset });
      tensorsParsed++;
    }
  } else if (metadataComplete) cut = true;
  const tensorTableComplete = tensorsParsed === tensorCount;
  const tensorTypes = {};
  for (const t of tensors) tensorTypes[t.type] = (tensorTypes[t.type] || 0) + 1;

  const arch = metadata['general.architecture'] || null;
  const vocab = metadata[`${arch}.vocab_size`] ?? vocabFromTokens ?? null;
  return {
    format: 'gguf',
    version,
    tensor_count: tensorCount,
    kv_count: kvCount,
    kv_parsed: parsedKv,
    metadata_complete: metadataComplete,
    tensor_table_complete: tensorTableComplete,
    header_complete: metadataComplete && tensorTableComplete,
    architecture: arch,
    name: metadata['general.name'] || null,
    file_type: metadata['general.file_type'] ?? null,
    quantization_version: metadata['general.quantization_version'] ?? null,
    vocab_size: vocab,
    metadata,
    header_bytes: off,
    alignment: num(metadata['general.alignment']) || 32,
    tensors_parsed: tensorsParsed,
    tensor_types: Object.fromEntries(Object.entries(tensorTypes).map(([id, count]) => [id, { name: GGUF_TENSOR_TYPES[id]?.name || 'unknown', count }])),
    tensors,
    bytes_read: buf.byteLength,
  };
}

function ggufQuantBpp(fileType, fileName) {
  const name = String(fileName || '').toUpperCase();
  const ft = GGUF_FILE_TYPES[fileType] || null;
  if (fileType === 0 || ft === 'f32' || /F32/.test(name)) return { label: 'f32', bpp: 4.0 };
  if (fileType === 1 || ft === 'f16' || /F16|BF16/.test(name)) return { label: 'f16', bpp: 2.0 };
  if (ft === 'tq1_0' || /TQ1_0|PTQ1_0/.test(name)) return { label: 'tq1_0', bpp: 54 / 256 };
  if (ft === 'tq2_0' || /TQ2_0|PTQ2_0/.test(name)) return { label: 'tq2_0', bpp: 66 / 256 };
  if (ft === 'q8_0' || /Q8_0/.test(name)) return { label: 'q8_0', bpp: 34 / 32 };
  if (ft === 'q6_k' || /Q6_K/.test(name)) return { label: 'q6_k', bpp: 210 / 256 };
  if (ft === 'q5_k_m' || ft === 'q5_k_s' || /Q5_K/.test(name)) return { label: 'q5_k', bpp: 176 / 256 };
  if (ft === 'q4_k_m' || ft === 'q4_k_s' || /Q4_K_M/.test(name)) return { label: 'q4_k_m', bpp: 144 / 256 };
  if (/Q4_K_S/.test(name)) return { label: 'q4_k_s', bpp: 144 / 256 };
  if (fileType === 2 || ft === 'q4_0' || /Q4_0/.test(name)) return { label: 'q4_0', bpp: MODEL.q4BytesPerParam };
  if (/Q3_K/.test(name)) return { label: 'q3_k', bpp: 110 / 256 };
  if (/Q2_K|IQ2/.test(name)) return { label: 'q2_k', bpp: 84 / 256 };
  return { label: 'unknown', bpp: null };
}

function ggufEstimateAnatomy(parsed, file) {
  const m = parsed.metadata || {};
  const arch = parsed.architecture;
  if (!arch) return null;
  const L = num(m[`${arch}.block_count`]);
  const H = num(m[`${arch}.embedding_length`]);
  if (!L || !H) return null;
  const V = num(parsed.vocab_size, m[`${arch}.vocab_size`]) || 32000;
  const heads = num(m[`${arch}.attention.head_count`]) || 1;
  const kvHeads = num(m[`${arch}.attention.head_count_kv`]) || heads;
  const experts = num(m[`${arch}.expert_count`]);
  const perTok = experts > 1 ? num(m[`${arch}.expert_used_count`]) || 2 : null;
  const F = num(m[`${arch}.expert_feed_forward_length`], m[`${arch}.feed_forward_length`]) || Math.round(H * 3.5);
  const moe = experts > 1;
  const q = ggufQuantBpp(parsed.file_type, file);
  const ternary = q.label === 'tq1_0' || q.label === 'tq2_0' || GGUF_TERNARY_NAME.test(`${file} ${parsed.name || ''}`);
  const hybrid = GGUF_HYBRID_ARCH.test(arch) || Object.keys(m).some((k) => GGUF_HYBRID_KEY.test(k));

  const attnParams = 2 * H * H + 2 * H * Math.round(H * kvHeads / heads);
  const normParams = 2 * H;
  const routerParams = moe ? H * experts : 0;
  const ffnParams = moe ? experts * 3 * H * F : 3 * H * F;
  const embedParams = V * H;
  const tied = !moe && H <= 2048;
  const headParams = tied ? 0 : V * H;

  const totalParams = embedParams + headParams + L * (attnParams + normParams + routerParams + ffnParams);
  const activeExpertParams = moe && perTok ? ffnParams * perTok / experts : ffnParams;
  const activeParams = totalParams - (tied ? 0 : embedParams) - L * ffnParams + L * activeExpertParams;

  const bodyBpp = ternary ? MODEL.ternaryBytesPerParam : MODEL.q4BytesPerParam;
  const mib = (p) => p * bodyBpp / MIB;
  const slices = (x) => x > 0 ? Math.ceil(x / MODEL.sliceMib) : 0;

  const trunkMib = mib(attnParams + normParams + routerParams);
  const expertMib = moe ? mib(ffnParams) : 0;
  const denseLayerMib = moe ? 0 : mib(attnParams + normParams + ffnParams);
  let layerDos = 0, expertStages = 0, splitStages = 0, peak = 0;
  if (moe) {
    const ts = slices(trunkMib), es = slices(expertMib);
    expertStages = L;
    layerDos = L * (ts + es);
    peak = Math.max(ts ? trunkMib / ts : 0, es ? expertMib / es : 0);
  } else {
    const ls = slices(denseLayerMib);
    if (ls > 1) splitStages = L;
    layerDos = L * ls;
    peak = ls ? denseLayerMib / ls : 0;
  }
  const embedMib = mib(embedParams), headMib = mib(headParams);
  const ends = slices(embedMib) + slices(headMib);
  const headSlice = tied ? embedMib / slices(embedMib) : headMib / slices(headMib);
  peak = Math.max(peak, embedMib / slices(embedMib), headSlice);
  const hops = L + expertStages + splitStages + 2;
  const dos = layerDos + ends + 1;
  const packedMib = embedMib + headMib + L * (moe ? trunkMib + expertMib : denseLayerMib);
  const activeB = activeParams / 1e9;
  const maxLayer = moe ? trunkMib + expertMib : denseLayerMib;
  const group = moe || !maxLayer ? 1 : Math.min(L, Math.floor(MODEL.sliceMib / maxLayer));
  const grouped = group > 1 ? (() => { const g = Math.ceil(L / group); return { layers_per_do: group, durable_objects: g + ends + 1, hops_per_token: g + 2, ms_per_token: estimateMs(g + 2, activeB, ternary) }; })() : null;
  const formula = expertStages === L ? '2*L + 2' : `L + ${splitStages ? `${splitStages} split layers + ` : ''}2`;
  const quantLabel = q.label === 'unknown' ? 'unknown' : q.label;

  return {
    type: ternary ? 'ternary' : moe ? 'moe' : hybrid ? 'hybrid' : 'dense',
    is_moe: moe, is_hybrid: hybrid, is_ternary: ternary,
    model_type: arch, architecture: arch,
    num_hidden_layers: L, hidden_size: H, vocab_size: V,
    num_local_experts: moe ? experts : null, num_experts_per_tok: perTok, moe_layers: moe ? L : 0,
    total_params: Math.round(totalParams), active_params_per_token: Math.round(activeParams), other_params: 0,
    tied_embeddings: tied, duplicate_head_dropped: false,
    packed: { format: `q4 estimate (source gguf: ${quantLabel})`, mib: round(packedMib, 1), gib: round(packedMib / 1024, 2) },
    hops_per_token: hops, hops_formula: formula,
    durable_objects: dos,
    slice_mib: MODEL.sliceMib, est_peak_ram_mib: round(peak + MODEL.runtimeMib, 1), ram_ceiling_mib: MODEL.ramCeilingMib,
    cold_wake_s: round(MODEL.coldBaseS + MODEL.coldSPerMib * packedMib, 1),
    ms_per_token: estimateMs(hops, activeB, ternary),
    grouped,
    largest_layer_mib: round(maxLayer, 1), head_slice_mib: round(headSlice, 1),
    estimate: true, sizing_basis: 'estimate', measured: null
  };
}

// Kept for callers that only have a parsed header: always the estimate, never a measured size.
export function ggufAnatomy(parsed, file) {
  return ggufEstimateAnatomy(parsed, file);
}

// Measured anatomy: real byte spans from consecutive tensor offsets and the file size, so custom tensor
// types still size correctly. Every part of a split file is summed. Speeds stay estimated.
export function ggufMeasuredAnatomy(parts, file) {
  const parsed0 = parts[0].parsed;
  const m = parsed0.metadata || {};
  const arch = parsed0.architecture;
  const alignment = num(m['general.alignment']) || 32;
  const layerBytes = new Map(), layerFlags = new Map();
  const typeBytes = new Map(), typeCount = new Map();
  const nameFlags = { conv: false, ssm: false, linear: false };
  let embedBytes = 0, headBytes = 0, otherBytes = 0, embedVocab = null;
  let totalParams = 0, expertParams = 0, embedParams = 0, tensorBytes = 0, fileBytes = 0, complete = true;
  let maxLayerIndex = -1;

  for (const p of parts) {
    const list = [...(p.parsed.tensors || [])].sort((a, b) => a.offset - b.offset);
    const dataOffset = alignUp(p.parsed.header_bytes ?? 0, alignment);
    const size = p.total;
    let partTensorBytes = 0;
    for (let i = 0; i < list.length; i++) {
      const t = list[i];
      const known = GGUF_TENSOR_TYPES[t.type];
      const span = i + 1 < list.length ? list[i + 1].offset - t.offset : (size != null ? size - dataOffset - t.offset : null);
      const fromType = known ? Math.ceil(t.params / known.block) * known.size : null;
      let bytes = fromType != null && (span == null || fromType <= span) ? fromType : span;
      if (bytes == null || !(bytes >= 0)) { complete = false; bytes = 0; }
      totalParams += t.params;
      tensorBytes += bytes;
      partTensorBytes += bytes;
      typeBytes.set(t.type, (typeBytes.get(t.type) || 0) + bytes);
      typeCount.set(t.type, (typeCount.get(t.type) || 0) + 1);
      const nm = t.name;
      const isExpert = /_exps\.|\.experts?\./.test(nm);
      if (isExpert) expertParams += t.params;
      if (/shortconv|conv1d|time_mix/.test(nm)) nameFlags.conv = true;
      if (/\.ssm|ssm_/.test(nm)) nameFlags.ssm = true;
      if (/linear_attn/.test(nm)) nameFlags.linear = true;
      const lm = /^(?:blk|layers)\.(\d+)\./.exec(nm);
      if (lm) {
        const li = Number(lm[1]);
        maxLayerIndex = Math.max(maxLayerIndex, li);
        layerBytes.set(li, (layerBytes.get(li) || 0) + bytes);
        const f = layerFlags.get(li) || {};
        if (isExpert) f.expert = true;
        if (/attn_q\.|attn_k\.|\.attn\.q_proj|\.self_attn\./.test(nm)) f.attn = true;
        if (/shortconv|conv1d|\.ssm|linear_attn|time_mix/.test(nm)) f.conv = true;
        layerFlags.set(li, f);
      } else if (/token_embd|embed_tokens|word_embeddings|per_layer_token_embd/.test(nm)) {
        embedBytes += bytes;
        embedParams += t.params;
        if (t.dims.length) embedVocab = Math.max(embedVocab || 0, Math.max(...t.dims));
      } else if (/^output\.weight$|^lm_head/.test(nm)) {
        headBytes += bytes;
      } else {
        otherBytes += bytes;
      }
    }
    fileBytes += size != null ? size : dataOffset + partTensorBytes;
  }

  const L = num(m[`${arch}.block_count`]) || (maxLayerIndex + 1) || layerBytes.size || null;
  const H = num(m[`${arch}.embedding_length`]) || null;
  const V = num(parsed0.vocab_size, m[`${arch}.vocab_size`]) || embedVocab || 32000;
  const heads = num(m[`${arch}.attention.head_count`]) || 1;
  const kvHeads = num(m[`${arch}.attention.head_count_kv`]) || heads;
  const experts = num(m[`${arch}.expert_count`]) || null;
  const moe = (experts != null && experts > 1) || expertParams > 0;
  const perTok = moe ? (num(m[`${arch}.expert_used_count`]) || 2) : null;
  const moeLayers = moe ? [...layerFlags.values()].filter((f) => f.expert).length || L : 0;

  const totalMib = fileBytes / MIB;
  const bpp = totalParams > 0 && tensorBytes > 0 ? tensorBytes * 8 / totalParams : null;
  const typeList = [...typeBytes.entries()]
    .map(([id, bytes]) => ({ id, name: GGUF_TENSOR_TYPES[id]?.name || 'unknown', count: typeCount.get(id) || 0, bytes: Math.round(bytes), share_pct: round(bytes / (tensorBytes || 1) * 100, 1) }))
    .sort((a, b) => b.bytes - a.bytes);
  const dominant = typeList[0] || null;
  const unknownTypes = typeList.filter((t) => !GGUF_TENSOR_TYPES[t.id]).map((t) => t.id);

  // Hybrid: some layers are recurrent, convolutional or sliding-window.
  const hy = [];
  if (arch && GGUF_HYBRID_ARCH.test(arch)) hy.push(`architecture ${arch}`);
  const hybridKeys = Object.keys(m).filter((k) => GGUF_HYBRID_KEY.test(k));
  if (hybridKeys.length) hy.push(`metadata: ${hybridKeys.slice(0, 4).join(', ')}`);
  if (nameFlags.conv) hy.push('shortconv tensors');
  if (nameFlags.ssm) hy.push('ssm tensors');
  if (nameFlags.linear) hy.push('linear attention tensors');
  const attnLayers = [...layerFlags.values()].filter((f) => f.attn).length;
  const totalLayers = layerFlags.size;
  if (totalLayers > 1 && attnLayers > 0 && attnLayers < totalLayers) hy.push(`only ${attnLayers}/${totalLayers} layers carry attention`);
  const hybrid = hy.length > 0;

  // Ternary only when the evidence supports it: a ternary tensor type, or a measured low bit rate backed by a name or a custom type.
  const te = [];
  const tq = typeList.filter((t) => GGUF_TERNARY_TYPES.has(t.id));
  if (tq.length) te.push(`ternary tensor type ${tq.map((t) => t.name).join(', ')}`);
  const nameSaysTernary = GGUF_TERNARY_NAME.test(`${file} ${parsed0.name || ''}`);
  if (nameSaysTernary) te.push('file name or general.name indicates ternary');
  const lowBpp = bpp != null && bpp <= 2.2;
  if (lowBpp) te.push(`measured ${round(bpp, 2)} bits per weight`);
  const customLowBit = lowBpp && !!dominant && !GGUF_TENSOR_TYPES[dominant.id];
  if (customLowBit) te.push(`most bytes use a non-standard low-bit tensor type (${dominant.id})`);
  const ternary = tq.length > 0 || (lowBpp && (nameSaysTernary || customLowBit));

  const fileLabel = ggufQuantBpp(parsed0.file_type, file).label;
  const quantLabel = dominant ? (GGUF_TENSOR_TYPES[dominant.id] ? dominant.name : `unknown tensor type ${dominant.id}`) : fileLabel;

  const slices = (x) => x > 0 ? Math.ceil(x / MODEL.sliceMib) : 0;
  const embedMib = embedBytes / MIB, headMib = headBytes / MIB;
  const tied = headBytes === 0;
  let layerDos = 0, peak = 0, maxLayer = 0, splitStages = 0, expertStages = 0;
  for (const [li, bytes] of layerBytes) {
    const mb = bytes / MIB, s = slices(mb), f = layerFlags.get(li) || {};
    layerDos += s;
    peak = Math.max(peak, s ? mb / s : 0);
    maxLayer = Math.max(maxLayer, mb);
    if (f.expert) expertStages++;
    else if (s > 1) splitStages++;
  }
  const ends = slices(embedMib) + slices(headMib);
  const embedSlice = slices(embedMib) ? embedMib / slices(embedMib) : embedMib;
  const headSlice = tied ? embedSlice : (slices(headMib) ? headMib / slices(headMib) : headMib);
  peak = Math.max(peak, embedSlice, headSlice);
  const hops = (L || 0) + expertStages + splitStages + 2;
  const dos = layerDos + ends + 1;
  // Embeddings are lookups, not per-token math: excluded from active parameters, as in the safetensors path.
  const activeParams = moe && perTok && experts ? totalParams - embedParams - expertParams + expertParams * perTok / experts : Math.max(0, totalParams - embedParams);
  const activeB = activeParams / 1e9;
  const group = moe || !maxLayer || !L ? 1 : Math.min(L, Math.floor(MODEL.sliceMib / maxLayer));
  const grouped = group > 1 ? (() => { const g = Math.ceil(L / group); return { layers_per_do: group, durable_objects: g + ends + 1, hops_per_token: g + 2, ms_per_token: estimateMs(g + 2, activeB, ternary) }; })() : null;
  const formula = expertStages === L ? '2*L + 2' : `L + ${splitStages ? `${splitStages} split layers + ` : ''}2`;

  return {
    type: ternary ? 'ternary' : moe ? 'moe' : hybrid ? 'hybrid' : 'dense',
    is_moe: moe, is_hybrid: hybrid, is_ternary: ternary,
    model_type: arch, architecture: arch,
    num_hidden_layers: L, hidden_size: H, vocab_size: V,
    num_local_experts: moe ? experts : null, num_experts_per_tok: perTok, moe_layers: moeLayers,
    total_params: Math.round(totalParams), active_params_per_token: Math.round(activeParams), other_params: 0,
    tied_embeddings: tied, duplicate_head_dropped: false,
    packed: { format: `${quantLabel} (source gguf: ${fileLabel}, measured)`, mib: round(totalMib, 1), gib: round(totalMib / 1024, 2) },
    hops_per_token: hops, hops_formula: formula,
    durable_objects: dos,
    slice_mib: MODEL.sliceMib, est_peak_ram_mib: round(peak + MODEL.runtimeMib, 1), ram_ceiling_mib: MODEL.ramCeilingMib,
    cold_wake_s: round(MODEL.coldBaseS + MODEL.coldSPerMib * totalMib, 1),
    ms_per_token: estimateMs(hops, activeB, ternary),
    grouped,
    largest_layer_mib: round(maxLayer, 1), head_slice_mib: round(headSlice, 1),
    estimate: false, sizing_basis: 'measured',
    measured: {
      basis: 'measured',
      total_mib: round(totalMib, 1), total_bytes: Math.round(fileBytes), tensor_bytes: Math.round(tensorBytes),
      bits_per_weight: bpp != null ? round(bpp, 3) : null,
      largest_layer_mib: round(maxLayer, 1), head_slice_mib: round(headSlice, 1), embed_mib: round(embedMib, 1),
      layers_measured: layerBytes.size,
      quant: { label: quantLabel, source_label: fileLabel, dominant: dominant ? { id: dominant.id, name: dominant.name } : null, types: typeList, unknown_types: unknownTypes },
      ternary_evidence: te, hybrid_evidence: hy,
      speeds: 'estimated'
    }
  };
}

async function readInto(res, max) {
  const cl = Number(res.headers?.get?.('content-length') || 0);
  const want = cl > 0 ? Math.min(max, cl) : max;
  const reader = res.body?.getReader();
  if (!reader) return new Uint8Array(0);
  const out = new Uint8Array(want);
  let n = 0;
  try {
    while (n < want) {
      const { done, value } = await reader.read();
      if (done) break;
      const take = Math.min(value.byteLength, want - n);
      out.set(take === value.byteLength ? value : value.subarray(0, take), n);
      n += take;
    }
  } finally { await reader.cancel().catch(() => {}); }
  return n === want ? out : out.slice(0, n);
}

function concatBytes(a, b) {
  const out = new Uint8Array(a.length + b.length);
  out.set(a, 0);
  out.set(b, a.length);
  return out;
}

async function ggufRange(url, fetcher, start, end) {
  let res;
  try {
    res = await fetcher(url, { headers: { Range: `bytes=${start}-${end}`, 'user-agent': 'edge-model-catalog-dissect/1' }, signal: AbortSignal.timeout(20000) });
  } catch (e) {
    console.warn('gguf range fetch failed', String(e));
    throw new DissectError(504, 'hub_unreachable', 'Could not reach Hugging Face. Try again.');
  }
  if (!res.ok && res.status !== 206) {
    await res.body?.cancel().catch(() => {});
    throw new DissectError(res.status === 404 ? 404 : 502, 'gguf_fetch_failed', `Could not read GGUF header (${res.status}).`);
  }
  const cr = res.headers?.get?.('content-range') || '';
  const totalM = /\/(\d+)\s*$/.exec(cr);
  const total = totalM ? Number(totalM[1]) : (res.status === 200 ? (Number(res.headers?.get?.('content-length') || 0) || null) : null);
  const startM = /bytes\s+(\d+)-/.exec(cr);
  const offset = startM ? Number(startM[1]) : (res.status === 200 ? 0 : null);
  const bytes = await readInto(res, end - start + 1);
  return { bytes, total, offset, status: res.status };
}

// Grow the Range request until the metadata block and tensor table parse, or the cap is reached.
async function readGgufHeader(url, fetcher, { cap = GGUF_HEADER_CAP, steps = GGUF_RANGE_STEPS } = {}) {
  let buf = new Uint8Array(0), total = null, requests = 0, hitCap = false, parsed = null, parseError = null;
  const tryParse = () => {
    try { parsed = parseGgufHeader(buf); parseError = null; } catch (e) { parsed = null; parseError = e; }
    return !!parsed?.header_complete;
  };
  for (const step of steps) {
    const want = Math.min(step, cap);
    if (want <= buf.length) { if (tryParse()) break; continue; }
    let next = null;
    if (buf.length > 0) {
      const r = await ggufRange(url, fetcher, buf.length, want - 1);
      requests++;
      if (r.total != null) total = r.total;
      if (r.offset === buf.length && r.bytes.length > 0) next = concatBytes(buf, r.bytes);
    }
    if (!next) {
      const r = await ggufRange(url, fetcher, 0, want - 1);
      requests++;
      if (r.total != null) total = r.total;
      if (r.bytes.length <= buf.length) { if (r.bytes.length) buf = r.bytes; break; }
      next = r.bytes;
    }
    buf = next;
    if (buf.length >= cap) hitCap = true;
    if (tryParse()) break;
    if (buf.length < want) break;
  }
  if (!parsed && !parseError) tryParse();
  return { bytes: buf, parsed, parseError, total, requests, hitCap, cap };
}

export async function dissectGguf(rawRepo, file, { fetcher = (...a) => fetch(...a), cap = GGUF_HEADER_CAP } = {}) {
  const repo = validateRepo(rawRepo);
  if (typeof file !== 'string' || !/^[\w.\/-]+\.gguf$/i.test(file) || file.includes('..')) {
    throw new DissectError(400, 'bad_gguf_file', 'gguf query param must be a valid .gguf file path.');
  }
  const partNames = ggufSplitParts(file);
  const parts = [], partInfo = [];
  let requests = 0, headerBytesRead = 0, partial = partNames.length > GGUF_MAX_PARTS;
  for (const [i, name] of partNames.entries()) {
    const url = `https://huggingface.co/${repo}/resolve/main/${name}`;
    let r;
    try { r = await readGgufHeader(url, fetcher, { cap }); }
    catch (e) {
      if (i === 0) throw e;
      partial = true;
      partInfo.push({ file: name, read: false, error: e instanceof DissectError ? e.code : 'fetch_failed' });
      continue;
    }
    if (!r.parsed && r.bytes.length < 24) throw new DissectError(422, 'bad_gguf', 'GGUF header truncated (< 24 bytes).');
    if (!r.parsed && r.parseError) throw r.parseError;
    requests += r.requests;
    headerBytesRead += r.bytes.length;
    const complete = !!r.parsed?.header_complete;
    if (!complete) partial = true;
    partInfo.push({ file: name, read: true, header_bytes: r.bytes.length, file_bytes: r.total ?? null, header_complete: complete, tensors: r.parsed?.tensors_parsed ?? 0, tensor_count: r.parsed?.tensor_count ?? 0 });
    parts.push({ name, parsed: r.parsed, total: r.total ?? null, complete });
  }
  const firstParsed = parts[0]?.parsed;
  if (!firstParsed) throw new DissectError(422, 'bad_gguf', 'Could not parse the GGUF header.');
  const completeParts = parts.filter((p) => p.complete);
  const measuredOk = !!parts[0]?.complete && completeParts.length > 0;
  const a = measuredOk ? ggufMeasuredAnatomy(completeParts, file) : ggufEstimateAnatomy(firstParsed, file);
  const measured = a?.measured || null;
  const l = a ? lobeFit(repo, a) : { fits: false, loads_today: false, reason: 'Architecture dimensions missing from GGUF header.' };

  const { tensors: _tensors, ...ggufPublic } = firstParsed;
  const filesRead = partInfo.filter((p) => p.read).length;
  const totalTensors = partInfo.reduce((s, p) => s + (p.tensors || 0), 0);
  const estimate = !measured;
  const missing = partInfo.filter((p) => !p.read || !p.header_complete).map((p) => p.file);
  const note = measured
    ? (partial ? `Partial: measured sizes cover ${filesRead} of ${partNames.length} file(s); ${missing.length} part(s) could not be read (${missing.join(', ')}). Speeds remain estimated.`
      : `Sizes measured from the GGUF header, tensor offsets and file size (${filesRead} file(s), ${headerBytesRead} header bytes). Speeds remain estimated.`)
    : `Estimate: the GGUF header did not finish within the ${cap} byte read cap (read ${headerBytesRead} bytes, metadata ${firstParsed.kv_parsed}/${firstParsed.kv_count}, tensors ${firstParsed.tensors_parsed}/${firstParsed.tensor_count}), so sizes are estimated from parameter count and an assumed 4-bit format.`;
  const quantEst = ggufQuantBpp(firstParsed.file_type, file);
  const healthBpp = measured?.bits_per_weight ?? (quantEst.bpp != null ? round(quantEst.bpp * 8, 3) : null);

  return {
    repo,
    file,
    revision: 'main',
    verified: false,
    provenance: {
      anatomy: measured ? 'measured' : 'estimated',
      health: 'estimated',
      prune: 'estimated',
      lobe: 'estimated'
    },
    gguf: ggufPublic,
    anatomy: a,
    sizing: {
      basis: measured ? 'measured' : 'estimate',
      measured: !!measured,
      estimate,
      partial,
      note,
      header_bytes_read: headerBytesRead,
      header_cap_bytes: cap,
      range_requests: requests,
      file_bytes: measured?.total_bytes ?? null,
      tensor_bytes: measured?.tensor_bytes ?? null,
      bits_per_weight: measured?.bits_per_weight ?? null,
      unknown_tensor_types: measured?.quant?.unknown_types ?? [],
      parts: partInfo,
      speeds: 'estimated'
    },
    health: {
      verified: false,
      source: 'gguf header',
      overall_status: 'ESTIMATE',
      xray_role: 'binary-health-veto',
      h4_note: 'Binary health veto only (H4: Spearman rho=-0.10 vs param count rho=+1.00). Rank spines with a fixed-budget LoRA probe.',
      trainability: { score: 75.3, band: null, basis: 'GGUF header only; quantized weights cannot be audited for dead neurons without the BF16 source.', range: [19.7, 97.8] },
      checks: [
        { name: 'GGUF header', status: 'PASS', note: `GGUF v${firstParsed.version}, ${firstParsed.tensor_count} tensors, ${firstParsed.kv_parsed}/${firstParsed.kv_count} KV pairs read, ${headerBytesRead} header bytes over ${requests} Range request(s), ${filesRead}/${partNames.length} file(s).${measured ? '' : ' Sizes are estimated.'}` },
        { name: 'Quantized checkpoint', status: 'WARN', note: 'GGUF files are pre-quantized. Train LoRA adapters from the BF16 safetensors checkpoint.' }
      ],
      header: {
        dtypes: { GGUF: 100 },
        bits_per_param: healthBpp,
        norm_tensors: 0, router_tensors: 0, low_bit_norm_or_router_tensors: 0,
        quantization: { method: 'gguf', file_type: firstParsed.file_type, basis: measured ? 'measured' : 'estimated', tensor_types: ggufPublic.tensor_types }
      },
      command: `weight-xray health ${repo} --out ./xray --mode quick`
    },
    lobe: l,
    execution: a ? executionPlan(a) : null,
    read: {
      files_read: filesRead,
      files_total: partNames.length,
      header_bytes: headerBytesRead,
      tensors_inferred: 0,
      tensors_unresolved: Math.max(0, (firstParsed.tensor_count || 0) - (firstParsed.tensors_parsed || 0)),
      index_total_size: null,
      tensors: totalTensors,
      checkpoint_bytes: measured?.total_bytes ?? null,
      exact: !!measured && !partial
    },
    drift_audit_note: 'Zero-download HTTP Range GGUF header scan. Compare general.file_type & architecture against official safetensors checkpoint for silent norm drift.'
  };
}

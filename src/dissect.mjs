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

export function pickDefaultGguf(files) {
  if (!files.length) return null;
  const prefs = [/q4_k_m\.gguf$/i, /q4_k_s\.gguf$/i, /q4_0\.gguf$/i, /q8_0\.gguf$/i, /q4/i];
  for (const re of prefs) {
    const hit = files.find((f) => re.test(f));
    if (hit) return hit;
  }
  return files[0];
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
const GGUF_VAL_SCALAR = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
const GGUF_KEEP_SUFFIX = /(\.block_count|\.embedding_length|\.context_length|\.feed_forward_length|\.expert_feed_forward_length|\.expert_count|\.expert_used_count|\.attention\.head_count|\.attention\.head_count_kv|\.vocab_size)$/;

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
  const readStr = () => {
    if (off + 8 > buf.byteLength) return null;
    const len = Number(dv.getBigUint64(off, true));
    off += 8;
    if (len < 0 || len > 65536 || off + len > buf.byteLength) return null;
    const s = dec.decode(buf.subarray(off, off + len));
    off += len;
    return s;
  };
  const readVal = (type, key) => {
    if (type === 8) return readStr();
    if (type === 9) {
      if (off + 12 > buf.byteLength) return null;
      const elemType = dv.getUint32(off, true);
      const count = Number(dv.getBigUint64(off + 4, true));
      off += 12;
      if (key === 'tokenizer.ggml.tokens' && count > 0) vocabFromTokens = count;
      if (elemType in GGUF_VAL_SCALAR) {
        const skip = GGUF_VAL_SCALAR[elemType] * count;
        if (off + skip > buf.byteLength) return null;
        off += skip;
        return `[array:${count}]`;
      }
      if (elemType === 8) {
        for (let i = 0; i < count; i++) if (readStr() === null) return null;
        return `[strings:${count}]`;
      }
      return null;
    }
    const sz = GGUF_VAL_SCALAR[type];
    if (!sz || off + sz > buf.byteLength) return null;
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
    if (key === null || off + 4 > buf.byteLength) break;
    const vtype = dv.getUint32(off, true);
    off += 4;
    const val = readVal(vtype, key);
    if (val === null) break;
    parsedKv++;
    if (typeof val !== 'string' || !val.startsWith('[')) {
      if (key.startsWith('general.') || GGUF_KEEP_SUFFIX.test(key)) {
        metadata[key] = val;
      }
    }
  }
  const arch = metadata['general.architecture'] || null;
  const vocab = metadata[`${arch}.vocab_size`] ?? vocabFromTokens ?? null;
  return {
    format: 'gguf',
    version,
    tensor_count: tensorCount,
    kv_count: kvCount,
    kv_parsed: parsedKv,
    metadata_complete: parsedKv === kvCount,
    architecture: arch,
    name: metadata['general.name'] || null,
    file_type: metadata['general.file_type'] ?? null,
    quantization_version: metadata['general.quantization_version'] ?? null,
    vocab_size: vocab,
    metadata,
    bytes_read: buf.byteLength,
  };
}

function ggufQuantBpp(fileType, fileName) {
  const name = String(fileName || '').toUpperCase();
  if (fileType === 0 || /F32/.test(name)) return { label: 'f32', bpp: 4.0 };
  if (fileType === 1 || /F16|BF16/.test(name)) return { label: 'f16', bpp: 2.0 };
  if (fileType === 7 || /Q8_0/.test(name)) return { label: 'q8_0', bpp: 1.0625 };
  if (fileType === 18 || /Q6_K/.test(name)) return { label: 'q6_k', bpp: 0.82 };
  if (fileType === 16 || fileType === 17 || /Q5_K/.test(name)) return { label: 'q5_k', bpp: 0.69 };
  if (fileType === 15 || /Q4_K_M/.test(name)) return { label: 'q4_k_m', bpp: 0.58 };
  if (fileType === 14 || /Q4_K_S/.test(name)) return { label: 'q4_k_s', bpp: 0.56 };
  if (fileType === 2 || /Q4_0/.test(name)) return { label: 'q4_0', bpp: MODEL.q4BytesPerParam };
  if (/Q3_K/.test(name)) return { label: 'q3_k', bpp: 0.44 };
  if (/Q2_K|IQ2/.test(name)) return { label: 'q2_k', bpp: 0.34 };
  return { label: 'q4', bpp: MODEL.q4BytesPerParam };
}

export function ggufAnatomy(parsed, file) {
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
  const hybrid = /mamba|lfm2|jamba|falcon_h1|nemotron_h|granite/i.test(arch);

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

  const q = ggufQuantBpp(parsed.file_type, file);
  const mib = (p) => p * MODEL.q4BytesPerParam / MIB;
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
  const grouped = group > 1 ? (() => { const g = Math.ceil(L / group); return { layers_per_do: group, durable_objects: g + ends + 1, hops_per_token: g + 2, ms_per_token: estimateMs(g + 2, activeB, false) }; })() : null;
  const formula = expertStages === L ? '2*L + 2' : `L + ${splitStages ? `${splitStages} split layers + ` : ''}2`;

  return {
    type: moe ? 'moe' : hybrid ? 'hybrid' : 'dense',
    is_moe: moe, is_hybrid: hybrid,
    model_type: arch, architecture: arch,
    num_hidden_layers: L, hidden_size: H, vocab_size: V,
    num_local_experts: moe ? experts : null, num_experts_per_tok: perTok, moe_layers: moe ? L : 0,
    total_params: Math.round(totalParams), active_params_per_token: Math.round(activeParams), other_params: 0,
    tied_embeddings: tied, duplicate_head_dropped: false,
    packed: { format: `q4 (source gguf: ${q.label})`, mib: round(packedMib, 1), gib: round(packedMib / 1024, 2) },
    hops_per_token: hops, hops_formula: formula,
    durable_objects: dos,
    slice_mib: MODEL.sliceMib, est_peak_ram_mib: round(peak + MODEL.runtimeMib, 1), ram_ceiling_mib: MODEL.ramCeilingMib,
    cold_wake_s: round(MODEL.coldBaseS + MODEL.coldSPerMib * packedMib, 1),
    ms_per_token: estimateMs(hops, activeB, false),
    grouped,
    largest_layer_mib: round(maxLayer, 1), head_slice_mib: round(headSlice, 1),
    measured: null
  };
}

export async function dissectGguf(rawRepo, file, { fetcher = (...a) => fetch(...a) } = {}) {
  const repo = validateRepo(rawRepo);
  if (typeof file !== 'string' || !/^[\w.\/-]+\.gguf$/i.test(file) || file.includes('..')) {
    throw new DissectError(400, 'bad_gguf_file', 'gguf query param must be a valid .gguf file path.');
  }
  const url = `https://huggingface.co/${repo}/resolve/main/${file}`;
  const res = await fetcher(url, { headers: { Range: 'bytes=0-65535' } });
  if (!res.ok && res.status !== 206) {
    throw new DissectError(res.status === 404 ? 404 : 502, 'gguf_fetch_failed', `Could not read GGUF header (${res.status}).`);
  }
  const { bytes } = await readUpTo(res, 65536);
  const parsed = parseGgufHeader(bytes);
  const a = ggufAnatomy(parsed, file);
  const l = a ? lobeFit(repo, a) : { fits: false, loads_today: false, reason: 'Architecture dimensions missing from GGUF header.' };
  return {
    repo,
    file,
    revision: 'main',
    verified: false,
    provenance: {
      anatomy: 'estimated',
      health: 'estimated',
      prune: 'estimated',
      lobe: 'estimated'
    },
    gguf: parsed,
    anatomy: a,
    health: {
      verified: false,
      source: 'gguf header',
      overall_status: 'ESTIMATE',
      xray_role: 'binary-health-veto',
      h4_note: 'Binary health veto only (H4: Spearman rho=-0.10 vs param count rho=+1.00). Rank spines with a fixed-budget LoRA probe.',
      trainability: { score: 75.3, band: null, basis: 'GGUF header only; quantized weights cannot be audited for dead neurons without the BF16 source.', range: [19.7, 97.8] },
      checks: [
        { name: 'GGUF header', status: 'PASS', note: `GGUF v${parsed.version}, ${parsed.tensor_count} tensors, ${parsed.kv_parsed}/${parsed.kv_count} KV pairs read.` },
        { name: 'Quantized checkpoint', status: 'WARN', note: 'GGUF files are pre-quantized. Train LoRA adapters from the BF16 safetensors checkpoint.' }
      ],
      header: { dtypes: { GGUF: 100 }, bits_per_param: ggufQuantBpp(parsed.file_type, file).bpp * 8, norm_tensors: 0, router_tensors: 0, low_bit_norm_or_router_tensors: 0, quantization: { method: 'gguf', file_type: parsed.file_type } },
      command: `weight-xray health ${repo} --out ./xray --mode quick`
    },
    lobe: l,
    execution: a ? executionPlan(a) : null,
    read: { files_read: 1, files_total: 1, header_bytes: parsed.bytes_read, tensors_inferred: 0, tensors_unresolved: 0, index_total_size: null, tensors: parsed.tensor_count, checkpoint_bytes: null, exact: parsed.metadata_complete },
    drift_audit_note: 'Zero-download HTTP Range GGUF header scan. Compare general.file_type & architecture against official safetensors checkpoint for silent norm drift.',
  };
}

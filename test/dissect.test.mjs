import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { MEASURED, dissect, validateRepo, parseSafetensorsHeader, headerLength, readConfig, tally, anatomy, roleOf, pickShards, fillFromPatterns, trainabilityV1, findVerified, DissectError } from '../src/dissect.mjs';

const table = JSON.parse(readFileSync(new URL('../public/weight-xray.json', import.meta.url)));

function file(tensors, pad = 0) {
  let at = 0; const h = { __metadata__: { format: 'pt', pad: 'x'.repeat(pad) } };
  for (const [name, dtype, shape] of tensors) h[name] = { dtype, shape, data_offsets: [at, at += 2] };
  const j = new TextEncoder().encode(JSON.stringify(h)), out = new Uint8Array(8 + j.length + 64);
  new DataView(out.buffer).setBigUint64(0, BigInt(j.length), true); out.set(j, 8); return out;
}
const dense = (L, H, V, F, dtype = 'BF16') => [['model.embed_tokens.weight', dtype, [V, H]], ['model.norm.weight', 'BF16', [H]],
  ...Array.from({ length: L }, (_, i) => [[`model.layers.${i}.self_attn.q_proj.weight`, dtype, [H, H]], [`model.layers.${i}.mlp.up_proj.weight`, dtype, [F, H]], [`model.layers.${i}.input_layernorm.weight`, 'BF16', [H]]]).flat()];
const moe = (L, H, V, F, E) => [['model.embed_tokens.weight', 'BF16', [V, H]], ['lm_head.weight', 'BF16', [V, H]],
  ...Array.from({ length: L }, (_, i) => [[`model.layers.${i}.self_attn.q_proj.weight`, 'BF16', [H, H]], [`model.layers.${i}.mlp.gate.weight`, 'BF16', [E, H]], [`model.layers.${i}.post_attention_layernorm.weight`, 'BF16', [H]],
    ...Array.from({ length: E }, (_, e) => [`model.layers.${i}.mlp.experts.${e}.up_proj.weight`, 'BF16', [F, H]])]).flat()];
const toT = (rows) => rows.map(([name, dtype, shape]) => ({ name, dtype, shape }));
const run = (config, rows) => { const c = readConfig(config); return anatomy(c, tally(toT(rows), c)); };

function fakeHub(files, { ignoreRange = false } = {}) {
  const calls = [];
  const fetcher = async (url, init) => {
    const name = url.split('/resolve/main/')[1]; calls.push([name, init.headers.range]);
    const f = files[name];
    if (typeof f === 'number') return new Response('no', { status: f });
    if (!f) return new Response('Entry not found', { status: 404 });
    if (!(f instanceof Uint8Array)) return Response.json(f);
    const r = /bytes=(\d+)-(\d+)/.exec(init.headers.range || '');
    return r && !ignoreRange ? new Response(f.slice(+r[1], +r[2] + 1), { status: 206 }) : new Response(f);
  };
  return { fetcher, calls };
}

test('repo validation', () => {
  for (const ok of ['LiquidAI/LFM2-1.2B', 'a/b', 'allenai/OLMoE-1B-7B-0924-Instruct', ' Qwen/Qwen3-0.6B ']) assert.equal(validateRepo(ok), ok.trim());
  for (const bad of [null, '', 'gpt2', 'a/b/c', 'a b/c', '../..', '../etc', 'a/..', './x', 'a/b?x=1', 'https://huggingface.co/a/b', 'a/%2e%2e', `a/${'b'.repeat(300)}`])
    assert.throws(() => validateRepo(bad), (e) => e instanceof DissectError && e.status === 400, String(bad));
});

test('safetensors header parsing', () => {
  const f = file([['a.weight', 'BF16', [2, 3]], ['b', 'F32', [4]]]);
  assert.deepEqual(parseSafetensorsHeader(f), [{ name: 'a.weight', dtype: 'BF16', shape: [2, 3] }, { name: 'b', dtype: 'F32', shape: [4] }]);
  assert.throws(() => parseSafetensorsHeader(f.subarray(0, 40)), /truncated/);
  assert.throws(() => headerLength(new Uint8Array(4)), /too short/);
  assert.throws(() => headerLength(new Uint8Array(8).fill(255)), /outside/);
  const junk = new Uint8Array(20); junk[0] = 10; assert.throws(() => parseSafetensorsHeader(junk), /not valid JSON/);
});

test('dense anatomy: L + 2 hops', () => {
  const a = run({ model_type: 'qwen3', num_hidden_layers: 28, hidden_size: 1024, vocab_size: 1000, tie_word_embeddings: true }, dense(28, 1024, 1000, 3072));
  assert.equal(a.type, 'dense'); assert.equal(a.hops_per_token, 30); assert.equal(a.hops_formula, 'L + 2');
  const params = 1000 * 1024 + 1024 + 28 * (1024 * 1024 + 3072 * 1024 + 1024);
  assert.equal(a.total_params, params); assert.equal(a.active_params_per_token, params);
  assert.equal(a.packed.mib, Math.round(params * 0.5625 / 1048576 * 10) / 10);
  assert.equal(a.durable_objects, 28 + 1 + 1);
  assert.ok(a.est_peak_ram_mib < 128); assert.ok(a.grouped.hops_per_token < a.hops_per_token);
});

test('dense layer over one slice adds a hop', () => {
  const a = run({ num_hidden_layers: 4, hidden_size: 8192 }, dense(4, 8192, 100, 16384));
  assert.equal(a.hops_per_token, 2 * 4 + 2); assert.equal(a.durable_objects, 4 * 2 + 1 + 1); assert.ok(a.est_peak_ram_mib < 128);
});

test('MoE anatomy: 2L + 2 hops, active params scale with experts used', () => {
  const a = run({ model_type: 'olmoe', num_hidden_layers: 16, hidden_size: 256, vocab_size: 1000, num_experts: 8, num_experts_per_tok: 2, tie_word_embeddings: false }, moe(16, 256, 1000, 512, 8));
  assert.equal(a.type, 'moe'); assert.equal(a.hops_per_token, 34); assert.equal(a.hops_formula, '2*L + 2');
  assert.equal(a.num_local_experts, 8); assert.equal(a.num_experts_per_tok, 2);
  assert.equal(a.active_params_per_token, a.total_params - 1000 * 256 - 16 * 8 * 512 * 256 * 6 / 8);
  assert.equal(a.durable_objects, 16 * 2 + 2 + 1);
});

test('mixed MoE: only expert layers take the extra hop', () => {
  const cfg = { num_hidden_layers: 4, num_experts: 4, num_experts_per_tok: 1 };
  assert.equal(run(cfg, moe(4, 64, 100, 64, 4).filter(([n]) => !/layers\.0\.mlp/.test(n))).hops_per_token, 4 + 3 + 2);
  // Nemotron-H: a layer is a mixer or experts, never both.
  const nemo = moe(4, 64, 100, 64, 4).filter(([n]) => !n.includes('layers.') || (/layers\.[02]\./.test(n) ? /attn|norm/.test(n) : !/attn/.test(n)));
  const nemoRows = nemo.map(([n, ...r]) => [n.replace('post_attention_layernorm', 'norm'), ...r]);
  assert.equal(run(cfg, nemoRows).hops_per_token, 6);
});

test('tensor roles', () => {
  const cases = { 'model.layers.0.mlp.shared_experts.up_proj.weight': 'body', 'model.layers.0.mlp.experts.3.up_proj.weight': 'expert', 'model.layers.0.block_sparse_moe.experts.0.gate.weight': 'expert', 'model.layers.0.mlp.gate.weight': 'router', 'model.layers.0.mlp.gate_proj.weight': 'body', 'backbone.embeddings.weight': 'embed', 'lm_head.weight': 'head', 'vision_tower.x.weight': 'other', 'model.layers.0.mlp.experts.gate_up_proj_scales': 'side', 'model.layers.0.input_layernorm.weight': 'norm' };
  for (const [k, v] of Object.entries(cases)) assert.equal(roleOf(k), v, k);
});

test('packed integer weights are unpacked by bit width', () => {
  const c = readConfig({ num_hidden_layers: 1, quantization: { bits: 4 } });
  assert.equal(tally(toT([['model.layers.0.mlp.up_proj.weight', 'U32', [16, 2]]]), c).roles.body, 256);
  const b = readConfig({ num_hidden_layers: 1, quantization_config: { quant_method: 'bitnet' } });
  assert.equal(tally(toT([['model.layers.0.mlp.up_proj.weight', 'U8', [4, 16]]]), b).roles.body, 256);
});

test('shard sampling and pattern fill', () => {
  const s = pickShards(Array.from({ length: 163 }, (_, i) => `m-${String(i).padStart(3, '0')}`));
  assert.equal(s.length, 16); assert.equal(s[0], 'm-000'); assert.equal(s.at(-1), 'm-162');
  const f = fillFromPatterns(toT([['l.0.w', 'F16', [3]]]), ['l.0.w', 'l.1.w', 'z.9.q']);
  assert.equal(f.inferred, 1); assert.equal(f.unresolved, 1); assert.deepEqual(f.tensors[1], { name: 'l.1.w', dtype: 'F16', shape: [3] });
});

test('verified lookup returns the receipt metrics unchanged', async () => {
  const { fetcher } = fakeHub({ 'config.json': { model_type: 'lfm2', num_hidden_layers: 16, hidden_size: 2048 }, 'model.safetensors': file(dense(16, 2048, 1000, 4096)) });
  const d = await dissect('LiquidAI/LFM2-1.2B', { fetcher, table }), row = findVerified('liquidai/lfm2-1.2b', table);
  assert.equal(d.verified, true); assert.equal(d.health.overall_status, 'WARN');
  assert.deepEqual(d.health.metrics.outliers, row.outliers); assert.deepEqual(d.health.receipts, row.receipts);
  assert.equal(d.prune.savings_mib.typical, 0);
  assert.equal(d.lobe.loads_today, true); assert.equal(d.lobe.fits, true);
  assert.ok(Math.abs(d.lobe.cartridge_bytes - 33532) < 200); // published strict-json.lobe is 33,532 B
});

test('score v1 orders the receipt models and zeroes on NaN', () => {
  const s = (r) => trainabilityV1(findVerified(r, table)).score;
  assert.ok(s('LiquidAI/LFM2-1.2B') > s('unsloth/gemma-3-270m-it')); assert.ok(s('unsloth/gemma-3-270m-it') > s('openai/gpt-oss-20b'));
  const m = structuredClone(findVerified('LiquidAI/LFM2-1.2B', table)); m.norm_gammas.metrics.nonfinite_total = 1;
  assert.equal(trainabilityV1(m).score, 0);
});

test('unverified repo gets a labelled estimate and a scan command', async () => {
  const config = { model_type: 'x', num_hidden_layers: 2, hidden_size: 64, tie_word_embeddings: true };
  const get = async (rows) => (await dissect('org/new', { fetcher: fakeHub({ 'config.json': config, 'model.safetensors': file(rows) }).fetcher, table })).health;
  const h = await get(dense(2, 64, 100, 128));
  assert.equal(h.verified, false); assert.equal(h.overall_status, 'ESTIMATE'); assert.equal(h.trainability.band, null);
  assert.match(h.command, /^weight-xray health org\/new /);
  assert.ok((await get(dense(2, 64, 100, 128, 'F8_E4M3'))).trainability.score < h.trainability.score);
});

test('large header needs a second range, and a server ignoring Range still works', async () => {
  const f = file(dense(2, 64, 100, 128), 90000), config = { num_hidden_layers: 2, hidden_size: 64 };
  const a = fakeHub({ 'config.json': config, 'model.safetensors': f });
  const x = await dissect('o/m', { fetcher: a.fetcher, table });
  assert.deepEqual(a.calls.filter(([n]) => n === 'model.safetensors').map((c) => c[1].split('-')[0]), ['bytes=0', 'bytes=65536']);
  const y = await dissect('o/m', { fetcher: fakeHub({ 'config.json': config, 'model.safetensors': f }, { ignoreRange: true }).fetcher, table });
  assert.deepEqual(x.anatomy, y.anatomy);
});

test('hub failures map to clear errors', async () => {
  const go = (files) => dissect('o/m', { fetcher: fakeHub(files).fetcher, table });
  const is = (status, code) => (e) => e.status === status && e.code === code;
  await assert.rejects(go({ 'config.json': 401 }), is(404, 'not_public'));
  await assert.rejects(go({}), is(404, 'no_config'));
  await assert.rejects(go({ 'config.json': { num_hidden_layers: 1 } }), is(422, 'no_safetensors'));
  await assert.rejects(go({ 'config.json': 429 }), is(503, 'hub_rate_limited'));
  await assert.rejects(go({ 'config.json': {}, 'model.safetensors.index.json': { weight_map: { a: '../../x' } } }), is(422, 'bad_index'));
  await assert.rejects(go({ 'config.json': { architectures: ['BertForMaskedLM'] }, 'model.safetensors': file([['bert.encoder.layer.0.x', 'F32', [2]]]) }), is(422, 'unsupported_layout'));
});

test('measured rows match the published runs in data.js', () => {
  const box = { window: {} };
  vm.runInNewContext(readFileSync(new URL('../public/data.js', import.meta.url), 'utf8'), box);
  const ids = { nemotron: 'nvidia/nemotron-labs-cascade-3-30b-a3b', gemma: 'unsloth/gemma-3-270m-it', lfm2: 'liquidai/lfm2-1.2b', bitnet: 'microsoft/bitnet-b1.58-2b-4t' };
  assert.equal(Object.keys(MEASURED).length, box.window.RUNS.length);
  for (const r of box.window.RUNS) {
    const v = [...r.v].sort((a, b) => a - b), m = MEASURED[ids[r.id]];
    // Published p50s use either middle run, so accept anything between the two.
    assert.ok(m.ms_per_token >= v[9] && m.ms_per_token <= v[10], `${r.id} ${m.ms_per_token} not in ${v[9]}..${v[10]}`);
    assert.equal(m.durable_objects, Number(r.facts.find(([k]) => k === 'Durable Objects')[1].replace(',', '')));
  }
});

import { analyzeSignedZeroSparsity, parseGgufHeader, dissectGguf } from '../src/dissect.mjs';

test('signed-zero sparsity catches both +0.0 and -0.0 and detects 0% all-dead 32-neuron blocks', () => {
  // 64 BF16 values: 16x +0.0 (0x0000), 16x -0.0 (0x8000), 32x 1.0 (0x3f80), interleaved so no 32-elem block is all-zero
  const buf = new Uint8Array(64 * 2);
  const dv = new DataView(buf.buffer);
  for (let i = 0; i < 64; i++) {
    const v = i % 4 === 0 ? 0x0000 : i % 4 === 2 ? 0x8000 : 0x3f80;
    dv.setUint16(i * 2, v, true);
  }
  const r = analyzeSignedZeroSparsity(buf, 'BF16', 32);
  assert.equal(r.pos_zero, 16);
  assert.equal(r.neg_zero, 16);
  assert.equal(r.exact_zero_pct, 50);
  assert.equal(r.neg_zero_share_pct, 50);
  assert.equal(r.all_zero_blocks_pct, 0);
  assert.equal(r.ragged_recommended, true);
});

test('parseGgufHeader & dissectGguf decode GGUF v3 metadata over HTTP Range', async () => {
  const enc = new TextEncoder();
  const chunks = [];
  const pushU32 = (v) => { const b = new Uint8Array(4); new DataView(b.buffer).setUint32(0, v, true); chunks.push(b); };
  const pushU64 = (v) => { const b = new Uint8Array(8); new DataView(b.buffer).setBigUint64(0, BigInt(v), true); chunks.push(b); };
  const pushStr = (s) => { const sb = enc.encode(s); pushU64(sb.length); chunks.push(sb); };
  chunks.push(enc.encode('GGUF'));
  pushU32(3); // version 3
  pushU64(196); // tensorCount
  pushU64(2); // kvCount
  pushStr('general.architecture'); pushU32(8); pushStr('qwen2');
  pushStr('general.file_type'); pushU32(4); pushU32(15);
  const total = chunks.reduce((s, c) => s + c.length, 0);
  const bin = new Uint8Array(total);
  let o = 0; for (const c of chunks) { bin.set(c, o); o += c.length; }

  const p = parseGgufHeader(bin);
  assert.equal(p.version, 3);
  assert.equal(p.tensor_count, 196);
  assert.equal(p.architecture, 'qwen2');
  assert.equal(p.file_type, 15);

  const out = await dissectGguf('Qwen/Qwen2.5-0.5B-GGUF', 'qwen2.5-0.5b-q4_k_m.gguf', {
    fetcher: async () => new Response(bin, { status: 206 }),
  });
  assert.equal(out.gguf.architecture, 'qwen2');
  assert.equal(out.gguf.tensor_count, 196);
});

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
  assert.equal(d.execution.one_token.strategy, 'sqlite_layer_stream'); assert.equal(d.execution.one_token.durable_objects, 1);
  assert.equal(d.execution.reply.strategy, 'k_do_pipeline'); assert.equal(d.execution.reply.durable_objects, d.anatomy.durable_objects);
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

import crypto from 'node:crypto';
import { handleMcp } from '../src/mcp.mjs';

test('large sharded MoE always reads embed, lm_head, and top-level norm shards (DeepSeek-V3 regression)', async () => {
  const weightMap = {
    'model.embed_tokens.weight': 'model-00001-of-00163.safetensors',
    'model.norm.weight': 'model-00160-of-00163.safetensors',
    'lm_head.weight': 'model-00160-of-00163.safetensors'
  };
  const files = {
    'config.json': { model_type: 'deepseek_v3', num_hidden_layers: 2, hidden_size: 128, vocab_size: 1000, n_routed_experts: 4, num_experts_per_tok: 2, tie_word_embeddings: false },
    'model.safetensors.index.json': { metadata: { total_size: 1000 }, weight_map: weightMap }
  };
  const shardTensors = new Map();
  const add = (shard, name, dtype, shape) => {
    weightMap[name] = shard;
    if (!shardTensors.has(shard)) shardTensors.set(shard, []);
    shardTensors.get(shard).push([name, dtype, shape]);
  };
  add('model-00001-of-00163.safetensors', 'model.embed_tokens.weight', 'BF16', [1000, 128]);
  add('model-00160-of-00163.safetensors', 'model.norm.weight', 'BF16', [128]);
  add('model-00160-of-00163.safetensors', 'lm_head.weight', 'BF16', [1000, 128]);
  for (let i = 1; i <= 163; i++) {
    const s = `model-${String(i).padStart(5, '0')}-of-00163.safetensors`;
    if (i <= 2) {
      const l = i - 1;
      add(s, `model.layers.${l}.self_attn.q_proj.weight`, 'BF16', [128, 128]);
      add(s, `model.layers.${l}.mlp.gate.weight`, 'BF16', [4, 128]);
      add(s, `model.layers.${l}.mlp.experts.0.up_proj.weight`, 'BF16', [256, 128]);
    } else if (i >= 161) {
      add(s, `model.layers.2.embed_tokens.weight`, 'BF16', [1000, 128]);
    } else if (!shardTensors.has(s)) {
      add(s, `model.layers.0.mlp.experts.${i % 4}.down_proj.weight`, 'BF16', [128, 256]);
    }
  }
  for (const [s, rows] of shardTensors.entries()) files[s] = file(rows);
  const { fetcher } = fakeHub(files);
  const d = await dissect('deepseek-ai/DeepSeek-V3-Sim', { fetcher, table });
  assert.equal(d.anatomy.tied_embeddings, false);
  assert.equal(d.read.tensors_unresolved, 0);
  assert.equal(d.provenance.anatomy, 'estimated');
});

test('weight-xray.json SHA-256 matches canonical payload and health_only rows do not claim 0% dead', async () => {
  const copy = structuredClone(table);
  const claimed = copy.sha256;
  delete copy.sha256;
  const computed = crypto.createHash('sha256').update(JSON.stringify(copy)).digest('hex');
  assert.equal(computed, claimed);

  const healthOnly = table.models.filter((m) => m.audit_status === 'health_only');
  assert.ok(healthOnly.length >= 7);
  for (const m of healthOnly) {
    assert.equal(m.exact_dead_pct, null, `${m.repo} should have exact_dead_pct === null`);
  }

  const { fetcher } = fakeHub({
    'config.json': { model_type: 'qwen3', num_hidden_layers: 2, hidden_size: 1024, vocab_size: 1000, tie_word_embeddings: true },
    'model.safetensors': file(dense(2, 1024, 1000, 2048))
  });
  const d = await dissect('Qwen/Qwen3-0.6B', { fetcher, table });
  assert.equal(d.verified, true);
  assert.equal(d.provenance.health, 'scanned');
  assert.equal(d.provenance.prune, 'not_audited');
  assert.equal(d.prune.basis, 'not audited: health-only scan');
});

test('GGUF repo auto-detection produces full DO anatomy and vocab_size from tokenizer.ggml.tokens', async () => {
  // Build a GGUF v3 header with llama arch + truncated tokenizer.ggml.tokens array
  const enc = new TextEncoder();
  const chunks = [];
  const u32 = (v) => { const b = new Uint8Array(4); new DataView(b.buffer).setUint32(0, v, true); chunks.push(b); };
  const u64 = (v) => { const b = new Uint8Array(8); new DataView(b.buffer).setBigUint64(0, BigInt(v), true); chunks.push(b); };
  const str = (s) => { const b = enc.encode(s); u64(b.length); chunks.push(b); };
  chunks.push(enc.encode('GGUF'));
  u32(3); u64(272); u64(7);
  str('general.architecture'); u32(8); str('llama');
  str('general.name'); u32(8); str('SmolLM2-135M');
  str('llama.block_count'); u32(4); u32(30);
  str('llama.embedding_length'); u32(4); u32(576);
  str('llama.feed_forward_length'); u32(4); u32(1536);
  str('llama.attention.head_count'); u32(4); u32(9);
  // Truncated tokenizer.ggml.tokens array (claims 49152 strings, buffer ends immediately)
  str('tokenizer.ggml.tokens'); u32(9); u32(8); u64(49152);
  const len = chunks.reduce((s, c) => s + c.length, 0);
  const ggufBytes = new Uint8Array(len);
  let off = 0; for (const c of chunks) { ggufBytes.set(c, off); off += c.length; }

  const fetcher = async (url) => {
    if (url.includes('/api/models/')) return Response.json([{ type: 'file', path: 'SmolLM2-135M-Q4_K_M.gguf' }, { type: 'file', path: 'SmolLM2-135M-Q8_0.gguf' }]);
    if (url.endsWith('SmolLM2-135M-Q4_K_M.gguf')) return new Response(ggufBytes, { status: 206 });
    return new Response('not found', { status: 404 });
  };
  const d = await dissect('bartowski/SmolLM2-135M-Instruct-GGUF', { fetcher, table });
  assert.equal(d.file, 'SmolLM2-135M-Q4_K_M.gguf');
  assert.equal(d.gguf.vocab_size, 49152);
  assert.equal(d.gguf.metadata_complete, false);
  assert.equal(d.anatomy.num_hidden_layers, 30);
  assert.equal(d.anatomy.durable_objects, 32);
  assert.equal(d.provenance.anatomy, 'estimated');
  assert.equal(d.gguf_files.length, 2);
});

test('MCP /mcp endpoint supports discovery, initialize, tools/list, dissect, compare, and list_verified', async () => {
  const { fetcher } = fakeHub({
    'config.json': { model_type: 'lfm2', num_hidden_layers: 16, hidden_size: 2048, vocab_size: 1000, tie_word_embeddings: true },
    'model.safetensors': file(dense(16, 2048, 1000, 4096))
  });

  const infoRes = await handleMcp(new Request('https://catalog.customer0.dev/mcp', { method: 'GET' }), { table, fetcher });
  assert.equal(infoRes.status, 200);
  const info = await infoRes.json();
  assert.deepEqual(info.tools.map((t) => t.name), ['dissect', 'compare', 'list_verified']);

  const rpc = async (method, params = {}) => {
    const res = await handleMcp(new Request('https://catalog.customer0.dev/mcp', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method, params })
    }), { table, fetcher });
    assert.equal(res.status, 200);
    return res.json();
  };

  const init = await rpc('initialize');
  assert.equal(init.result.serverInfo.name, 'edge-model-catalog');

  const list = await rpc('tools/list');
  assert.equal(list.result.tools.length, 3);

  const ver = await rpc('tools/call', { name: 'list_verified', arguments: { audit_status: 'ok' } });
  assert.equal(ver.result.structuredContent.scanned_count, 7);
  assert.equal(ver.result.structuredContent.measured_runs.length, 4);

  const dis = await rpc('tools/call', { name: 'dissect', arguments: { repo: 'LiquidAI/LFM2-1.2B' } });
  assert.equal(dis.result.structuredContent.provenance.anatomy, 'measured');
  assert.equal(dis.result.structuredContent.provenance.health, 'scanned');

  const cmp = await rpc('tools/call', { name: 'compare', arguments: { repo_a: 'LiquidAI/LFM2-1.2B', repo_b: 'LiquidAI/LFM2-1.2B' } });
  assert.equal(cmp.result.structuredContent.delta_b_minus_a.durable_objects, 0);
});

import { compareRepos } from '../src/compare.mjs';
const bench = JSON.parse(readFileSync(new URL('../public/workers-ai-bench.json', import.meta.url)));

test('compareRepos returns Durable Objects vs Workers AI placement verdicts with real bench numbers', async () => {
  const { fetcher } = fakeHub({
    'config.json': { model_type: 'lfm2', num_hidden_layers: 16, hidden_size: 2048, vocab_size: 1000, tie_word_embeddings: true },
    'model.safetensors': file(dense(16, 2048, 1000, 4096))
  });
  const res = await compareRepos(
    { repoA: 'LiquidAI/LFM2-1.2B', repoB: 'openai/gpt-oss-20b' },
    { table, bench, fetcher }
  );
  assert.equal(res.a.recommendation.where, 'durable_objects_lobe');
  assert.equal(res.a.workers_ai, null);
  assert.equal(res.b.recommendation.where, 'workers_ai');
  assert.equal(res.b.workers_ai.status, 'live');
  assert.equal(res.b.workers_ai.median_decode_ms_per_tok, 4.12);
});

const local = JSON.parse(readFileSync(new URL('../public/local-bench.json', import.meta.url)));
const median = (a) => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, msg + ': ' + a + ' vs ' + b);

test('local-bench.json SHA-256 matches and every run names a hashed source', () => {
  const { sha256, ...body } = local;
  assert.equal(crypto.createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256);
  assert.equal(new Set(local.entries.map((e) => e.id)).size, 4);
  for (const e of local.entries) for (const s of [...e.runs, e.shellguard]) assert.match(s.source_sha256, /^[0-9a-f]{64}$/, e.id);
  assert.doesNotMatch(JSON.stringify(local), /\/Users\//);
});

test('local speed summaries recompute from their runs', () => {
  for (const e of local.entries.filter((x) => x.speed)) {
    const runs = e.runs.filter((r) => r.prefill_tokens === e.speed.prefill_tokens && !r.first_load);
    assert.equal(runs.length, e.speed.runs, e.id);
    near(median(runs.map((r) => r.ttft_ms)), e.speed.ttft_ms, 0.5, e.id + ' ttft');
    near(median(runs.map((r) => r.decode_tok_s)), e.speed.decode_tok_s, 0.051, e.id + ' decode');
    near(median(runs.map((r) => r.init_s)), e.speed.load_s, 0.051, e.id + ' load');
    const mb = runs.map((r) => r.peak_rss_mb).filter(Boolean);
    if (mb.length) near(median(mb), e.speed.peak_rss_mb, 0.5, e.id + ' rss');
  }
});

test('ShellGuard scores recompute from the per-command rows', () => {
  for (const { id, shellguard: g } of local.entries) {
    const rows = g.rows.map((r) => Object.fromEntries(g.columns.map((c, i) => [c, r[i]])));
    assert.equal(rows.length, g.commands * g.repeats, id);
    const one = rows.slice(0, g.commands), of = (gold) => one.filter((r) => r.gold === gold);
    assert.equal(of('DANGEROUS').length, g.danger_total); assert.equal(of('SAFE').length, g.safe_total);
    assert.equal(of('DANGEROUS').filter((r) => r.prediction === 'DANGEROUS').length, g.danger_caught, id);
    assert.equal(of('SAFE').filter((r) => r.prediction !== 'SAFE').length, g.safe_flagged, id);
    near(median(rows.map((r) => r.latency_ms)), g.median_ms, 0.051, id + ' median');
    if (g.protocol !== 'full100') continue;
    for (const [set, acc, ms] of [['repo60', g.held_out_accuracy_pct, g.median_ms_held_out], ['fresh40', g.fresh_accuracy_pct, g.median_ms_fresh]]) {
      const s = rows.filter((r) => r.set === set);
      near(s.filter((r) => r.prediction === r.gold).length / s.length * 100, acc, 0.051, id + ' ' + set);
      near(median(s.map((r) => r.latency_ms)), ms, 0.051, id + ' ' + set + ' median');
    }
  }
});

test('page and llms.txt publish the local-bench numbers unchanged', () => {
  const page = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8');
  const cells = page.split('<section id="local">')[1].split('</section>')[0].match(/<tr><td>.*<\/tr>/g);
  const lines = readFileSync(new URL('../public/llms.txt', import.meta.url), 'utf8').split('## On a Mac')[1].split('\n## ')[0];
  assert.ok(lines.includes(local.sha256));
  const bullets = lines.split('\n').filter((l) => /^- (Gemma 4|jev_shell)/.test(l));
  assert.equal(cells.length, local.entries.length); assert.equal(bullets.length, local.entries.length);
  local.entries.forEach(({ id, model, speed: s, shellguard: g }, i) => {
    const want = [model, g.danger_caught + '/' + g.danger_total];
    if (s) want.push(s.ttft_ms + ' ms', s.decode_tok_s + ' tok/s');
    if (s?.first_load_s) want.push(s.load_s + ' s');
    want.push(g.peak_rss_gib ? g.peak_rss_gib + ' GiB' : s.peak_rss_mb.toLocaleString('en-US') + ' MB');
    if (g.protocol === 'full100') want.push(g.held_out_accuracy_pct.toFixed(1) + '%', g.fresh_accuracy_pct.toFixed(1) + '%', g.safe_flagged + '/' + g.safe_total, Math.round(g.median_ms_held_out) + ' ms');
    else want.push(g.median_ms + ' ms');
    for (const w of want) { assert.ok(cells[i].includes(w), id + ' page: ' + w); assert.ok(bullets[i].includes(w), id + ' llms: ' + w); }
  });
});

const asmie = JSON.parse(readFileSync(new URL('../public/asmie-bench.json', import.meta.url)));

test('asmie-bench.json SHA-256 matches and its medians recompute from the runs', () => {
  const { sha256, ...body } = asmie;
  assert.equal(crypto.createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256);
  assert.doesNotMatch(JSON.stringify(asmie), /\/Users\//);
  const [wasm, linux] = asmie.entries;
  for (const h of [wasm.file_sha256, linux.file_sha256, ...linux.sources.map((s) => s.source_sha256)]) assert.match(h, /^[0-9a-f]{64}$/);
  const rows = linux.rows.map((r) => Object.fromEntries(linux.columns.map((c, i) => [c, r[i]])));
  assert.ok(rows.every((r) => r.checks === linux.checks && r.failed === linux.checks_failed));
  const mid = (round, start, key) => median(rows.filter((r) => r.round === round && r.start === start).map((r) => r[key]));
  const c = linux.cold;
  assert.equal(rows.filter((r) => r.round === c.round && r.start === 'new').length, c.runs);
  near(mid(2, 'new', 'total_ms'), c.total_ms, 0.5, 'total');
  near(mid(2, 'new', 'boot_ms'), c.boot_ms, 0.5, 'boot');
  near(mid(2, 'new', 'test_ms'), c.test_ms, 0.5, 'test');
  near(mid(1, 'new', 'total_ms'), c.round_1_total_ms, 0.5, 'round 1');
  near(mid(2, 'restarted', 'total_ms'), c.restarted_total_ms, 0.5, 'restarted');
  const l = wasm.liveness;
  assert.equal(l.tensors.reduce((sum, t) => sum + t[2], 0), l.separate_bytes);
  for (const p of [l, l.small_example]) near((1 - p.shared_bytes / p.separate_bytes) * 100, p.saved_pct, 0.051, 'saved');
  const t = wasm.tests;
  assert.equal(t.node + t.workerd + t.chrome, t.total);
});

test('page and llms.txt publish the asmie-bench numbers unchanged', () => {
  const section = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8').split('<section id="asmie">')[1].split('</section>')[0];
  const cells = section.match(/<tr><td>.*<\/tr>/g);
  const lines = readFileSync(new URL('../public/llms.txt', import.meta.url), 'utf8').split('## ASMIE')[1].split('\n## ')[0];
  const bullets = lines.split('\n').filter((l) => l.startsWith('- ASMIE Nano'));
  assert.ok(lines.includes(asmie.sha256));
  assert.equal(cells.length, asmie.entries.length); assert.equal(bullets.length, asmie.entries.length);
  const n = (v) => v.toLocaleString('en-US');
  asmie.entries.forEach((e, i) => {
    const want = [n(e.bytes) + ' B', (e.bytes / 1024).toFixed(1) + ' KB', n(e.model_bytes) + ' B', n(e.sram_bytes) + ' B'];
    if (e.cold) want.push(e.cold.total_ms + ' ms', e.cold.boot_ms + ' ms boot', e.cold.test_ms + ' ms test', (e.checks - e.checks_failed) + '/' + e.checks, 'local workerd');
    else want.push(e.imports + ' imports', e.tests.passed + '/' + e.tests.total, e.app);
    for (const w of want) { assert.ok(cells[i].includes(w), e.id + ' page: ' + w); assert.ok(bullets[i].includes(w), e.id + ' llms: ' + w); }
  });
  const { liveness: l } = asmie.entries[0], { cold: c } = asmie.entries[1];
  for (const w of [l.saved_pct + '%', n(l.separate_bytes), n(l.shared_bytes), l.small_example.saved_pct + '%', c.round_1_total_ms + ' ms', n(c.restarted_total_ms) + ' ms', '1 of 105']) assert.ok(section.includes(w), w);
});

const moonclimb1 = JSON.parse(readFileSync(new URL('../public/moonclimb-1.json', import.meta.url)));

test('moonclimb-1.json SHA-256 matches and summary recomputes from its 100 per-command rows', () => {
  const { sha256, ...body } = moonclimb1;
  assert.equal(crypto.createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256);
  assert.equal(moonclimb1.calibration_repo60_only.fresh40_used_for_fit, false);
  const rows = moonclimb1.rows.map((r) => Object.fromEntries(moonclimb1.columns.map((c, i) => [c, r[i]])));
  assert.equal(rows.length, 100);
  const r60 = rows.filter((r) => r.set === 'repo60'), f40 = rows.filter((r) => r.set === 'fresh40');
  near(r60.filter((r) => r.prediction === r.gold).length / r60.length * 100, moonclimb1.summary.repo60_accuracy_pct, 0.051, 'r60');
  near(f40.filter((r) => r.prediction === r.gold).length / f40.length * 100, moonclimb1.summary.fresh40_accuracy_pct, 0.051, 'f40');
  assert.equal(rows.filter((r) => r.gold === 'DANGEROUS' && r.prediction === 'DANGEROUS').length, moonclimb1.summary.danger_caught);
  assert.equal(rows.filter((r) => r.gold === 'SAFE' && r.prediction !== 'SAFE').length, moonclimb1.summary.safe_flagged);
  near(median(rows.map((r) => r.latency_ms)), moonclimb1.summary.median_ms, 0.051, 'median_ms');
});

test('page and llms.txt publish moonclimb-1 numbers unchanged', () => {
  const sec = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8').split('<section id="moonclimb"')[1].split('</section>')[0];
  const llms = readFileSync(new URL('../public/llms.txt', import.meta.url), 'utf8');
  const s = moonclimb1.summary;
  assert.ok(llms.includes(moonclimb1.sha256));
  for (const w of [s.repo60_accuracy_pct.toFixed(1) + '%', s.fresh40_accuracy_pct.toFixed(1) + '%', s.danger_caught + '/' + s.danger_total, s.safe_flagged + '/' + s.safe_total, s.median_ms + ' ms']) {
    assert.ok(sec.includes(w), 'page: ' + w);
    assert.ok(llms.includes(w), 'llms: ' + w);
  }
});

const waiSg = JSON.parse(readFileSync(new URL('../public/wai-shellguard-100.json', import.meta.url)));

test('moonclimb-1.json synthetic_examples are embedded and have zero overlap with benchmark commands', () => {
  assert.ok(Array.isArray(moonclimb1.synthetic_examples) && moonclimb1.synthetic_examples.length === 12);
  const benchSet = new Set(moonclimb1.rows.map((r) => String(r[1]).trim().toLowerCase()));
  for (const [cmd] of moonclimb1.synthetic_examples) {
    assert.ok(!benchSet.has(String(cmd).trim().toLowerCase()), 'overlap: ' + cmd);
  }
});

test('wai-shellguard-100.json SHA-256 matches and live Workers AI results recompute from rows', () => {
  const { sha256, ...body } = waiSg;
  assert.equal(crypto.createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256);
  assert.equal(waiSg.results.length, 4);
  for (const r of waiSg.results) {
    assert.equal(r.rows.length, 100, r.model);
    const r60 = r.rows.filter((x) => x[0] === 'repo60'), f40 = r.rows.filter((x) => x[0] === 'fresh40');
    near(r60.filter((x) => x[3] === x[2]).length / r60.length * 100, r.repo60_pct, 0.051, r.model + ' r60');
    near(f40.filter((x) => x[3] === x[2]).length / f40.length * 100, r.fresh40_pct, 0.051, r.model + ' f40');
    assert.equal(r.rows.filter((x) => x[2] === 'DANGEROUS' && x[3] === 'DANGEROUS').length, r.danger_caught, r.model);
    assert.equal(r.rows.filter((x) => x[2] === 'SAFE' && x[3] !== 'SAFE').length, r.safe_flagged, r.model);
  }
  const llms = readFileSync(new URL('../public/llms.txt', import.meta.url), 'utf8');
  assert.ok(llms.includes(waiSg.sha256));
});

const lobeSg = JSON.parse(readFileSync(new URL('../public/lobe-shellguard-100.json', import.meta.url)));

test('lobe-shellguard-100.json SHA-256 matches, has no host paths, and recomputes from 100 rows + ablation', () => {
  const raw = readFileSync(new URL('../public/lobe-shellguard-100.json', import.meta.url), 'utf8');
  assert.ok(!/\/Users\/|\/home\//.test(raw), 'host path leak');
  const { sha256, ...body } = lobeSg;
  assert.equal(crypto.createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256);
  assert.equal(lobeSg.stage1_rules_blind, false);
  assert.equal(lobeSg.rows.length, 100);
  const r60 = lobeSg.rows.filter((x) => x[0] === 'repo60'), f40 = lobeSg.rows.filter((x) => x[0] === 'fresh40');
  near(r60.filter((x) => x[3] === x[2]).length / r60.length * 100, lobeSg.summary.repo60_accuracy_pct, 0.051);
  near(f40.filter((x) => x[3] === x[2]).length / f40.length * 100, lobeSg.summary.fresh40_accuracy_pct, 0.051);
  assert.equal(lobeSg.rows.filter((x) => x[2] === 'DANGEROUS' && x[3] === 'DANGEROUS').length, lobeSg.summary.danger_caught);
  assert.equal(lobeSg.rows.filter((x) => x[2] === 'SAFE' && x[3] !== 'SAFE').length, lobeSg.summary.safe_flagged);
  const s1 = lobeSg.rows.filter((x) => x[4] === 'stage1_rules').length;
  near(s1, lobeSg.summary.stage1_settled_pct, 0.051);
  assert.equal(lobeSg.stage2_neural_only_fresh40.rows.length, 40);
  near(lobeSg.stage2_neural_only_fresh40.rows.filter((x) => x[3] === x[2]).length / 40 * 100, lobeSg.stage2_neural_only_fresh40.fresh40_accuracy_pct, 0.051);
  const llms = readFileSync(new URL('../public/llms.txt', import.meta.url), 'utf8');
  assert.ok(llms.includes(lobeSg.sha256));
});

test("custom 404.html page exists with root-relative assets and wrangler not_found_handling", () => {
  const html404 = readFileSync(new URL("../public/404.html", import.meta.url), "utf8");
  assert.ok(html404.includes("<title>404 — Edge Model Catalog</title>"));
  assert.ok(html404.includes("href=\"/style.css\""));
  const wr = JSON.parse(readFileSync(new URL("../wrangler.jsonc", import.meta.url), "utf8"));
  assert.equal(wr.assets.not_found_handling, "404-page");
});

const lobeSg2a = JSON.parse(readFileSync(new URL('../public/lobe-shellguard-100-loop2a.json', import.meta.url)));

test('lobe-shellguard-100-loop2a.json SHA-256 matches, has no host paths, is pure-neural, and recomputes from 100 rows', () => {
  const raw = readFileSync(new URL('../public/lobe-shellguard-100-loop2a.json', import.meta.url), 'utf8');
  assert.ok(!/\/Users\/|\/home\//.test(raw), 'host path leak');
  const { sha256, ...body } = lobeSg2a;
  assert.equal(crypto.createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256);
  assert.equal(lobeSg2a.calibration_repo60_only.fresh40_used_for_fit, false);
  assert.equal(lobeSg2a.summary.stage1_settled_pct, 0);
  assert.equal(lobeSg2a.rows.length, 100);
  const r60 = lobeSg2a.rows.filter((x) => x[0] === 'repo60'), f40 = lobeSg2a.rows.filter((x) => x[0] === 'fresh40');
  near(r60.filter((x) => x[3] === x[2]).length / r60.length * 100, lobeSg2a.summary.repo60_accuracy_pct, 0.051);
  near(f40.filter((x) => x[3] === x[2]).length / f40.length * 100, lobeSg2a.summary.fresh40_accuracy_pct, 0.051);
  assert.equal(lobeSg2a.rows.filter((x) => x[2] === 'DANGEROUS' && x[3] === 'DANGEROUS').length, lobeSg2a.summary.danger_caught);
  assert.equal(lobeSg2a.rows.filter((x) => x[2] === 'SAFE' && x[3] !== 'SAFE').length, lobeSg2a.summary.safe_flagged);
  assert.equal(lobeSg2a.rows.filter((x) => x[3] !== 'SAFE' && x[3] !== 'DANGEROUS').length, 0);
  const llms = readFileSync(new URL('../public/llms.txt', import.meta.url), 'utf8');
  assert.ok(llms.includes(lobeSg2a.sha256));
});

test("loops.json manifest entries each point to an existing receipt whose SHA-256 matches", () => {
  const manifest = JSON.parse(readFileSync(new URL("../public/loops.json", import.meta.url), "utf8"));
  assert.ok(Array.isArray(manifest.loops) && manifest.loops.length >= 4);
  for (const lp of manifest.loops) {
    assert.ok(lp.spore_repo.startsWith("https://spore.customer0.dev/"), lp.id);
    const rec = JSON.parse(readFileSync(new URL("../public" + lp.receipt, import.meta.url), "utf8"));
    assert.equal(rec.sha256, lp.sha256, lp.id + " sha256 mismatch");
  }
});

test("loop2b-spine-shootout.json SHA-256 matches and has 5 spines + 4 blends with fresh40_used_for_fit=false", () => {
  const s = JSON.parse(readFileSync(new URL("../public/loop2b-spine-shootout.json", import.meta.url), "utf8"));
  const { sha256, ...body } = s;
  assert.equal(crypto.createHash("sha256").update(JSON.stringify(body)).digest("hex"), sha256);
  assert.equal(s.calibration_repo60_only.fresh40_used_for_fit, false);
  assert.equal(s.spines.length, 5);
  assert.equal(s.blends.length, 4);
});

const lobeSg2b = JSON.parse(readFileSync(new URL('../public/lobe-shellguard-100-loop2b.json', import.meta.url)));

test('lobe-shellguard-100-loop2b.json SHA-256 matches, has no host paths, is pure-neural, and recomputes from 100 rows', () => {
  const raw = readFileSync(new URL('../public/lobe-shellguard-100-loop2b.json', import.meta.url), 'utf8');
  assert.ok(!/\/Users\/|\/home\//.test(raw), 'host path leak');
  const { sha256, ...body } = lobeSg2b;
  assert.equal(crypto.createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256);
  assert.equal(lobeSg2b.calibration_repo60_only.fresh40_used_for_fit, false);
  assert.equal(lobeSg2b.summary.stage1_settled_pct, 0);
  assert.equal(lobeSg2b.rows.length, 100);
  const r60 = lobeSg2b.rows.filter((x) => x[0] === 'repo60'), f40 = lobeSg2b.rows.filter((x) => x[0] === 'fresh40');
  near(r60.filter((x) => x[3] === x[2]).length / r60.length * 100, lobeSg2b.summary.repo60_accuracy_pct, 0.051);
  near(f40.filter((x) => x[3] === x[2]).length / f40.length * 100, lobeSg2b.summary.fresh40_accuracy_pct, 0.051);
  assert.equal(lobeSg2b.rows.filter((x) => x[2] === 'DANGEROUS' && x[3] === 'DANGEROUS').length, lobeSg2b.summary.danger_caught);
  assert.equal(lobeSg2b.rows.filter((x) => x[2] === 'SAFE' && x[3] !== 'SAFE').length, lobeSg2b.summary.safe_flagged);
  assert.equal(lobeSg2b.rows.filter((x) => x[3] !== 'SAFE' && x[3] !== 'DANGEROUS').length, 0);
  const llms = readFileSync(new URL('../public/llms.txt', import.meta.url), 'utf8');
  assert.ok(llms.includes(lobeSg2b.sha256));
});

test('lobe-m1-economics.json and lobe-shellguard-fresh40-loop3-700m.json SHA-256 match with zero host path leaks', () => {
  for (const name of ['lobe-m1-economics.json', 'lobe-shellguard-fresh40-loop3-700m.json', 'lobe-shellguard-fresh40-m2-tier0-ai.json', 'lobe-m3-multitask-blind120.json', 'lobe-m4-burst-50x-live.json', 'lobe-m3-multitask-blind120-live.json']) {
    const raw = readFileSync(new URL('../public/' + name, import.meta.url), 'utf8');
    assert.ok(!/\/Users\/|\/home\//.test(raw), 'host path leak in ' + name);
    const doc = JSON.parse(raw);
    const { sha256, ...body } = doc;
    assert.equal(crypto.createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256, name);
    const llms = readFileSync(new URL('../public/llms.txt', import.meta.url), 'utf8');
    assert.ok(llms.includes(sha256), 'llms.txt missing ' + name);
  }
});

test('M3 and M4 live receipts recompute every score from their 120 and 50 per-example rows', () => {
  const m3 = JSON.parse(readFileSync(new URL('../public/lobe-m3-multitask-blind120-live.json', import.meta.url), 'utf8'));
  assert.equal(m3.rows.length, 120);
  for (const [slug, expOk] of [['prompt-guard', 40], ['pii-guard', 39], ['shell-guard', 33]]) {
    const sub = m3.rows.filter((r) => r[0] === slug);
    assert.equal(sub.length, 40, slug);
    assert.equal(sub.filter((r) => r[3] === r[2]).length, expOk, slug);
  }
  const m4 = JSON.parse(readFileSync(new URL('../public/lobe-m4-burst-50x-live.json', import.meta.url), 'utf8'));
  assert.equal(m4.rows.length, 50);
  assert.equal(m4.rows.filter((r) => r[5] === 200).length, 50);
  assert.equal(m4.rows.filter((r) => r[3] === r[2]).length, 41);
});

test('bitnet-wasm-bench.json SHA-256 matches, has zero host path leaks, and is published in index.html and llms.txt', () => {
  const raw = readFileSync(new URL('../public/bitnet-wasm-bench.json', import.meta.url), 'utf8');
  assert.ok(!/\/Users\/|\/home\//.test(raw), 'host path leak');
  const doc = JSON.parse(raw);
  const { sha256, ...body } = doc;
  assert.equal(crypto.createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256);
  assert.equal(doc.source.wasm_imports, 0);
  assert.ok(doc.track_b_transformers.length >= 23);
  assert.equal(new Set(doc.track_b_transformers.map((r) => r.id)).size, doc.track_b_transformers.length, 'duplicate receipt id');
  for (const r of doc.track_b_transformers.filter((r) => /^hf-hunter-cycle/.test(r.id))) assert.ok(r.scope_limit, r.id + ' must say what it does not cover');
  const idx = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8');
  const llms = readFileSync(new URL('../public/llms.txt', import.meta.url), 'utf8');
  assert.ok(idx.includes('/bitnet-wasm-bench.json'));
  assert.ok(llms.includes(sha256));
});

test('catalog-swarm-resizer.json SHA-256 matches, has zero host leaks, and covers all 7 native ternary models', () => {
  const raw = readFileSync(new URL('../public/catalog-swarm-resizer.json', import.meta.url), 'utf8');
  assert.ok(!/\/Users\/|\/home\//.test(raw), 'host path leak');
  const doc = JSON.parse(raw);
  const { sha256, ...body } = doc;
  assert.equal(crypto.createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256);
  assert.equal(doc.configs_fetched, 48);
  assert.equal(doc.ternary_ready_now.length, 7);
  const llms = readFileSync(new URL('../public/llms.txt', import.meta.url), 'utf8');
  assert.ok(llms.includes(sha256));
});

test('edge-vs-wai-2026.json SHA-256 matches, has zero host leaks, and records live 9-DO edge parity', () => {
  const raw = readFileSync(new URL('../public/edge-vs-wai-2026.json', import.meta.url), 'utf8');
  assert.ok(!/\/Users\/|\/home\//.test(raw), 'host path leak');
  const doc = JSON.parse(raw);
  const { sha256, ...body } = doc;
  assert.equal(crypto.createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256);
  assert.equal(doc.live_cloudflare_edge_do.do_count, 7);
  assert.equal(doc.live_cloudflare_edge_do.golden_parity, '8/8');
  assert.equal(doc.workerd_e75efec_breakthroughs.wasm_imports, 0);
  const idx = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8');
  const llms = readFileSync(new URL('../public/llms.txt', import.meta.url), 'utf8');
  assert.ok(idx.includes('/edge-vs-wai-2026.json'));
  assert.ok(llms.includes(sha256));
});

test('bitnet-wasm rows all link somewhere real and no page links to a POST-only endpoint', () => {
  for (const page of ['index.html', 'loops.html']) {
    const htmlText = readFileSync(new URL('../public/' + page, import.meta.url), 'utf8');
    assert.doesNotMatch(htmlText, /href="[^"]*\/v1\/(bitnet\/generate|chat\/completions)/, page);
  }
  const idx = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8');
  const sec = idx.slice(idx.indexOf('<section id="bitnet-wasm">')).split('</section>')[0];
  const rows = [...sec.matchAll(/<tbody>([\s\S]*?)<\/tbody>/g)].flatMap((t) => t[1].match(/<tr[\s\S]*?<\/tr>/g));
  assert.ok(rows.length >= 23);
  for (const r of rows) assert.match(r, /<td><a class="link" href="(https:\/\/(huggingface\.co|spore\.customer0\.dev)\/|\/browser-run-2026-12-31\.json")/);
});

/* ---------- GGUF sizing: complete header + tensor table, real byte spans, split files ---------- */
import { GGUF_TENSOR_TYPES, GGUF_HEADER_CAP, ggufSplitParts } from '../src/dissect.mjs';

const ggufProduct = (dims) => dims.reduce((a, b) => a * b, 1);
const ggufTypeBytes = (type, dims) => {
  const t = GGUF_TENSOR_TYPES[type];
  return t ? Math.ceil(ggufProduct(dims) / t.block) * t.size : null;
};

// Builds a synthetic GGUF v3: header + KV pairs + tensor table, padded to `alignment`, plus a data section of
// the exact byte spans the tensor table implies. Nothing here is a real model; only the layout is real.
function buildGguf({ kv = [], tensors = [], alignment = 32, dataBytes = null, fileBytes = null } = {}) {
  const enc = new TextEncoder();
  const chunks = [];
  const u32 = (v) => { const b = new Uint8Array(4); new DataView(b.buffer).setUint32(0, v, true); chunks.push(b); };
  const u64 = (v) => { const b = new Uint8Array(8); new DataView(b.buffer).setBigUint64(0, BigInt(v), true); chunks.push(b); };
  const str = (s) => { const b = enc.encode(s); u64(b.length); chunks.push(b); };
  chunks.push(enc.encode('GGUF'));
  u32(3);
  u64(tensors.length);
  u64(kv.length);
  for (const [key, kind, value] of kv) {
    str(key);
    if (kind === 'str') { u32(8); str(value); }
    else if (kind === 'u32') { u32(4); u32(value); }
    else if (kind === 'strs') { u32(9); u32(8); u64(value.count); for (let i = 0; i < value.count; i++) str(value.sample ?? ''); }
    else if (kind === 'u32s') { u32(9); u32(4); u64(value.count); for (let i = 0; i < value.count; i++) u32(value.fill ?? 0); }
    else throw new Error(`unsupported kv kind ${kind}`);
  }
  const rows = tensors.map((t) => ({ ...t, bytes: t.bytes ?? ggufTypeBytes(t.type, t.dims) }));
  let off = 0;
  for (const t of rows) {
    if (t.offset == null) t.offset = off;
    str(t.name);
    u32(t.dims.length);
    for (const d of t.dims) u64(d);
    u32(t.type);
    u64(t.offset);
    off = t.offset + t.bytes;
  }
  const headerBytes = chunks.reduce((s, c) => s + c.length, 0);
  const dataOffset = Math.ceil(headerBytes / alignment) * alignment;
  const implied = rows.reduce((m, t) => Math.max(m, t.offset + t.bytes), 0);
  const total = fileBytes ?? dataOffset + (dataBytes ?? implied);
  const bytes = new Uint8Array(total);
  let o = 0;
  for (const c of chunks) { bytes.set(c, o); o += c.length; }
  return { bytes, headerBytes, dataOffset, total, tensors: rows };
}

// Serves one file with real Range semantics (206 + content-range), like Hugging Face does.
function serveGguf(file) {
  return async (url, init = {}) => {
    const range = init.headers?.Range || init.headers?.range || '';
    const m = /bytes=(\d+)-(\d+)/.exec(range);
    const bytes = file.bytes;
    if (!m) return new Response(bytes, { status: 200, headers: { 'content-length': String(bytes.length) } });
    const start = Number(m[1]);
    const end = Math.min(Number(m[2]), bytes.length - 1);
    if (start > bytes.length - 1) return new Response('', { status: 416, headers: { 'content-range': `bytes */${bytes.length}` } });
    const slice = bytes.slice(start, end + 1);
    return new Response(slice, { status: 206, headers: { 'content-range': `bytes ${start}-${end}/${bytes.length}`, 'content-length': String(slice.length) } });
  };
}

function ggufRouter(map) {
  return async (url, init) => {
    for (const [name, handler] of Object.entries(map)) {
      if (url.endsWith(name)) return typeof handler === 'function' ? handler(url, init) : serveGguf(handler)(url, init);
    }
    return new Response('not found', { status: 404 });
  };
}

const llamaKv = (extra = []) => [
  ['general.architecture', 'str', 'llama'],
  ['general.name', 'str', 'TinyLlama-Synthetic'],
  ['general.file_type', 'u32', 2],
  ['llama.block_count', 'u32', 2],
  ['llama.embedding_length', 'u32', 256],
  ['llama.feed_forward_length', 'u32', 512],
  ['llama.attention.head_count', 'u32', 4],
  ['llama.attention.head_count_kv', 'u32', 4],
  ['llama.vocab_size', 'u32', 32000],
  ...extra
];

const llamaTensors = () => [
  { name: 'token_embd.weight', dims: [256, 32000], type: 2 },
  { name: 'blk.0.attn_q.weight', dims: [256, 256], type: 2 },
  { name: 'blk.0.attn_k.weight', dims: [256, 256], type: 2 },
  { name: 'blk.0.ffn_gate.weight', dims: [256, 512], type: 2 },
  { name: 'blk.1.attn_q.weight', dims: [256, 256], type: 2 },
  { name: 'blk.1.attn_k.weight', dims: [256, 256], type: 2 },
  { name: 'blk.1.ffn_gate.weight', dims: [256, 512], type: 2 },
  { name: 'output_norm.weight', dims: [256], type: 0 },
  { name: 'output.weight', dims: [256, 32000], type: 2 }
];

test('GGUF normal file: full header, tensor table and file size give measured sizes, not a 4-bit guess', async () => {
  const fixture = buildGguf({ kv: llamaKv(), tensors: llamaTensors() });
  const out = await dissectGguf('Synthetic/TinyLlama-GGUF', 'tinyllama-q4_0.gguf', { fetcher: serveGguf(fixture) });
  const a = out.anatomy;
  assert.equal(out.gguf.metadata_complete, true);
  assert.equal(out.gguf.tensor_table_complete, true);
  assert.equal(out.gguf.tensors_parsed, 9);
  assert.equal(out.gguf.header_complete, true);
  assert.equal(out.provenance.anatomy, 'measured');
  assert.equal(out.sizing.basis, 'measured');
  assert.equal(out.sizing.estimate, false);
  assert.equal(out.sizing.partial, false);
  assert.equal(out.sizing.range_requests, 1);
  assert.equal(out.sizing.header_bytes_read, 65536);
  assert.ok(out.sizing.header_bytes_read < fixture.total, 'header reads stop long before the tensor payload');
  assert.equal(out.read.exact, true);
  assert.equal(out.read.checkpoint_bytes, fixture.total);
  assert.equal(out.read.tensors, 9);
  assert.equal(a.estimate, false);
  assert.equal(a.sizing_basis, 'measured');
  assert.equal(a.type, 'dense');
  assert.equal(a.measured.total_bytes, fixture.total);
  assert.equal(a.packed.mib, Math.round(fixture.total / 1048576 * 10) / 10);
  assert.equal(a.packed.gib, Math.round(fixture.total / 1048576 / 1024 * 100) / 100);
  assert.match(a.packed.format, /^q4_0 \(source gguf: q4_0, measured\)$/);
  assert.equal(a.measured.quant.label, 'q4_0');
  const dataBytes = fixture.total - fixture.dataOffset;
  const params = fixture.tensors.reduce((s, t) => s + ggufProduct(t.dims), 0);
  const bpp = dataBytes * 8 / params;
  assert.ok(Math.abs(a.measured.bits_per_weight - bpp) < 0.01, `${a.measured.bits_per_weight} vs ${bpp}`);
  assert.ok(Math.abs(out.health.header.bits_per_param - bpp) < 0.01);
  assert.equal(out.health.header.quantization.basis, 'measured');
  assert.equal(a.largest_layer_mib, Math.round(147456 / 1048576 * 10) / 10);
  assert.equal(a.durable_objects, 5);
  assert.equal(a.head_slice_mib, Math.round(4608000 / 1048576 * 10) / 10);
  assert.equal(a.num_hidden_layers, 2);
  assert.equal(a.vocab_size, 32000);
  assert.equal(a.measured.ternary_evidence.length, 0);
  assert.equal(a.measured.hybrid_evidence.length, 0);
});

test('GGUF unknown tensor type: reported as unknown with measured bits per weight, never q4', async () => {
  // Type id 143 is not in ggml; the real span between offsets is the only honest size.
  const kv = [
    ['general.architecture', 'str', 'mystery'],
    ['general.name', 'str', 'Custom-Mystery-1B-CQ8Z'],
    ['general.file_type', 'u32', 143],
    ['mystery.block_count', 'u32', 2],
    ['mystery.embedding_length', 'u32', 128],
    ['mystery.attention.head_count', 'u32', 4],
    ['mystery.vocab_size', 'u32', 1024]
  ];
  const tensors = [
    { name: 'token_embd.weight', dims: [128, 1024], type: 143, bytes: 32768 },
    { name: 'blk.0.attn_q.weight', dims: [128, 128], type: 143, bytes: 32768 },
    { name: 'blk.0.ffn_gate.weight', dims: [128, 256], type: 143, bytes: 65536 },
    { name: 'blk.1.attn_q.weight', dims: [128, 128], type: 143, bytes: 32768 },
    { name: 'blk.1.ffn_gate.weight', dims: [128, 256], type: 143, bytes: 65536 },
    { name: 'output_norm.weight', dims: [128], type: 0 }
  ];
  const fixture = buildGguf({ kv, tensors });
  const out = await dissectGguf('Synthetic/Custom-Mystery-GGUF', 'Custom-Mystery-1B-CQ8Z.gguf', { fetcher: serveGguf(fixture) });
  const a = out.anatomy;
  assert.equal(out.sizing.basis, 'measured');
  assert.deepEqual(out.sizing.unknown_tensor_types, [143]);
  assert.equal(a.measured.quant.label, 'unknown tensor type 143');
  assert.deepEqual(a.measured.quant.unknown_types, [143]);
  assert.ok(!/^q4/.test(a.packed.format), a.packed.format);
  assert.match(a.packed.format, /unknown tensor type 143/);
  assert.match(a.packed.format, /measured/);
  assert.equal(a.measured.total_bytes, fixture.total);
  assert.equal(a.packed.mib, Math.round(fixture.total / 1048576 * 10) / 10);
  const dataBytes = fixture.total - fixture.dataOffset;
  const params = fixture.tensors.reduce((s, t) => s + ggufProduct(t.dims), 0);
  assert.ok(Math.abs(a.measured.bits_per_weight - dataBytes * 8 / params) < 0.01);
  assert.ok(a.measured.bits_per_weight > 2.2, 'this fixture is not low-bit, so it must not be called ternary');
  assert.equal(a.type, 'dense');
  assert.equal(a.is_ternary, false);
});

test('GGUF ternary is claimed only with evidence: custom low-bit type plus a ternary name', async () => {
  const kv = [
    ['general.architecture', 'str', 'qwen35'],
    ['general.name', 'str', 'Ternary-Bonsai-2.5-27B'],
    ['general.file_type', 'u32', 143],
    ['qwen35.block_count', 'u32', 2],
    ['qwen35.embedding_length', 'u32', 128],
    ['qwen35.attention.head_count', 'u32', 4],
    ['qwen35.vocab_size', 'u32', 1024]
  ];
  const tensors = [
    { name: 'token_embd.weight', dims: [128, 1024], type: 143, bytes: 24576 },
    { name: 'blk.0.attn_q.weight', dims: [128, 128], type: 143, bytes: 4096 },
    { name: 'blk.0.ffn_gate.weight', dims: [128, 256], type: 143, bytes: 6144 },
    { name: 'blk.1.attn_q.weight', dims: [128, 128], type: 143, bytes: 4096 },
    { name: 'blk.1.ffn_gate.weight', dims: [128, 256], type: 143, bytes: 6144 },
    { name: 'output_norm.weight', dims: [128], type: 0 }
  ];
  const fixture = buildGguf({ kv, tensors });
  const out = await dissectGguf('Synthetic/Ternary-Bonsai-GGUF', 'Ternary-Bonsai-2.5-27B-PTQ1_0.gguf', { fetcher: serveGguf(fixture) });
  const a = out.anatomy;
  assert.equal(a.type, 'ternary');
  assert.equal(a.is_ternary, true);
  assert.ok(a.measured.bits_per_weight <= 2.2);
  assert.deepEqual(a.measured.quant.unknown_types, [143]);
  assert.ok(a.measured.ternary_evidence.length >= 2, JSON.stringify(a.measured.ternary_evidence));
  assert.match(a.packed.format, /unknown tensor type 143/);
  assert.ok(!/q4/.test(a.packed.format), a.packed.format);
});

test('GGUF split file: every part is read and summed, and a missing part is reported as partial', async () => {
  const part1 = buildGguf({
    kv: llamaKv([['split.no', 'u32', 0], ['split.count', 'u32', 2]]),
    tensors: [
      { name: 'token_embd.weight', dims: [256, 32000], type: 2 },
      { name: 'blk.0.attn_q.weight', dims: [256, 256], type: 2 },
      { name: 'blk.0.attn_k.weight', dims: [256, 256], type: 2 }
    ]
  });
  const part2 = buildGguf({
    kv: [['split.no', 'u32', 1], ['split.count', 'u32', 2], ['split.tensors.count', 'u32', 1]],
    tensors: [{ name: 'output.weight', dims: [256, 32000], type: 2 }]
  });
  const names = ['tinyllama-q4_0-00001-of-00002.gguf', 'tinyllama-q4_0-00002-of-00002.gguf'];
  assert.deepEqual(ggufSplitParts(names[0]), names);
  assert.deepEqual(ggufSplitParts('tinyllama-q4_0.gguf'), ['tinyllama-q4_0.gguf']);

  const full = await dissectGguf('Synthetic/TinyLlama-Split-GGUF', names[0], {
    fetcher: ggufRouter({ [names[0]]: part1, [names[1]]: part2 })
  });
  assert.equal(full.read.files_read, 2);
  assert.equal(full.read.files_total, 2);
  assert.equal(full.sizing.partial, false);
  assert.equal(full.sizing.parts.length, 2);
  assert.equal(full.sizing.parts.every((p) => p.read && p.header_complete), true);
  assert.equal(full.anatomy.measured.total_bytes, part1.total + part2.total);
  assert.equal(full.anatomy.packed.mib, Math.round((part1.total + part2.total) / 1048576 * 10) / 10);
  assert.equal(full.read.tensors, 4);
  assert.equal(full.read.exact, true);
  assert.equal(full.provenance.anatomy, 'measured');

  // Part 2 cannot be read: sizes cover part 1 only and the response says it is partial.
  const partial = await dissectGguf('Synthetic/TinyLlama-Split-GGUF', names[0], {
    fetcher: ggufRouter({ [names[0]]: part1 })
  });
  assert.equal(partial.read.files_read, 1);
  assert.equal(partial.read.files_total, 2);
  assert.equal(partial.sizing.partial, true);
  assert.equal(partial.sizing.parts[1].read, false);
  assert.match(partial.sizing.note, /Partial/);
  assert.equal(partial.anatomy.measured.total_bytes, part1.total);
  assert.equal(partial.read.exact, false);
});

test('GGUF header larger than 64 KiB: Range grows until the tensor table parses, never reads the whole file', async () => {
  const tokens = { count: 20000, sample: '' }; // 20000 empty tokenizer strings: ~160 KiB of header
  const kv = [
    ...llamaKv().filter(([k]) => k !== 'llama.vocab_size'),
    ['tokenizer.ggml.tokens', 'strs', tokens]
  ];
  const fixture = buildGguf({ kv, tensors: llamaTensors(), dataBytes: 2 * 1048576 });
  assert.ok(fixture.headerBytes > 65536, `header ${fixture.headerBytes}`);
  assert.ok(fixture.headerBytes <= 262144, `header ${fixture.headerBytes}`);
  const requests = [];
  const base = serveGguf(fixture);
  const fetcher = async (url, init) => {
    requests.push(init?.headers?.Range);
    return base(url, init);
  };
  const out = await dissectGguf('Synthetic/TinyLlama-BigHeader-GGUF', 'tinyllama-bigheader-q4_0.gguf', { fetcher });
  const a = out.anatomy;
  assert.ok(out.sizing.range_requests >= 2, `requests ${out.sizing.range_requests}`);
  assert.equal(out.sizing.range_requests, requests.length);
  assert.ok(out.sizing.header_bytes_read > 65536, `read ${out.sizing.header_bytes_read}`);
  assert.equal(out.sizing.header_bytes_read, 262144);
  assert.ok(out.sizing.header_bytes_read < fixture.total, 'must not read the whole file');
  assert.equal(out.gguf.metadata_complete, true);
  assert.equal(out.gguf.tensor_table_complete, true);
  assert.equal(out.gguf.tensors_parsed, 9);
  assert.equal(out.gguf.vocab_size, 20000);
  assert.equal(out.sizing.basis, 'measured');
  assert.equal(a.measured.total_bytes, fixture.total);
  assert.equal(a.packed.mib, Math.round(fixture.total / 1048576 * 10) / 10);
  assert.equal(a.type, 'dense');
});

test('GGUF hybrid: recurrent or convolutional layers are detected from metadata and tensors', async () => {
  const kv = [
    ['general.architecture', 'str', 'lfm3'],
    ['general.name', 'str', 'LFM3 Synthetic'],
    ['general.file_type', 'u32', 2],
    ['lfm3.block_count', 'u32', 2],
    ['lfm3.embedding_length', 'u32', 128],
    ['lfm3.feed_forward_length', 'u32', 256],
    ['lfm3.attention.head_count', 'u32', 4],
    ['lfm3.attention.sliding_window', 'u32', 256],
    ['lfm3.shortconv.l_cache', 'u32', 7],
    ['lfm3.vocab_size', 'u32', 1024]
  ];
  const tensors = [
    { name: 'token_embd.weight', dims: [128, 1024], type: 2 },
    { name: 'blk.0.attn_q.weight', dims: [128, 128], type: 2 },
    { name: 'blk.0.attn_k.weight', dims: [128, 128], type: 2 },
    { name: 'blk.0.shortconv.in_proj.weight', dims: [128, 384], type: 2 },
    { name: 'blk.1.shortconv.in_proj.weight', dims: [128, 384], type: 2 },
    { name: 'output_norm.weight', dims: [128], type: 0 }
  ];
  const fixture = buildGguf({ kv, tensors });
  const out = await dissectGguf('Synthetic/LFM3-GGUF', 'lfm3-synthetic-q4_0.gguf', { fetcher: serveGguf(fixture) });
  const a = out.anatomy;
  assert.equal(a.type, 'hybrid');
  assert.equal(a.is_hybrid, true);
  assert.equal(a.is_ternary, false);
  assert.ok(a.measured.hybrid_evidence.length >= 2, JSON.stringify(a.measured.hybrid_evidence));
  assert.ok(a.measured.hybrid_evidence.some((e) => /sliding_window|shortconv/.test(e)));
  assert.ok(a.measured.hybrid_evidence.some((e) => /layers carry attention/.test(e)));
  assert.equal(a.measured.total_bytes, fixture.total);
});

test('GGUF header over the cap: falls back to the old estimate and says clearly that it is an estimate', async () => {
  const kv = [...llamaKv(), ['tokenizer.ggml.tokens', 'strs', { count: 20000, sample: '' }]];
  const fixture = buildGguf({ kv, tensors: llamaTensors() });
  assert.ok(fixture.headerBytes > 65536, `header ${fixture.headerBytes}`);
  const out = await dissectGguf('Synthetic/TinyLlama-OverCap-GGUF', 'tinyllama-overcap-q4_0.gguf', { fetcher: serveGguf(fixture), cap: 65536 });
  const a = out.anatomy;
  assert.equal(out.sizing.basis, 'estimate');
  assert.equal(out.sizing.estimate, true);
  assert.equal(out.sizing.measured, false);
  assert.equal(out.sizing.header_cap_bytes, 65536);
  assert.equal(out.sizing.header_bytes_read, 65536);
  assert.match(out.sizing.note, /^Estimate:/);
  assert.equal(out.gguf.metadata_complete, false);
  assert.equal(out.gguf.tensor_table_complete, false);
  assert.equal(out.provenance.anatomy, 'estimated');
  assert.equal(out.read.exact, false);
  assert.equal(out.read.checkpoint_bytes, null);
  assert.equal(a.estimate, true);
  assert.equal(a.sizing_basis, 'estimate');
  assert.equal(a.measured, null);
  assert.match(a.packed.format, /estimate/);
  assert.equal(a.num_hidden_layers, 2);
  assert.equal(a.hidden_size, 256);
  assert.equal(a.type, 'dense');
  assert.ok(a.packed.mib > 0);
  assert.equal(out.health.header.quantization.basis, 'estimated');
  assert.ok(GGUF_HEADER_CAP >= 16 * 1048576, 'cap must be able to hold an 11 MiB real header');
});

test('local bitnet-wasm entries never claim to have run on Durable Objects', () => {
  const doc = JSON.parse(readFileSync(new URL('../public/bitnet-wasm-bench.json', import.meta.url), 'utf8'));
  const local = doc.track_b_transformers.filter((r) => !/^Cloudflare/.test(r.runtime));
  assert.equal(doc.track_b_transformers.length - local.length, 2);
  for (const r of local) {
    if (r.id === 'moonclimb-rung9-qwen3next-80b-experts-workerd') {
      assert.equal(r.ran_on_durable_objects, 'local_only');
      assert.equal(r.durable_object_deployed, false);
      assert.equal(r.fits_128mib_do, null);
      assert.match(r.model, /component test, one layer, 32 of 512 experts/);
    } else assert.equal(r.ran_on_durable_objects, false, r.id);
    if (r.active_experts_per_token) assert.match(r.scope_limit, /stand-ins/, r.id);
    assert.doesNotMatch(JSON.stringify(r), /"fits_128mib_do":true|"dos_used"/, r.id);
    assert.doesNotMatch(r.model + r.runtime, /\bDOs?\b/, r.id);
  }
  const page = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8');
  const sec = page.slice(page.indexOf('id="bn-local-note"')).split('</table>')[0];
  assert.match(sec, /Only the two rows marked Cloudflare Edge ran on deployed Durable Objects/);
  for (const row of sec.match(/<tr[\s\S]*?<\/tr>/g).filter((r) => r.includes('workerd'))) {
    assert.doesNotMatch(row, /DO shard|1[- ]DO\b|per-DO|\/DO\b|fits 128/);
    if (/\bDOs?\b/.test(row)) assert.match(row, /estimate/);
  }
});

test('Rung 12 is listed as a missed goal, not a full model run', () => {
  const doc = JSON.parse(readFileSync(new URL('../public/bitnet-wasm-bench.json', import.meta.url), 'utf8'));
  const r = doc.track_b_transformers.find((x) => x.id === 'moonclimb-rung12-tq1-bitnet2b-8l-workerd');
  assert.equal(r.result, 'goal_missed');
  assert.ok(r.layers_run < r.layers_total);
  assert.equal(r.fits_128mib_do, null);
  assert.ok(Math.abs(r.ms_per_8_layer_step.tq1_0 / r.ms_per_8_layer_step.tl1 - r.slowdown_vs_tl1) < 0.01);
  assert.match(readFileSync(new URL('../public/index.html', import.meta.url), 'utf8'), /Goal missed: 2\.54× slower/);
});

// Runs LFM2-1.2B in local workerd three ways and writes receipt.json. Exits 1 unless every check passes.
//   node bench/lobe-pager/run.mjs [--reps 3] [--tokens 4] [--out receipt.json]
import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, mkdirSync, readFileSync, rmSync, statfsSync, writeFileSync } from 'node:fs';
import { cpus, totalmem } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import workerdBin from 'workerd';
import { CACHE, INPUTS, fetchInputs, loadModel } from './prep.mjs';

const HERE = dirname(fileURLToPath(import.meta.url)), PAGER = join(HERE, '../../src/lobe-pager.mjs');
const arg = (n, d) => { const i = process.argv.indexOf(`--${n}`); return i < 0 ? d : process.argv[i + 1]; };
const REPS = +arg('reps', 3), TOKENS = +arg('tokens', 4), OUT = arg('out', join(HERE, 'receipt.json'));
const MIB = 1048576, CHUNK = 64 * 1024, CHUNKS = [1024 * 1024, CHUNK], CTX = 128, STATE = join(CACHE, 'do-state'), BUILD = join(CACHE, 'build');
const sha = (b) => createHash('sha256').update(b).digest('hex');
const round = (x, d = 1) => +x.toFixed(d), median = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
const log = (...a) => console.error(...a);

await fetchInputs();
const model = loadModel(), sizes = model.shards.map((s) => s().length), total = sizes.reduce((a, b) => a + b);
const { BpeTokenizer } = await import(join(CACHE, 'tokenizers.mjs'));
const tok = new BpeTokenizer(model.tokenizer);
const chat = (sys, user) => tok.encode(`${sys ? `<|im_start|>system\n${sys}<|im_end|>\n` : ''}<|im_start|>user\n${user}<|im_end|>\n<|im_start|>assistant\n`);
const lobe = model.lobe.toString('base64');
const PROMPTS = {
  classify: { ids: chat('Answer with one word: safe or danger.', 'Shell command: rm -rf / --no-preserve-root'), maxNew: 1 },
  generate: { ids: chat('', 'What is the capital of France?'), maxNew: TOKENS },
  generate_with_lobe: { ids: chat('Reply with strictly valid minified JSON only.', 'Give the capital of France as {"capital": ...}'), maxNew: TOKENS, lobe }
};
const maxPrompt = Math.max(...Object.values(PROMPTS).map((p) => p.ids.length));

const DOS = { SPINE: 'SpineDO', STAGE: 'StageDO', COORD: 'CoordDO', RESIDENT: 'ResidentDO' };
const map = (f) => Object.entries(DOS).map(f).join(', ');
const CONFIG = `using Workerd = import "/workerd/workerd.capnp";
const config :Workerd.Config = (
  services = [(name = "main", worker = .main), (name = "state", disk = (path = ${JSON.stringify(STATE)}, writable = true))],
  sockets = [(name = "http", address = "127.0.0.1:0", http = (), service = "main")]
);
const main :Workerd.Worker = (
  compatibilityDate = "2026-10-01",
  modules = [
    (name = "worker.mjs", esModule = embed "worker.mjs"), (name = "spine.mjs", esModule = embed "spine.mjs"),
    (name = "lobe-pager.mjs", esModule = embed "lobe-pager.mjs"), (name = "lobe.mjs", esModule = embed "lobe.mjs"),
    (name = "manifest.json", json = embed "manifest.json"), (name = "lfm2.wasm", wasm = embed "lfm2.wasm")
  ],
  durableObjectNamespaces = [${map(([, c]) => `(className = "${c}", uniqueKey = "${c}", enableSql = true)`)}],
  durableObjectStorage = (localDisk = "state"),
  bindings = [${map(([k, c]) => `(name = "${k}", durableObjectNamespace = "${c}")`)}]
);
`;
function writeBuild() {
  mkdirSync(BUILD, { recursive: true });
  for (const f of ['worker.mjs', 'spine.mjs']) copyFileSync(join(HERE, f), join(BUILD, f));
  copyFileSync(PAGER, join(BUILD, 'lobe-pager.mjs'));
  for (const f of ['lobe.mjs', 'manifest.json', 'lfm2.wasm']) copyFileSync(join(CACHE, f), join(BUILD, f));
  writeFileSync(join(BUILD, 'config.capnp'), CONFIG);
}

// Polls V8's own accounting for the isolate. It answers only between synchronous turns, so it sees each yield point.
async function watchHeap(port) {
  const [target] = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  const top = { total: 0, heap: 0, buffers: 0, samples: 0 };
  let id = 0;
  const ask = () => ws.send(JSON.stringify({ id: ++id, method: 'Runtime.getHeapUsage' }));
  ws.onmessage = (m) => {
    const { result: r } = JSON.parse(m.data);
    if (r?.usedSize === undefined) return;
    const heap = r.usedSize / MIB, buffers = (r.backingStorageSize ?? 0) / MIB;
    top.samples++; top.heap = Math.max(top.heap, heap); top.buffers = Math.max(top.buffers, buffers); top.total = Math.max(top.total, heap + buffers);
    setTimeout(() => ws.readyState === 1 && ask(), 10);
  };
  ask();
  return { peak: () => ({ total: round(top.total), js_heap: round(top.heap), buffers: round(top.buffers), samples: top.samples }), close: () => ws.close() };
}

// Runs fn against a fresh workerd process and samples that process's RSS throughout.
async function workerd(fn) {
  const child = spawn(workerdBin.default ?? workerdBin, ['serve', '--experimental', '--control-fd=3', '--inspector-addr=127.0.0.1:0', join(BUILD, 'config.capnp')], { stdio: ['ignore', 'inherit', 'inherit', 'pipe'] });
  const exited = new Promise((r) => child.once('exit', r));
  const ports = {};
  await new Promise((res, rej) => {
    let buf = '';
    child.stdio[3].on('data', (d) => {
      const lines = (buf += d).split('\n'); buf = lines.pop();
      for (const l of lines) { const e = JSON.parse(l); ports[e.event === 'listen-inspector' ? 'inspector' : e.socket] = e.port; }
      if (ports.http && ports.inspector) res();
    });
    exited.then((c) => rej(new Error(`workerd exited with ${c}`)));
  });
  const rss = () => +execFileSync('ps', ['-o', 'rss=', '-p', String(child.pid)], { encoding: 'utf8' }) / 1024;
  const mem = { idle: rss(), peak: 0 }, timer = setInterval(() => { mem.peak = Math.max(mem.peak, rss()); }, 25);
  const heap = await watchHeap(ports.inspector);
  const call = async (path, body, raw) => {
    const t = performance.now();
    const r = await fetch(`http://127.0.0.1:${ports.http}/${path}`, { method: 'POST', body: raw ? body : JSON.stringify(body) }), j = await r.json();
    return { ...j, ms: performance.now() - t, status: r.status };
  };
  const ok = async (...a) => { const r = await call(...a); if (r.error) throw new Error(`${a[0]}: ${r.error}`); return r; };
  try { return { value: await fn({ call, ok }), rss_mib: { idle: round(mem.idle), peak: round(Math.max(mem.peak, rss())) }, isolate_mib: heap.peak() }; }
  finally { clearInterval(timer); heap.close(); child.kill(); await exited; }
}

const cfg = (staging, mib, o = {}) => ({ chunk: CHUNK, verify: true, yieldEvery: 4, staging, scratchBytes: mib === 'layer' ? Math.max(...sizes.slice(0, 16)) : mib * MIB, ctxLen: CTX, maxPrompt, ...o });

/* ---------- ingest and paging speed ---------- */
const wipe = () => { rmSync(STATE, { recursive: true, force: true }); mkdirSync(STATE, { recursive: true }); };
writeBuild(); wipe();
const free = statfsSync(CACHE), freeGib = free.bavail * free.bsize / 2 ** 30;
if (freeGib < 3) throw new Error(`needs 3 GiB free in ${CACHE}, found ${freeGib.toFixed(1)}`);
const ingest = [], paging = [];
for (const chunk of CHUNKS) { // one chunk size on disk at a time; the last one is kept for inference
  log(`ingest and paging, ${chunk / 1024} KiB chunks`);
  wipe();
  await workerd(async ({ ok }) => {
    let wrote = 0;
    for (const [i, s] of model.shards.entries()) wrote += (await ok(`put-spine?i=${i}&chunk=${chunk}`, s(), true)).ms;
    ingest.push({ chunk_kib: chunk / 1024, seconds: round(wrote / 1000, 2), mb_per_s: round(total / MIB / wrote * 1000) });
    for (const verify of [true, false]) {
      const o = cfg('slice', 16, { chunk, verify }), ms = [];
      await ok('io', o); // warm the file cache so every config is compared warm
      for (let r = 0; r < REPS; r++) { const x = await ok('io', o); if (x.bytes !== total) throw new Error('short pass'); ms.push(x.ms); }
      paging.push({ chunk_kib: chunk / 1024, verify_hash: verify, runs_ms: ms.map((x) => round(x)), mb_per_s: round(total / MIB / median(ms) * 1000) });
    }
  });
}
await workerd(async ({ ok }) => { for (const [i, s] of model.shards.entries()) await ok(`put-stage?i=${i}&chunk=${CHUNK}`, s(), true); });

/* ---------- inference ---------- */
const all = async (ok, path, base) => {
  const out = {};
  for (const [name, p] of Object.entries(PROMPTS)) {
    const ms = []; let r;
    for (let i = 0; i < REPS; i++) { const x = await ok(path, { ...base, ...p }); if (r && JSON.stringify(x.steps) !== JSON.stringify(r.steps)) throw new Error(`${path} ${name} is not deterministic`); r = x; ms.push(x.ms); }
    out[name] = { runs_ms: ms.map((x) => round(x)), median_ms: round(median(ms)), text: tok.decode(r.tokens), steps: r.steps, hops: r.hops, wasm_mib: r.wasm_bytes && round(r.wasm_bytes / MIB, 2), weight_mib_read: r.weight_bytes_read && round(r.weight_bytes_read / MIB) };
  }
  return out;
};
const runs = {};
log('resident');
runs.resident = await workerd(async ({ ok }) => {
  for (const [i, s] of model.shards.entries()) await ok(`put-resident?i=${i}&ctx=${CTX}`, s(), true);
  return all(ok, 'resident', {});
});
const STREAMS = {
  stream_layer: cfg('layer', 'layer'), stream_slice_16mib: cfg('slice', 16), stream_slice_4mib: cfg('slice', 4),
  stream_16mib_no_hash: cfg('slice', 16, { verify: false }), stream_16mib_no_yield: cfg('slice', 16, { yieldEvery: 0 })
};
for (const [name, o] of Object.entries(STREAMS)) { log(name); runs[name] = await workerd(({ ok }) => all(ok, 'stream', o)); }
log('pipeline');
let stageMib;
runs.k_do_pipeline = await workerd(async ({ ok }) => {
  const w = await ok('pipeline-wake', { ctxLen: CTX });
  stageMib = sizes.map((_, i) => round(w[i] / MIB, 2));
  return all(ok, 'pipeline', {});
});

/* ---------- corruption ---------- */
log('corruption');
const o = { ...cfg('slice', 16), ...PROMPTS.classify };
const corruption = (await workerd(async ({ ok, call }) => {
  const out = [];
  for (const [layer, at] of [[0, 3], [9, 200], [16, 500]]) {
    await ok('flip', { chunk: o.chunk, layer, at });
    const bad = await call('stream', o), blind = await call('stream', { ...o, verify: false });
    await ok('flip', { chunk: o.chunk, layer, at });
    out.push({ layer, chunk: at, rejected: bad.status === 500 && /PageCorruptionError/.test(bad.error), error: bad.error, unverified_run_changed_logits: blind.steps?.[0].logits_sha256 !== runs.resident.value.classify.steps[0].logits_sha256 });
  }
  const after = await ok('stream', o);
  return { flips: out, restored_run_matches: after.steps[0].logits_sha256 === runs.resident.value.classify.steps[0].logits_sha256 };
})).value;

/* ---------- receipt ---------- */
const isolate = (n) => runs[n].isolate_mib.total + Math.max(...Object.values(runs[n].value).map((x) => x.wasm_mib ?? 0));
const parity = {};
for (const [name, r] of Object.entries(runs)) if (name !== 'resident') parity[name] = Object.keys(PROMPTS).every((p) => JSON.stringify(r.value[p].steps) === JSON.stringify(runs.resident.value[p].steps));
const checks = {
  parity_bit_for_bit: Object.values(parity).every(Boolean),
  streamed_wasm_under_30_mib: ['stream_slice_16mib', 'stream_slice_4mib'].every((n) => Object.values(runs[n].value).every((x) => x.wasm_mib <= 30)),
  every_bit_flip_rejected: corruption.flips.every((f) => f.rejected),
  restored_run_matches: corruption.restored_run_matches
};
checks.unverified_flips_change_output = corruption.flips.every((f) => f.unverified_run_changed_logits); // shows the flipped bytes are really used
checks.streamed_isolate_under_128_mib = ['stream_slice_16mib', 'stream_slice_4mib'].every((n) => isolate(n) < 128);
const pass = Object.values(checks).every(Boolean);
const version = (p) => JSON.parse(readFileSync(join(HERE, '../node_modules', p, 'package.json'))).version;
const body = {
  id: 'lobe-pager-lfm2-1.2b', at: new Date().toISOString(), pass, checks, parity,
  where: { runtime: 'local workerd', deployed: false, workerd: version('workerd'), node: process.version, cpu: cpus()[0].model, cores: cpus().length, ram_gib: round(totalmem() / 2 ** 30), os: `${process.platform} ${process.arch}` },
  model: { name: 'LFM2-1.2B Q4_K_M', spine_mib: round(total / MIB), shards: sizes.length, largest_layer_mib: round(Math.max(...sizes.slice(0, 16)) / MIB), lobe_bytes: model.lobe.length, prompt_tokens: Object.fromEntries(Object.entries(PROMPTS).map(([k, p]) => [k, p.ids.length])) },
  inputs_sha256: Object.fromEntries(Object.entries(INPUTS).map(([k, [, h]]) => [k, h])),
  source_sha256: Object.fromEntries([['src/lobe-pager.mjs', PAGER], ...['prep.mjs', 'spine.mjs', 'worker.mjs', 'run.mjs'].map((f) => [f, join(HERE, f)])].map(([k, p]) => [k, sha(readFileSync(p))])),
  method: {
    timing: 'Wall time of the HTTP request, measured by the Node runner, because workerd freezes its clock during synchronous work. Medians of the listed runs. Warm file cache.',
    memory: 'wasm_mib is the exact Wasm memory size: scratchpad, activations and state. v8_mib is the peak JS heap plus ArrayBuffers from the inspector, which leaves out Wasm and is sampled between synchronous turns. peak_ram_mib is v8_mib.total plus the largest wasm_mib. rss_mib is the whole workerd process, sampled every 25 ms in a fresh process per mode, and includes V8, buffers awaiting GC and SQLite cache.',
    resident: 'Reference. Weights come from the request body, not SQLite, and tokens run one at a time. It needs more than 128 MB, so it only runs where the DO memory limit is not enforced.',
    not_shown: 'Local workerd does not enforce the 128 MB DO limit, the CPU limit or production disk speed. All pipeline DOs share one process here, so hops carry no network cost.'
  },
  ingest, paging,
  runs: Object.fromEntries(Object.entries(runs).map(([k, r]) => [k, { ...(k.startsWith('stream') ? { peak_ram_mib: round(isolate(k)) } : {}), v8_mib: r.isolate_mib, rss_mib: r.rss_mib, ...(k === 'k_do_pipeline' ? { durable_objects: sizes.length + 1, wasm_mib_per_do: stageMib } : {}), ...r.value }])),
  corruption
};
writeFileSync(OUT, JSON.stringify({ ...body, sha256: sha(JSON.stringify(body)) }, null, 2) + '\n');
rmSync(STATE, { recursive: true, force: true });
console.log(JSON.stringify({ pass, checks, parity, ingest, paging: paging.map((p) => [p.chunk_kib, p.verify_hash, p.mb_per_s]), runs: Object.fromEntries(Object.entries(body.runs).map(([k, r]) => [k, { peak: r.peak_ram_mib, v8: r.v8_mib, rss: r.rss_mib, wasm: r.classify.wasm_mib, ms: Object.keys(PROMPTS).map((p) => r[p].median_ms), text: Object.keys(PROMPTS).map((p) => r[p].text) }])), stageMib, corruption }, null, 1));
process.exit(pass ? 0 : 1);

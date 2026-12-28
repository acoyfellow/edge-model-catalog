import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import { SqliteLayerStore, chunkHash, fnv1a32, planAlignedBlocks, planLobeExecution } from '../src/lobe-pager.mjs';

const MIB = 1024 * 1024;
const adapter = (db) => (sql, ...params) => {
  const stmt = db.prepare(sql);
  return /^\s*SELECT/i.test(sql) ? stmt.all(...params) : stmt.run(...params);
};
const pattern = (n, seed) => { const b = new Uint8Array(n); let h = seed + 1; for (let i = 0; i < n; i++) { h = Math.imul(h, 1664525) + 1013904223 | 0; b[i] = h >>> 24; } return b; };

test('planLobeExecution picks resident, sqlite_layer_stream and k_do_pipeline', () => {
  const resident = planLobeExecution({ totalBytes: 24 * MIB, layers: 16, outputTokens: 64 });
  assert.equal(resident.strategy, 'resident');
  assert.equal(resident.doCount, 1);
  assert.equal(resident.sqliteIoMsPerPass, 0);

  const classifier = planLobeExecution({ totalBytes: 150 * MIB, layers: 24, outputTokens: 1 });
  assert.equal(classifier.strategy, 'sqlite_layer_stream');
  assert.equal(classifier.staging, 'layer');
  assert.equal(classifier.scratchpadBytes, 6.25 * MIB);
  assert.ok(classifier.sqliteIoMsPerPass > 800 && classifier.sqliteIoMsPerPass < 1000);

  const moe = planLobeExecution({ totalBytes: 500 * MIB, layers: 24, activeExpertRatio: 0.125, outputTokens: 32 });
  assert.equal(moe.strategy, 'sqlite_layer_stream');
  assert.ok(moe.sqliteIoMsPerPass < 420);
  assert.ok(Math.abs(moe.sqliteIoMsTotal - 32 * moe.sqliteIoMsPerPass) < 2);

  const chat = planLobeExecution({ totalBytes: 600 * MIB, layers: 24, hiddenSize: 2048, outputTokens: 128 });
  assert.equal(chat.strategy, 'k_do_pipeline');
  assert.equal(chat.doCount, 24); // 25 MiB layers: two do not fit in 30 MiB, so one per DO
  assert.equal(chat.scratchpadBytes, 25 * MIB);
  assert.equal(chat.rpcActivationBytesPerHop, 8192);
});

test('planLobeExecution never plans more weight RAM than its budget', () => {
  // LFM2-1.2B has 40.2 MiB layers, too big for a 16 MiB scratchpad or a 30 MiB DO.
  const lfm2 = { totalBytes: 694.8 * MIB, layers: 16, largestLayerBytes: 40.2 * MIB };
  const stream = planLobeExecution({ ...lfm2, outputTokens: 1 });
  assert.equal(stream.staging, 'row_slice');
  assert.equal(stream.scratchpadBytes, 16 * MIB);
  for (const totalMib of [31, 600, 694.8, 4000]) for (const layers of [4, 16, 80]) {
    const p = planLobeExecution({ totalBytes: totalMib * MIB, layers, outputTokens: 128 }, { strategy: 'k_do_pipeline' });
    assert.ok(p.scratchpadBytes <= 30 * MIB, `${totalMib} MiB / ${layers} layers`);
    assert.ok(p.doCount * p.scratchpadBytes >= totalMib * MIB * 0.999, 'every byte has a home');
  }
});

test('planAlignedBlocks aligns byte ranges to 4 MiB cache blocks', () => {
  assert.deepEqual(planAlignedBlocks(3 * MIB, 6 * MIB).map((b) => b.blockIndex), [0, 1, 2]);
});

test('SqliteLayerStore streams layers through one scratchpad and reads any byte range', () => {
  const store = new SqliteLayerStore(adapter(new DatabaseSync(':memory:')));
  const size = 2 * MIB + 5, layers = [0, 1, 2, 3].map((l) => pattern(size, l)), pad = new Uint8Array(size);
  layers.forEach((b, l) => store.writeLayer(l, b));
  layers.forEach((b, l) => { assert.equal(store.readLayerInto(l, pad), size); assert.equal(fnv1a32(pad), fnv1a32(b)); });
  for (const [off, len] of [[0, 1], [65535, 2], [100, 65536], [size - 7, 7], [131072, 65536]]) {
    store.readRangeInto(2, off, len, pad);
    assert.deepEqual(pad.slice(0, len), layers[2].slice(off, off + len));
  }
  assert.throws(() => store.readLayerInto(0, new Uint8Array(size - 1)), /ScratchpadOverflow/);
  assert.throws(() => store.readRangeInto(0, size - 1, 2, pad), /RangeError/);
  assert.throws(() => store.readLayerInto(9, pad), /LayerMissing/);
});

test('SqliteLayerStore fails closed on flipped, missing, short and misplaced chunks', () => {
  const db = new DatabaseSync(':memory:'), store = new SqliteLayerStore(adapter(db)), size = 256 * 1024, pad = new Uint8Array(size);
  const reset = () => { store.writeLayer(1, pattern(size, 1)); store.writeLayer(2, pattern(size, 2)); };
  const broken = (why) => assert.throws(() => store.readLayerInto(1, pad), new RegExp(`PageCorruptionError.*${why}`));
  const data = (l, c) => new Uint8Array(db.prepare('SELECT data FROM lobe_chunks WHERE layer_id = ? AND chunk_idx = ?').get(l, c).data);
  const put = (b) => db.prepare('UPDATE lobe_chunks SET data = ? WHERE layer_id = 1 AND chunk_idx = 2').run(b);
  reset(); const bad = data(1, 2); bad[4097] ^= 1; put(bad); broken('hash mismatch');
  reset(); put(data(1, 2).slice(0, -4)); broken('wrong length');
  reset(); db.exec('DELETE FROM lobe_chunks WHERE layer_id = 1 AND chunk_idx = 2'); broken('is missing');
  reset(); db.exec('DELETE FROM lobe_chunks WHERE layer_id = 1 AND chunk_idx = 3'); broken('is missing');
  // Intact chunk and hash, wrong place.
  reset(); db.exec('UPDATE lobe_chunks SET (hash32, data) = (SELECT hash32, data FROM lobe_chunks WHERE layer_id = 2 AND chunk_idx = 2) WHERE layer_id = 1 AND chunk_idx = 2'); broken('hash mismatch');
  reset(); assert.equal(store.readLayerInto(1, pad), size);
});

test('chunkHash catches every single-bit flip in a small chunk', () => {
  const b = pattern(67, 3), h = chunkHash(4, 5, b);
  for (let i = 0; i < b.length * 8; i++) { b[i >> 3] ^= 1 << (i & 7); assert.notEqual(chunkHash(4, 5, b), h); b[i >> 3] ^= 1 << (i & 7); }
});

const at = (p) => new URL(`../${p}`, import.meta.url), sha = (b) => createHash('sha256').update(b).digest('hex');

test('lobe-pager receipt is sealed, made by the current source, and its claims recompute', () => {
  const { sha256, ...r } = JSON.parse(readFileSync(at('bench/lobe-pager/receipt.json')));
  assert.equal(sha(JSON.stringify(r)), sha256);
  for (const [f, h] of Object.entries(r.source_sha256)) assert.equal(sha(readFileSync(at(f.startsWith('src/') ? f : `bench/lobe-pager/${f}`))), h, `${f} changed after the receipt was made`);
  assert.equal(r.pass, true);
  const prompts = Object.keys(r.model.prompt_tokens), ref = r.runs.resident;
  assert.ok(r.model.spine_mib > 20 * 30);
  for (const [name, run] of Object.entries(r.runs)) for (const p of prompts) assert.deepEqual(run[p].steps, ref[p].steps, `${name} ${p}`);
  for (const n of ['stream_slice_16mib', 'stream_slice_4mib']) {
    const wasm = Math.max(...prompts.map((p) => r.runs[n][p].wasm_mib));
    assert.ok(wasm <= 30);
    assert.ok(Math.abs(r.runs[n].peak_ram_mib - wasm - r.runs[n].v8_mib.total) < 0.1);
    assert.ok(r.runs[n].peak_ram_mib < 128);
  }
  for (const p of r.paging) {
    const ms = [...p.runs_ms].sort((a, b) => a - b)[p.runs_ms.length >> 1];
    assert.ok(Math.abs(p.mb_per_s - r.model.spine_mib / ms * 1000) < 2);
  }
  for (const f of r.corruption.flips) { assert.match(f.error, /PageCorruptionError/); assert.equal(f.unverified_run_changed_logits, true); }
});

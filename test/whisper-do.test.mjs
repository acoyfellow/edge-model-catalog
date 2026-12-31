import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { handle, readWav, MAX_SECONDS } from '../do/whisper/access.mjs';

function wav(samples, { rate = 16000, channels = 1, bits = 16 } = {}) {
  const b = Buffer.alloc(44 + samples * 2);
  b.write('RIFF', 0); b.writeUInt32LE(36 + samples * 2, 4); b.write('WAVEfmt ', 8); b.writeUInt32LE(16, 16);
  b.writeUInt16LE(1, 20); b.writeUInt16LE(channels, 22); b.writeUInt32LE(rate, 24); b.writeUInt16LE(bits, 34);
  b.write('data', 36); b.writeUInt32LE(samples * 2, 40);
  return new Uint8Array(b);
}
const U = 'https://whisper-do.customer0.dev';
function call(path, { headers = {}, body = wav(1600), success = true, method = 'POST', base = U } = {}) {
  let woken = 0;
  const env = { WHISPER_TOKEN: 'secret', WHISPER_LIMIT: { limit: async () => ({ success }) },
    WHISPER: { idFromName: (n) => n, get: () => ({ transcribe: async (pcm) => { woken++; return { bytes: pcm.length }; } }) } };
  const init = method === 'GET' ? { method, headers } : { method, body, headers: { 'content-length': String(body.length), ...headers } };
  return handle(new Request(base + path, init), env).then((res) => ({ res, woken }));
}
const auth = { authorization: 'Bearer secret' };

test('whisper: a valid request reaches the object', async () => {
  const { res, woken } = await call('/transcribe', { headers: auth });
  assert.equal(res.status, 200); assert.equal(woken, 1); assert.equal((await res.json()).bytes, 3200);
});

test('whisper: refused requests never wake the object', async () => {
  for (const [status, options] of [
    [401, {}], [401, { headers: { authorization: 'Bearer wrong' } }], [403, { headers: { ...auth, origin: 'https://evil.example' } }],
    [429, { headers: auth, success: false }], [413, { headers: { ...auth, 'content-length': '99999999' } }],
    [400, { headers: auth, body: new Uint8Array(100) }], [405, { method: 'GET', headers: auth }]
  ]) {
    const { res, woken } = await call('/transcribe', options);
    assert.equal(res.status, status); assert.equal(woken, 0);
  }
  assert.equal((await call('/health', { method: 'GET' })).woken, 0);
  const plain = await call('/transcribe', { headers: auth, base: U.replace('https', 'http') });
  assert.equal(plain.res.status, 403); assert.equal(plain.woken, 0); assert.equal((await plain.res.json()).error, 'https_required');
});

test('whisper: only short 16 kHz mono 16-bit audio is accepted', () => {
  assert.equal(readWav(wav(MAX_SECONDS * 16000)).length, MAX_SECONDS * 32000);
  for (const bad of [wav(MAX_SECONDS * 16000 + 1), wav(10, { rate: 44100 }), wav(10, { channels: 2 }), wav(10, { bits: 8 }), wav(0)]) assert.throws(() => readWav(bad));
});

test('whisper: the live receipt is sealed and every recorded run finished', () => {
  const { sha256, ...doc } = JSON.parse(readFileSync(new URL('../public/whisper-do-2026-12-31.json', import.meta.url)));
  assert.equal(createHash('sha256').update(JSON.stringify(doc)).digest('hex'), sha256);
  assert.doesNotMatch(JSON.stringify(doc), /\/(Users|home|private)\/|Bearer/);
  assert.equal(doc.runs.length, doc.result.completed);
  for (const run of doc.runs) assert.ok(run.output && run.wasm_memory_mib === doc.result.wasm_memory_mib);
});

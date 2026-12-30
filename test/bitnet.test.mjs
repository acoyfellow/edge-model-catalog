import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { loadBitnetInstance, runNl2Cmd } from '../src/bitnet-core.mjs';

test('bitnet-wasm 31 KB 0-import engine runs nl2cmd_bitnet.bnw1 and outputs exact git reset --soft HEAD~1', async () => {
  const wasmBytes = readFileSync(new URL('../src/bitnet/transformer-relaxed.wasm', import.meta.url));
  const modelBytes = readFileSync(new URL('../public/models/nl2cmd_bitnet.bnw1', import.meta.url));
  const mod = await WebAssembly.compile(wasmBytes);
  const state = loadBitnetInstance(mod, modelBytes);
  assert.ok(state.backend === 'TL1' || state.backend === 'T2');
  assert.ok(state.peak_wasm_mem_mib < 5, 'expected <5 MiB Wasm RAM, got ' + state.peak_wasm_mem_mib);
  const out = runNl2Cmd(state, 'undo last git commit keep changes');
  assert.equal(out.command, 'git reset --soft HEAD~1');
});

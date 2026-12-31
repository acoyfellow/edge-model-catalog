import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { loadBitnetInstance, runNl2Cmd } from '../src/bitnet-core.mjs';

const read = (p) => readFileSync(new URL('../' + p, import.meta.url));
const RIGHT = {
  'undo last git commit keep changes': 'git reset --soft HEAD~1',
  'kill process on port 3000': 'lsof -ti :3000 | xargs kill -9',
  'show last 10 git commits': 'git log -n 10 --oneline',
  'search for TODO in markdown files': "rg -n 'TODO' -g '*.md' ."
};

test('every example button on the homepage gives the right command', async () => {
  const shown = [...read('public/index.html').toString().matchAll(/data-q="([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual(shown, Object.keys(RIGHT));
  const model = loadBitnetInstance(await WebAssembly.compile(read('src/bitnet/transformer-relaxed.wasm')), read('public/models/nl2cmd_bitnet.bnw1'));
  for (const q of shown) assert.equal(runNl2Cmd(model, q).command, RIGHT[q], q);
});

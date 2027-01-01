import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';

const read = (p) => fs.readFileSync(new URL('../' + p, import.meta.url), 'utf8');

// The publisher edits these files by looking for fixed text. If a wording change removes it, publishing stops.
test('the text publish-receipt.mjs looks for is still on the site', () => {
  const script = read('scripts/publish-receipt.mjs');
  const { sha256, source } = JSON.parse(read('public/bitnet-wasm-bench.json'));
  const line = read('public/llms.txt').split('\n').find((l) => l.startsWith('- bitnet-wasm (pure-Rust'));
  const marker = script.match(/includes\('(; live [^']+)'\)/)[1];
  assert.ok(line.includes(marker), 'llms.txt marker');
  assert.ok(line.includes(sha256), 'llms.txt seal');
  assert.ok(line.includes(source.commit), 'llms.txt commit');
  assert.ok(line.includes(source.wasm_bytes.toLocaleString('en-US') + ' B'), 'llms.txt Wasm size');
  const html = read('public/index.html');
  assert.ok(html.includes('(Hunter Cycle'), 'Hunter rows');
  assert.ok(html.includes('acoyfellow/bitnet-wasm (' + source.commit + ')'), 'index.html commit');
});

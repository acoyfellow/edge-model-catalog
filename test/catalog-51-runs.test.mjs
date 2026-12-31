import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const read = (p) => readFileSync(new URL('../public/' + p, import.meta.url), 'utf8');
const doc = JSON.parse(read('catalog-51-runs-2026-12-31.json'));
const box = { window: {} };
vm.runInNewContext(read('data.js'), box);

test('the 51-model receipt is sealed and covers every catalog row', () => {
  const { sha256, ...body } = doc;
  assert.equal(createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256);
  assert.doesNotMatch(JSON.stringify(doc), /\/(Users|home|root|private)\//);
  assert.deepEqual(doc.models.map((m) => m.name), [...box.window.CATALOG].map((m) => m.name));
  assert.equal(doc.summary.ran, doc.models.filter((m) => m.ran).length);
});

test('a model only counts as run when it has non-empty answers and a hashed file', () => {
  for (const m of doc.models.filter((x) => x.ran)) {
    assert.ok(m.tok_s > 0, m.name);
    if (m.answers_receipt) continue;
    assert.ok(m.answers.filter((a) => (a.output || '').trim()).length >= 3, m.name);
    assert.match(m.file.sha256, /^[0-9a-f]{64}$/, m.name);
  }
});

test('the table data matches the receipt', () => {
  for (const m of doc.models) {
    const r = box.window.RAN[m.name];
    if (!m.ran) { assert.equal(r, null, m.name); continue; }
    assert.equal(r[0], m.hardware); assert.equal(r[1], m.tok_s);
    assert.equal(r[2], m.on_cloudflare?.where === 'deployed Durable Objects' ? 1 : 0, m.name);
  }
});

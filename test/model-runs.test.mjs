import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

const read = (p) => readFileSync(new URL('../public/' + p, import.meta.url), 'utf8');
const docs = ['model-runs-2026-12-30.json', 'model-runs-gpu-2026-12-31.json'].map((f) => JSON.parse(read(f)));
const ran = docs.flatMap((d) => d.runs).filter((r) => r.status === 'ran');
const added = JSON.parse(read('catalog-additions-2026-12-30.json'));

test('model-run receipts are sealed and only claim runs that have checked answers', () => {
  for (const doc of docs) {
    const { sha256, ...body } = doc;
    assert.equal(createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256);
    assert.doesNotMatch(JSON.stringify(doc), /\/(Users|home|root)\//);
    for (const r of doc.runs) if (r.status !== 'ran') { assert.deepEqual(r.answers, []); assert.equal(r.generate_tok_s, null); }
  }
  for (const r of ran) {
    assert.ok(r.generate_tok_s > 0 && r.answers.length >= 2, r.id);
    assert.ok(r.answers.every((a) => a.answer && a.check !== 'FAILED'), r.id);
    assert.equal(r.answers[0].answer.trim(), '42', r.id);
  }
});

test('every added model has really run, and the page shows each measured speed', () => {
  for (const e of added.entries) assert.ok(ran.some((r) => r.id === e.id), e.id);
  const page = read('index.html'), t = page.slice(page.indexOf('id="recently-sized"')).split('</table>')[0];
  for (const r of ran) assert.ok(t.includes((r.generate_tok_s < 1 ? r.generate_tok_s : r.generate_tok_s.toFixed(1)) + ' tok/s'), r.id);
  assert.doesNotMatch(t, /Not run yet/);
});

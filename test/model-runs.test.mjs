import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

const read = (p) => readFileSync(new URL('../public/' + p, import.meta.url), 'utf8');
const doc = JSON.parse(read('model-runs-2026-12-30.json'));
const added = JSON.parse(read('catalog-additions-2026-12-30.json'));

test('model-runs is sealed, covers every added model, and only claims runs that have checked answers', () => {
  const { sha256, ...body } = doc;
  assert.equal(createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256);
  assert.doesNotMatch(JSON.stringify(doc), /\/(Users|home)\//);
  for (const e of added.entries) assert.ok(doc.runs.some((r) => r.id === e.id), e.id);
  for (const r of doc.runs) {
    if (r.status === 'not run') { assert.deepEqual(r.answers, []); assert.equal(r.generate_tok_s, null); continue; }
    assert.ok(r.generate_tok_s > 0 && r.answers.length >= 2, r.id);
    assert.ok(r.answers.every((a) => a.answer && a.check !== 'FAILED'), r.id);
    assert.equal(r.answers[0].answer.trim(), '42', r.id);
  }
});

test('the page shows the measured speeds and says which model has not run', () => {
  const page = read('index.html'), t = page.slice(page.indexOf('id="recently-sized"')).split('</table>')[0];
  for (const r of doc.runs.filter((x) => x.status === 'ran')) assert.ok(t.includes((r.generate_tok_s < 1 ? r.generate_tok_s : r.generate_tok_s.toFixed(1)) + ' tok/s'), r.file);
  const q = t.split('<tr>').find((x) => x.includes('Qwen4-35B'));
  assert.ok(q.includes('Not run yet') && !q.includes('tok/s'));
});

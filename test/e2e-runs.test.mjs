import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

const read = (p) => readFileSync(new URL('../public/' + p, import.meta.url), 'utf8');

test('complete-model runs are sealed, have new-input answers, and the page states their limits', () => {
  const { sha256, ...doc } = JSON.parse(read('e2e-runs-2026-12-31.json'));
  assert.equal(createHash('sha256').update(JSON.stringify(doc)).digest('hex'), sha256);
  assert.doesNotMatch(JSON.stringify(doc), /\/(Users|home|private)\//);
  assert.equal(doc.runs.length, 3);
  const page = read('index.html');
  const part = page.slice(page.indexOf('id="e2e-runs"')).split('</table>')[0];
  for (const r of doc.runs) {
    assert.ok(r.same_output_as_builder && r.catalog.some((c) => c.check && c.output), r.id);
    assert.ok(part.includes(r.hf_repo), r.id);
  }
  assert.match(part, /not deployed to Cloudflare yet/);
  assert.match(part, /builder-reported/);
  assert.match(part, /independent check is still pending/);
  assert.match(doc.verification.project_check, /pending/);
  assert.match(part, /a fit in one Durable Object is not proven/);
});

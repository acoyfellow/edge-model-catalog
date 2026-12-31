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
  assert.doesNotMatch(part + doc.verification.project_check, /pending/);
  assert.match(part, /None of the three has been shown to fit in one Durable Object/);
  assert.match(part, /probably too big for one Durable Object/);
  assert.equal(doc.verification.project_check_detail.smolvlm.fits_128mib_do, false);
});

test('browser run is sealed, shows every measured speed, and says it is not hosted', () => {
  const { sha256, ...doc } = JSON.parse(read('browser-run-2026-12-31.json'));
  assert.equal(createHash('sha256').update(JSON.stringify(doc)).digest('hex'), sha256);
  assert.doesNotMatch(JSON.stringify(doc), /\/(Users|home|private)\//);
  assert.equal(doc.durable_objects_used + doc.workers_used, 0);
  assert.equal(doc.layers_run, doc.layers_total);
  for (const r of doc.catalog.runs) {
    assert.equal(r.checks_passed, r.checks_total);
    assert.equal(r.weights_requests_while_offline, 0);
    assert.ok(r.output);
  }
  const page = read('index.html');
  const part = page.slice(page.indexOf('id="browser-run"'), page.indexOf('id="bn-form"'));
  assert.match(part, /it is not hosted/);
  assert.match(part, /10\.2–12\.0 in earlier runs/);
  assert.match(part, /6\.8–7\.6 tok\/s/);
  assert.match(part, /all 20 prompts and 6,467 lines/);
  assert.ok(read('llms.txt').includes('browser-run-2026-12-31.json'));
});

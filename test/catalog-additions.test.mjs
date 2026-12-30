import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

const read = (p) => readFileSync(new URL('../public/' + p, import.meta.url), 'utf8');
const doc = JSON.parse(read('catalog-additions-2026-12-30.json'));
const sized = doc.entries.filter((e) => e.file_bytes !== null);
const CAP = 100 * 1024 * 1024;
const sum = (a) => a.reduce((x, y) => x + y, 0);
const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, msg + ': ' + a + ' vs ' + b);
const n = (v) => v.toLocaleString('en-US');

// A table over the cap splits by rows; the first piece also carries extra_bytes.
function shards({ bytes, row_bytes, extra_bytes }) {
  const left = bytes / row_bytes - Math.floor((CAP - extra_bytes) / row_bytes);
  return 1 + Math.max(0, Math.ceil(left / Math.floor(CAP / row_bytes)));
}
// Whole layers, in order, until the next one would pass the cap.
function layerBins(layers) {
  let bins = 0, used = Infinity;
  for (const b of layers) { assert.ok(b <= CAP); if (used + b > CAP) { bins++; used = 0; } used += b; }
  return bins;
}
// Expected number of bins touched when k of total experts are drawn at random.
function binsTouched(total, k, bins) {
  let hit = 0;
  for (let i = 0; i < bins; i++) {
    const size = Math.floor(total / bins) + (i < total % bins ? 1 : 0);
    let miss = 1;
    for (let j = 0; j < k; j++) miss *= (total - size - j) / (total - j);
    hit += 1 - miss;
  }
  return hit;
}

const recompute = {
  layers(e) {
    const { embedding, layer_bytes, head } = e.packing;
    assert.equal(embedding.bytes + embedding.extra_bytes + sum(layer_bytes) + (head ? head.bytes + head.extra_bytes : 0), e.tensor_bytes, e.id);
    const emb = shards(embedding), mid = layerBins(layer_bytes);
    return { dos: emb + mid + (head ? shards(head) : 0), hops: 1 + mid + (head ? shards(head) : emb) };
  },
  experts(e) {
    const p = e.packing, bins = (g) => Math.ceil(p.experts_per_layer / Math.floor(CAP / g.bytes_per_expert));
    assert.equal(sum(p.expert_layers.map((g) => g.count * g.bytes_per_expert * p.experts_per_layer)) + p.non_expert_bytes, e.tensor_bytes, e.id);
    assert.equal(sum(p.expert_layers.map((g) => g.count * bins(g))), p.expert_dos);
    assert.equal(Math.ceil(p.non_expert_bytes / CAP), p.non_expert_dos);
    const expertHops = sum(p.expert_layers.filter((g) => !g.skipped_in_plain_decode).map((g) => g.count * binsTouched(p.experts_per_layer, p.experts_used, bins(g))));
    near(expertHops, p.expert_hops_expected, 0.006, e.id + ' expert hops');
    return { dos: p.expert_dos + p.non_expert_dos, hops: sum(Object.values(p.fixed_hops)) + expertHops };
  },
  loop(e) {
    const { groups, loop } = e.packing, loads = groups.flatMap((g) => g.do_bytes);
    assert.equal(sum(loads), e.tensor_bytes, e.id);
    assert.ok(loads.every((b) => b > 0 && b <= CAP));
    const passes = (g) => { if (g === 'vision') return 0; const l = /^L(\d+)$/.exec(g); return l && +l[1] >= loop.first_layer && +l[1] <= loop.last_layer ? loop.passes : 1; };
    return { dos: loads.length, hops: sum(groups.map((g) => g.do_bytes.length * passes(g.group))) };
  }
};

test('catalog-additions SHA-256 matches and has no local paths', () => {
  const { sha256, ...body } = doc;
  assert.equal(createHash('sha256').update(JSON.stringify(body)).digest('hex'), sha256);
  assert.doesNotMatch(JSON.stringify(doc), /\/(Users|home)\//);
  assert.equal(doc.do_cap_bytes, CAP);
  assert.deepEqual(doc.totals, { entries: doc.entries.length, sized: sized.length, not_sized: doc.entries.length - sized.length, comparison_notes: doc.entries.filter((e) => e.comparison_note).length });
});

test('catalog-additions totals, DO counts and hops recompute from the entry data', () => {
  assert.equal(sized.length, 4);
  for (const e of [...sized, ...sized.map((x) => x.comparison_note).filter(Boolean)]) {
    const id = e.id ?? e.model;
    assert.equal(sum(e.tensors_by_type.map((t) => t.bytes)), e.tensor_bytes, id);
    assert.equal(sum(e.tensors_by_type.map((t) => t.tensors)), e.tensor_count, id);
    assert.equal(e.header_bytes + e.tensor_bytes, e.file_bytes, id);
    near(e.file_bytes / 1048576, e.file_mib, 0.0051, id + ' MiB');
  }
  for (const e of sized) {
    const got = recompute[e.packing.kind](e);
    assert.equal(got.dos, e.durable_objects, e.id);
    near(got.hops, e.hops_per_token, 0.01, e.id + ' hops');
  }
});

test('the BitNet llama.cpp check publishes no sizes or speeds', () => {
  const e = doc.entries.find((x) => x.id === 'bitnet-2b-llamacpp');
  for (const k of ['file_bytes', 'file_mib', 'tensor_count', 'durable_objects', 'hops_per_token', 'license', 'downloads_last_30_days']) assert.equal(e[k], null, k);
  assert.deepEqual(e.runs, []);
  assert.ok(Object.values(e.medians).every((v) => v === null));
});

test('page and llms.txt publish the catalog-additions numbers unchanged', () => {
  const page = read('index.html'), at = page.indexOf('id="recently-sized"');
  assert.ok(at > page.indexOf('id="rows"') && at < page.indexOf('<section id="pair"'));
  const rows = page.slice(at).split('</table>')[0].match(/<tr><td>.*<\/tr>/g);
  const text = read('llms.txt').split('## Recently sized')[1].split('\n## ')[0];
  const lines = text.trim().split('\n').slice(2);
  assert.ok(text.includes(doc.sha256));
  assert.equal(rows.length, doc.entries.length); assert.equal(lines.length, doc.entries.length);
  doc.entries.forEach((e, i) => {
    const want = [e.model, e.url, e.type, e.missing_short];
    if (e.file_bytes) want.push(n(Math.round(e.file_mib)) + ' MiB');
    if (e.comparison_note) want.push(n(Math.round(e.comparison_note.file_mib)) + ' MiB', e.comparison_note.durable_objects + '-DO, ' + e.comparison_note.hops_per_token + '-hop');
    for (const w of want) { assert.ok(rows[i].includes(w), e.id + ' page: ' + w); assert.ok(lines[i].includes(w), e.id + ' llms: ' + w); }
    assert.ok(rows[i].toLowerCase().includes('<td>' + e.verdict + '</td>'), e.id); assert.ok(lines[i].includes('Verdict: ' + e.verdict), e.id);
    assert.ok(rows[i].includes('<td>' + (e.durable_objects ?? 'Not measured') + '</td>'), e.id);
    if (e.durable_objects) assert.ok(lines[i].includes(e.durable_objects + ' DOs at 100 MiB, ' + e.hops_per_token + ' hops'), e.id);
  });
});

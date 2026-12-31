// Turns the output of bitnet-wasm's track-b/do-shard/pack_whisper_range.mjs into assets for this Worker.
//   node do/whisper/prepare.mjs <folder holding whisper_weights.bin, whisper_vocab.json, whisper_manifest.json>
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join } from 'node:path';

const from = process.argv[2], here = import.meta.dirname, assets = join(here, 'assets');
const m = JSON.parse(readFileSync(join(from, 'whisper_manifest.json')));
const blob = readFileSync(join(from, 'whisper_weights.bin'));
const sha = createHash('sha256').update(blob).digest('hex');
if (sha !== m.blob_sha256) throw new Error('weights do not match the manifest');
mkdirSync(assets, { recursive: true });
const PART = 20 * 1024 * 1024, parts = [];
for (let o = 0; o < blob.length; o += PART) {
  const name = `weights-${parts.length}.bin`;
  writeFileSync(join(assets, name), blob.subarray(o, o + PART));
  parts.push(name);
}
writeFileSync(join(assets, 'vocab.json'), readFileSync(join(from, 'whisper_vocab.json')));
writeFileSync(join(here, 'manifest.json'), JSON.stringify({
  source: m.source, source_sha256: m.source_sha256, blob_bytes: blob.length, blob_sha256: sha, blob_fnv1a: m.blob_fnv1a, parts
}, null, 2) + '\n');
console.log(parts.length, 'parts', blob.length, 'bytes', sha);

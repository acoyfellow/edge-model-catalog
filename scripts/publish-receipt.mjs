// Adds one checked bitnet-wasm receipt to the catalog. Edits files only: it never commits or deploys.
// Usage: node scripts/publish-receipt.mjs entry.json path/to/bitnet-wasm-clone
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const [entryPath, clone] = process.argv.slice(2);
if (!entryPath || !clone) throw new Error('usage: publish-receipt.mjs entry.json path/to/bitnet-wasm-clone');
const root = fileURLToPath(new URL('..', import.meta.url));
const file = (p) => path.join(root, p);
const sha = (b) => crypto.createHash('sha256').update(b).digest('hex');
const need = (ok, msg) => { if (!ok) throw new Error('REFUSED: ' + msg); };
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

const { row, summary, ...entry } = JSON.parse(fs.readFileSync(entryPath, 'utf8'));
for (const k of ['id', 'model', 'hf_repo', 'quant', 'runtime', 'scope_limit', 'built_by', 'checked_by', 'numbers_from', 'source_commit', 'source_file', 'receipt_sha256', 'wasm_path', 'receipt_wasm_sha256']) need(typeof entry[k] === 'string' && entry[k].trim(), 'missing ' + k);
need(/^hf-hunter-cycle\d+-/.test(entry.id), 'id must look like hf-hunter-cycle3-slug');
need(Array.isArray(entry.omitted_tensors), 'omitted_tensors must be a list, empty only if nothing was left out');
need(typeof entry.end_to_end_generation === 'boolean', 'end_to_end_generation must be true or false');
need(Number.isInteger(entry.fix_rounds) && entry.fix_rounds <= 2, 'fix_rounds must be 0, 1 or 2');
need(typeof summary === 'string' && summary.trim(), 'missing summary');
for (const k of ['name', 'label', 'runtime', 'quant', 'memory', 'startup', 'speed', 'parity']) need(row && typeof row[k] === 'string' && row[k].trim(), 'missing row.' + k);
const words = [summary, ...Object.values(row)].join(' ');
need(!/infinite/i.test(words), 'do not claim infinite anything');
need(!entry.omitted_tensors.length || !/full (layer|model)|ms\/(L|layer)\b/i.test(words), 'tensors were left out, so do not describe a full layer or model');

const head = execFileSync('git', ['-C', clone, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
need(/^[0-9a-f]{7,40}$/.test(entry.source_commit) && head.startsWith(entry.source_commit), 'clone HEAD is ' + head + ', not source_commit');
need(sha(fs.readFileSync(path.join(clone, entry.source_file))) === entry.receipt_sha256, 'receipt SHA-256 does not match the clone');
const wasm = fs.readFileSync(path.join(clone, entry.wasm_path));
need(sha(wasm) === entry.receipt_wasm_sha256, 'Wasm SHA-256 does not match the clone');
need(WebAssembly.Module.imports(new WebAssembly.Module(wasm)).length === 0, 'Wasm has imports');
need(!/\/Users\/|\/home\//.test(JSON.stringify({ entry, row, summary })), 'host path in entry');

const { sha256: oldSha, ...doc } = JSON.parse(fs.readFileSync(file('public/bitnet-wasm-bench.json'), 'utf8'));
need(sha(JSON.stringify(doc)) === oldSha, 'current bench JSON seal is broken');
need(!doc.track_b_transformers.some((r) => r.id === entry.id), entry.id + ' is already published');
const oldCommit = doc.source.commit;
const oldBytes = doc.source.wasm_bytes.toLocaleString('en-US') + ' B';
const commit = head.slice(0, 7);
if (entry.wasm_path === doc.source.wasm_path) Object.assign(doc.source, { wasm_bytes: wasm.length, wasm_sha256: entry.receipt_wasm_sha256 });
doc.source.commit = commit;
doc.track_b_transformers.unshift(entry);
const newSha = sha(JSON.stringify(doc));

let html = fs.readFileSync(file('public/index.html'), 'utf8');
const mark = html.indexOf('(Hunter Cycle');
need(mark > 0, 'cannot find the Hunter rows in index.html');
const at = html.lastIndexOf('<tr', mark);
const link = '<a class="link" href="https://huggingface.co/' + esc(entry.hf_repo) + '">' + esc(row.name) + '</a>';
const cells = [link + ' <span class="sub">(' + esc(row.label) + ')</span>', esc(row.runtime), esc(row.quant), esc(row.memory), esc(row.startup), '<strong>' + esc(row.speed) + '</strong>', esc(row.parity)];
need(/^Hunter Cycle \d+/.test(row.label), 'row.label must start with "Hunter Cycle N"');
html = html.slice(0, at) + '<tr>' + cells.map((c) => '<td>' + c + '</td>').join('') + '</tr>\n        ' + html.slice(at);
need(html.includes('acoyfellow/bitnet-wasm (' + oldCommit + ')'), 'cannot find the source commit in index.html');
html = html.replace('acoyfellow/bitnet-wasm (' + oldCommit + ')', () => 'acoyfellow/bitnet-wasm (' + commit + ')');

const lines = fs.readFileSync(file('public/llms.txt'), 'utf8').split('\n');
const n = lines.findIndex((l) => l.startsWith('- bitnet-wasm (pure-Rust'));
need(n >= 0 && lines[n].includes(oldSha) && lines[n].includes('; live demo of a separate'), 'cannot find the bitnet-wasm line in llms.txt');
lines[n] = lines[n].replace(oldSha, newSha).replace(oldCommit, commit).replace(oldBytes, doc.source.wasm_bytes.toLocaleString('en-US') + ' B').replace('; live demo of a separate', () => '; ' + summary.trim().replace(/\.$/, '') + '; live demo of a separate');

fs.writeFileSync(file('public/bitnet-wasm-bench.json'), JSON.stringify({ ...doc, sha256: newSha }, null, 2) + '\n');
fs.writeFileSync(file('public/index.html'), html);
fs.writeFileSync(file('public/llms.txt'), lines.join('\n'));
console.log(JSON.stringify({ ok: true, sha256: newSha, entries: doc.track_b_transformers.length, commit }));

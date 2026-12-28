// Downloads the pinned inputs, checks their SHA-256, and cuts the GGUF into the shards lobe's manifest describes.
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream, existsSync, mkdirSync, openSync, readFileSync, readSync, renameSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';

export const CACHE = process.env.LOBE_PAGER_CACHE || join(homedir(), '.cache/lobe-pager');
const LOBE = 'https://raw.githubusercontent.com/acoyfellow/lobe/f7827611b15a1b0f1f0511b353a21ab6f44e1eb5/src/';
export const INPUTS = {
  'LFM2-1.2B-Q4_K_M.gguf': ['https://huggingface.co/LiquidAI/LFM2-1.2B-GGUF/resolve/5399e76c648f4eb8c053feb1ab747277dea5bf8b/LFM2-1.2B-Q4_K_M.gguf', '55175400e3f509a9616227afeffd58d87e80b9f628a5d3d54ada884d85221fed'],
  'lfm2.wasm': [`${LOBE}lfm2.wasm`, 'd3000ae46bd55caeb913ead533b881a331f71b05641f29129efbed94de069a6f'],
  'manifest.json': [`${LOBE}lfm2_manifest.json`, 'f640bd28b8f3ae8c0e37a72239829231f16db06b0036d8a471a2606934e54b58'],
  'lobe.mjs': [`${LOBE}lobe.mjs`, '3e681a9c496e7177b719b6d14bd8a037a254937357ade2e13a1c16cc852b9a03'],
  'tokenizers.mjs': [`${LOBE}tokenizers.mjs`, '32680fc4f1e5f3309b592448fe5fe1428ab17da4a4b9e11630f53c3f8b4d4d47'],
  'strict-json.lobe': ['https://lobe.customer0.dev/v1/lobe/download?id=strict-json', '5ab3b63768348e3f6ba3c61debef571d42deafe20b149766622858bf1a75884d']
};

export async function sha256File(path) {
  const h = createHash('sha256');
  for await (const c of createReadStream(path, { highWaterMark: 1 << 22 })) h.update(c);
  return h.digest('hex');
}

export async function fetchInputs() {
  mkdirSync(CACHE, { recursive: true });
  for (const [name, [url, want]] of Object.entries(INPUTS)) {
    const path = join(CACHE, name);
    if (!existsSync(path)) {
      console.error(`fetching ${name}`);
      const res = await fetch(url);
      if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
      await pipeline(Readable.fromWeb(res.body), createWriteStream(`${path}.part`));
      renameSync(`${path}.part`, path);
    }
    const got = await sha256File(path);
    if (got !== want) throw new Error(`${name}: sha256 ${got}, expected ${want}`);
  }
}

// GGUF v3: header, key/values, tensor table, then aligned data.
function readGguf(path) {
  const fd = openSync(path, 'r'), head = Buffer.alloc(32 << 20);
  readSync(fd, head, 0, head.length, 0);
  let o = 8;
  const u32 = () => { o += 4; return head.readUInt32LE(o - 4); }, u64 = () => { o += 8; return Number(head.readBigUInt64LE(o - 8)); };
  const str = () => { const n = u64(); o += n; return head.toString('utf8', o - n, o); };
  const SIZE = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
  const val = (t) => {
    if (t === 8) return str();
    if (t === 9) { const e = u32(), n = u64(); return Array.from({ length: n }, () => val(e)); }
    const at = o; o += SIZE[t];
    return t === 4 ? head.readUInt32LE(at) : t === 5 ? head.readInt32LE(at) : t === 6 ? head.readFloatLE(at) : t === 7 ? !!head[at] : null;
  };
  const tensors = u64(), kvs = u64(), kv = {}, table = {};
  for (let i = 0; i < kvs; i++) { const k = str(); kv[k] = val(u32()); }
  for (let i = 0; i < tensors; i++) { const n = str(), dims = Array.from({ length: u32() }, u64), type = u32(); table[n] = { dims, type, offset: u64() }; }
  const align = kv['general.alignment'] || 32, data = Math.ceil(o / align) * align;
  return { kv, table, read: (offset, bytes) => { const b = Buffer.alloc(bytes); if (readSync(fd, b, 0, bytes, data + offset) !== bytes) throw new Error('short GGUF read'); return b; } };
}

export function loadModel() {
  const file = (n) => readFileSync(join(CACHE, n));
  const manifest = JSON.parse(file('manifest.json')), g = readGguf(join(CACHE, 'LFM2-1.2B-Q4_K_M.gguf'));
  const take = (name, want) => {
    const t = g.table[name];
    if (!t || t.type !== want.type || String(t.dims) !== String(want.dims)) throw new Error(`GGUF tensor ${name} does not match the manifest`);
    return g.read(t.offset, want.bytes);
  };
  const pick = (...names) => names.find((n) => g.table[n]);
  const trunks = Object.values(manifest.trunks).map((m) => () => {
    const b = Buffer.alloc(m.total_bytes);
    for (const [n, t] of Object.entries(m.tensors)) take(`blk.${m.layer}.${n}`, t).copy(b, t.off);
    if (m.has_output_norm) take(pick('output_norm.weight', 'token_embd_norm.weight'), m.output_norm).copy(b, m.output_norm.off);
    return b;
  });
  const heads = Object.values(manifest.heads).map((m) => () => {
    const t = g.table['token_embd.weight'];
    if (t.type !== m.type || t.dims[0] !== m.cols) throw new Error('token_embd does not match the manifest');
    return g.read(t.offset + m.row_start * m.row_bytes, m.total_bytes);
  });
  const types = g.kv['tokenizer.ggml.token_type'], tokens = g.kv['tokenizer.ggml.tokens'];
  const tokenizer = {
    tokens, merges: g.kv['tokenizer.ggml.merges'], bos_id: g.kv['tokenizer.ggml.bos_token_id'], eos_id: g.kv['tokenizer.ggml.eos_token_id'],
    special: tokens.map((content, id) => ({ content, id })).filter((t) => types[t.id] === 3)
  };
  return { manifest, shards: [...trunks, ...heads], tokenizer, wasm: file('lfm2.wasm'), lobe: file('strict-json.lobe') };
}

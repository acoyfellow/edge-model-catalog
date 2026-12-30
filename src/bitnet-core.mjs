const VOCAB = [
  '\n',' ','!','"','#','$','%','&',"'",'(',')','*','+',',','-','.','/',
  '0','1','2','3','4','5','6','7','8','9',':',';','<','=','>','?','@',
  'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q',
  'R','S','T','U','V','W','X','Y','Z','[','\\',']','^','_','`',
  'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q',
  'r','s','t','u','v','w','x','y','z','{','|','}','~',
];
const CHAR_TO_ID = new Map(VOCAB.map((ch, i) => [ch, i]));
export const WASM_BYTES = 35132;

let cached = null;

function probeBackend(mod) {
  const inst = new WebAssembly.Instance(mod, {});
  const ep = inst.exports;
  ep.reset_heap();
  const M = 640, K = 256;
  const wT2 = ep.alloc(M * Math.ceil(K / 64) * 16);
  const wTL1 = ep.alloc(Math.ceil(M / 16) * Math.ceil(K / 16) * 64);
  const x = ep.alloc(K + 64), y = ep.alloc(M * 4), s = ep.alloc(Math.ceil(K / 16) * 256);
  const time = (b, w) => {
    for (let i = 0; i < 4; i++) ep.bench_matvec(b, w, x, y, M, K, s);
    const t0 = performance.now();
    for (let i = 0; i < 40; i++) ep.bench_matvec(b, w, x, y, M, K, s);
    return performance.now() - t0;
  };
  const msT2 = time(0, wT2);
  const msTL1 = time(1, wTL1);
  // On Cloudflare Workers, performance.now() does not advance during sync CPU (Spectre mitigation).
  // When the clock is frozen (msTL1 === msT2), default to TL1 (faster on x86_64 EPYC edge CPUs).
  return msTL1 <= msT2 ? 1 : 0;
}

export function loadBitnetInstance(mod, binBytes) {
  const t0 = performance.now();
  const bin = binBytes instanceof Uint8Array ? binBytes : new Uint8Array(binBytes);
  const dv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
  const backend = probeBackend(mod);

  const inst = new WebAssembly.Instance(mod, {});
  const e = inst.exports;
  e.reset_heap();

  const vocab = dv.getUint32(4, true);
  const d_model = dv.getUint32(8, true);
  const n_layers = dv.getUint32(12, true);
  const n_heads = dv.getUint32(16, true);
  const d_ff = dv.getUint32(20, true);
  const max_seq = dv.getUint32(24, true);
  let off = 28;

  const copyF32 = (n) => {
    const p = e.alloc(n * 4);
    new Uint8Array(e.memory.buffer, p, n * 4).set(bin.subarray(off, off + n * 4));
    off += n * 4;
    return p;
  };
  const tokEmb = copyF32(vocab * d_model);
  const finalNorm = copyF32(d_model);
  e.init_model(vocab, d_model, n_layers, n_heads, n_heads, d_ff, max_seq, 1e-5, 10000.0, 0, 0, 0, backend, tokEmb, finalNorm);

  const tmpLin = e.alloc((d_model * d_ff) / 4);
  const loadBL = (m, k) => {
    const scale = dv.getFloat32(off, true);
    off += 4;
    const lb = (m * k) / 4;
    new Uint8Array(e.memory.buffer, tmpLin, lb).set(bin.subarray(off, off + lb));
    off += lb;
    const db = backend === 1 ? Math.ceil(m / 16) * Math.ceil(k / 16) * 64 : m * Math.ceil(k / 64) * 16;
    const dst = e.alloc(db);
    if (backend === 1) e.repack_lin2_to_tl1(tmpLin, dst, m, k);
    else e.repack_lin2_to_t2(tmpLin, dst, m, k);
    return [dst, scale];
  };

  for (let l = 0; l < n_layers; l++) {
    const an = copyF32(d_model), asn = copyF32(d_model), fn = copyF32(d_model), fsn = copyF32(d_ff);
    const [wq, sq] = loadBL(d_model, d_model), [wk, sk] = loadBL(d_model, d_model);
    const [wv, sv] = loadBL(d_model, d_model), [wo, so] = loadBL(d_model, d_model);
    const [wg, sg] = loadBL(d_ff, d_model), [wu, su] = loadBL(d_ff, d_model), [wd, sd] = loadBL(d_model, d_ff);
    e.set_layer(l, an, asn, fn, fsn, wq, sq, wk, sk, wv, sv, wo, so, wg, sg, wu, su, wd, sd);
  }

  return {
    exports: e,
    max_seq,
    backend: backend === 1 ? 'TL1' : 'T2',
    load_ms: +(performance.now() - t0).toFixed(2),
    peak_wasm_heap_mib: +(e.heap_used() / 1048576).toFixed(2),
    peak_wasm_mem_mib: +(e.memory.buffer.byteLength / 1048576).toFixed(2),
  };
}

export function runNl2Cmd(state, query, maxTokens = 64) {
  const clean = String(query || '').trim().slice(0, 140);
  const prompt = `Q: ${clean}\nA: `;
  const ids = [];
  for (const ch of prompt) {
    const id = CHAR_TO_ID.get(ch);
    if (id !== undefined) ids.push(id);
  }
  const e = state.exports;
  const limit = Math.min(maxTokens, Math.max(8, state.max_seq - ids.length - 1));
  const t0 = performance.now();
  let pos = 0;
  for (let i = 0; i < ids.length - 1; i++) e.forward_step(ids[i], pos++, 0);
  e.forward_step(ids[ids.length - 1], pos++, 1);

  const out = [];
  let next = e.sample_argmax();
  for (let g = 0; g < limit; g++) {
    const ch = VOCAB[next] ?? '';
    if (ch === '\n') break;
    out.push(ch);
    if (g + 1 < limit) {
      e.forward_step(next, pos++, 1);
      next = e.sample_argmax();
    }
  }
  const rawMs = performance.now() - t0;
  const totalToks = ids.length + out.length;
  return {
    query: clean,
    command: out.join('').trim(),
    prompt_tokens: ids.length,
    output_tokens: out.length,
    infer_ms: rawMs > 0 ? +rawMs.toFixed(2) : null,
    tok_per_s: rawMs > 0 ? +((totalToks / rawMs) * 1000).toFixed(1) : null,
  };
}


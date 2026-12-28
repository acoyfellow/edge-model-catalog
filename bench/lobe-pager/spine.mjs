// LFM2-1.2B on the lobe repo's 0-import lfm2.wasm kernel, run two ways:
//   Stage         weights resident, one token at a time: the same op order as lobe's src/spine_lfm2.mjs
//   StreamedSpine weights staged from SQLite through one fixed scratchpad, whole prompt per tensor
// The two share kernels but not op order or loading code, which is what makes comparing their logits useful.

export const H = 2048, FF = 8192, N_HEADS = 32, N_KV = 8, HDIM = 64, EPS = 1e-5, FREQ_BASE = 1e6;
const KV = N_KV * HDIM, SCALE = 1 / Math.sqrt(HDIM), F32 = 0;

class Arena {
  constructor(wasm) {
    this.e = new WebAssembly.Instance(wasm, {}).exports;
    this.mem = this.e.memory;
    this.top = (this.e.__heap_base.value + 63) & ~63;
  }
  alloc(n) {
    const p = this.top;
    this.top = (this.top + n + 63) & ~63;
    const need = this.top - this.mem.buffer.byteLength;
    if (need > 0) this.mem.grow(Math.ceil(need / 65536));
    return p;
  }
  u8(p, n) { return new Uint8Array(this.mem.buffer, p, n); }
  f32(p, n) { return new Float32Array(this.mem.buffer, p, n); }
  get bytes() { return this.mem.buffer.byteLength; }
}

function attend(a, s, pos) {
  const { e } = a;
  e.attn_gqa_step(s.q, s.kvK, s.kvV, s.attn, pos, N_HEADS, N_KV, HDIM, SCALE, s.scores);
}

/* ---------- resident ---------- */
export class Stage {
  // `fill(dest)` writes the whole shard into dest.
  constructor(wasm, meta, ctxLen, fill) {
    const a = this.a = new Arena(wasm);
    this.meta = meta; this.ctxLen = ctxLen;
    this.base = a.alloc(meta.total_bytes);
    this.x = a.alloc(H * 4);
    if (meta.rows) this.logits = a.alloc(meta.rows * 4), this.summary = a.alloc(16);
    else {
      const s = this.s = {};
      if (meta.kind === 'attn') {
        s.kvK = a.alloc(ctxLen * KV * 4); s.kvV = a.alloc(ctxLen * KV * 4);
        s.q = a.alloc(H * 4); s.k = a.alloc(KV * 4); s.v = a.alloc(KV * 4); s.attn = a.alloc(H * 4); s.scores = a.alloc(ctxLen * 4);
      } else { s.conv = a.alloc(2 * H * 4); s.bcx = a.alloc(3 * H * 4); s.gated = a.alloc(H * 4); }
      s.xn = a.alloc(H * 4); s.out = a.alloc(H * 4); s.gate = a.alloc(FF * 4); s.up = a.alloc(FF * 4); s.act = a.alloc(FF * 4);
    }
    fill(a.u8(this.base, meta.total_bytes));
  }
  reset() { if (this.s?.conv) this.a.f32(this.s.conv, 2 * H).fill(0); }

  // x: Float32Array of P*H activations, updated in place.
  forward(x, pos0) {
    for (let p = 0; p * H < x.length; p++) {
      const row = x.subarray(p * H, (p + 1) * H);
      this.a.f32(this.x, H).set(row);
      this.step(pos0 + p);
      row.set(this.a.f32(this.x, H));
    }
  }
  step(pos) {
    if (pos >= this.ctxLen) throw new Error('context full');
    const { a, s, x, meta } = this, { e } = a, T = meta.tensors;
    const mul = (n, from, to, rows, cols) => e.matmul_dispatch(T[n].type, this.base + T[n].off, from, to, rows, cols);
    const at = (n) => this.base + T[n].off;
    e.rmsnorm(x, at('attn_norm.weight'), s.xn, H, EPS);
    if (meta.kind === 'shortconv') {
      mul('shortconv.in_proj.weight', s.xn, s.bcx, 3 * H, H);
      e.shortconv_step(s.bcx, at('shortconv.conv.weight'), s.conv, s.gated, H);
      mul('shortconv.out_proj.weight', s.gated, s.out, H, H);
    } else {
      mul('attn_q.weight', s.xn, s.q, H, H);
      mul('attn_k.weight', s.xn, s.k, KV, H);
      mul('attn_v.weight', s.xn, s.v, KV, H);
      for (let h = 0; h < N_HEADS; h++) e.rmsnorm(s.q + h * HDIM * 4, at('attn_q_norm.weight'), s.q + h * HDIM * 4, HDIM, EPS);
      for (let h = 0; h < N_KV; h++) e.rmsnorm(s.k + h * HDIM * 4, at('attn_k_norm.weight'), s.k + h * HDIM * 4, HDIM, EPS);
      e.rope_neox(s.q, N_HEADS, HDIM, pos, FREQ_BASE);
      e.rope_neox(s.k, N_KV, HDIM, pos, FREQ_BASE);
      a.f32(s.kvK + pos * KV * 4, KV).set(a.f32(s.k, KV));
      a.f32(s.kvV + pos * KV * 4, KV).set(a.f32(s.v, KV));
      attend(a, s, pos);
      mul('attn_output.weight', s.attn, s.out, H, H);
    }
    e.vec_add(x, s.out, H);
    e.rmsnorm(x, at('ffn_norm.weight'), s.xn, H, EPS);
    mul('ffn_gate.weight', s.xn, s.gate, FF, H);
    mul('ffn_up.weight', s.xn, s.up, FF, H);
    e.swiglu(s.gate, s.up, s.act, FF);
    mul('ffn_down.weight', s.act, s.out, H, FF);
    e.vec_add(x, s.out, H);
    if (meta.has_output_norm) e.rmsnorm(x, this.base + meta.output_norm.off, x, H, EPS);
  }
  embed(id) {
    this.a.e.dequant_row_q6_k(this.base, id - this.meta.row_start, H, this.x);
    return this.a.f32(this.x, H).slice();
  }
  project(hidden) {
    this.a.f32(this.x, H).set(hidden);
    this.a.e.head_logits_summary_q6k(this.base, this.x, this.meta.rows, H, this.logits, this.summary);
    return this.a.f32(this.logits, this.meta.rows).slice();
  }
}

/* ---------- streamed ---------- */
export class StreamedSpine {
  // scratchBytes is the only weight memory. staging 'layer' loads a whole layer, 'slice' loads row slices of one tensor.
  constructor(wasm, manifest, store, { ctxLen, maxPrompt, scratchBytes, staging, yieldEvery, pause }) {
    const a = this.a = new Arena(wasm);
    Object.assign(this, { store, staging, scratchBytes, ctxLen, maxPrompt, yieldEvery, pause, units: 0, bytesRead: 0 });
    this.trunks = Object.values(manifest.trunks); this.heads = Object.values(manifest.heads);
    this.scratch = a.alloc(scratchBytes);
    this.small = a.alloc(64 * 1024);                          // f32 norm and conv weights of the current layer
    this.X = a.alloc(maxPrompt * H * 4); this.N = a.alloc(maxPrompt * H * 4);
    this.gate = a.alloc(maxPrompt * FF * 4); this.up = a.alloc(maxPrompt * FF * 4);
    this.act = a.alloc(FF * 4); this.out = a.alloc(H * 4); this.scores = a.alloc(ctxLen * 4);
    this.logits = a.alloc(65536 * 4); this.summary = a.alloc(16);
    this.state = this.trunks.map((t) => t.kind === 'attn' ? { kvK: a.alloc(ctxLen * KV * 4), kvV: a.alloc(ctxLen * KV * 4) } : { conv: a.alloc(2 * H * 4) });
    this.reset();
  }
  reset() { for (const s of this.state) if (s.conv) this.a.f32(s.conv, 2 * H).fill(0); }

  async page(layer, off, len, dest = this.scratch) {
    this.store.readRangeInto(layer, off, len, this.a.u8(dest, dest === this.scratch ? this.scratchBytes : len));
    this.bytesRead += len;
    if (dest === this.scratch && ++this.units % this.yieldEvery === 0) await this.pause();
  }
  async enter(layer) {
    const m = this.trunks[layer];
    this.at = {};
    if (this.staging === 'layer') {
      await this.page(layer, 0, m.total_bytes);
      for (const [n, t] of Object.entries(m.tensors)) this.at[n] = this.scratch + t.off;
      if (m.has_output_norm) this.at.output_norm = this.scratch + m.output_norm.off;
      return;
    }
    let p = this.small;
    const f32s = Object.entries(m.tensors).filter(([, t]) => t.type === F32);
    if (m.has_output_norm) f32s.push(['output_norm', m.output_norm]);
    for (const [n, t] of f32s) { await this.page(layer, t.off, t.bytes, p); this.at[n] = p; p += t.bytes; }
  }
  // Multiplies tensor `n` by P input rows. src(p) and dst(p) give Wasm pointers.
  async mul(layer, n, P, src, dst) {
    const t = this.trunks[layer].tensors[n], [cols, rows] = t.dims, { e } = this.a;
    if (this.at[n]) { for (let p = 0; p < P; p++) e.matmul_dispatch(t.type, this.at[n], src(p), dst(p), rows, cols); return; }
    const rowBytes = t.bytes / rows, step = Math.floor(this.scratchBytes / rowBytes);
    for (let r = 0; r < rows; r += step) {
      const k = Math.min(step, rows - r);
      await this.page(layer, t.off + r * rowBytes, k * rowBytes);
      for (let p = 0; p < P; p++) e.matmul_dispatch(t.type, this.scratch, src(p), dst(p) + r * 4, k, cols);
    }
  }
  async forward(ids, pos0) {
    const { a, X, N, gate, up, act, out } = this, { e } = a, P = ids.length;
    if (P > this.maxPrompt || pos0 + P > this.ctxLen) throw new Error('prompt too long');
    const row = (b, w) => (p) => b + p * w * 4, x = row(X, H), xn = row(N, H);
    for (let p = 0; p < P; p++) await this.embed(ids[p], x(p));
    for (let l = 0; l < this.trunks.length; l++) {
      const m = this.trunks[l], s = this.state[l];
      await this.enter(l);
      const w = this.at;
      for (let p = 0; p < P; p++) e.rmsnorm(x(p), w['attn_norm.weight'], xn(p), H, EPS);
      if (m.kind === 'shortconv') {
        const bcx = row(gate, 3 * H);
        await this.mul(l, 'shortconv.in_proj.weight', P, xn, bcx);
        for (let p = 0; p < P; p++) e.shortconv_step(bcx(p), w['shortconv.conv.weight'], s.conv, xn(p), H);
        await this.mul(l, 'shortconv.out_proj.weight', P, xn, row(up, H));
      } else {
        const q = row(gate, H), k = (p) => s.kvK + (pos0 + p) * KV * 4, v = (p) => s.kvV + (pos0 + p) * KV * 4;
        await this.mul(l, 'attn_q.weight', P, xn, q);
        await this.mul(l, 'attn_k.weight', P, xn, k);
        await this.mul(l, 'attn_v.weight', P, xn, v);
        for (let p = 0; p < P; p++) {
          for (let h = 0; h < N_HEADS; h++) e.rmsnorm(q(p) + h * HDIM * 4, w['attn_q_norm.weight'], q(p) + h * HDIM * 4, HDIM, EPS);
          for (let h = 0; h < N_KV; h++) e.rmsnorm(k(p) + h * HDIM * 4, w['attn_k_norm.weight'], k(p) + h * HDIM * 4, HDIM, EPS);
          e.rope_neox(q(p), N_HEADS, HDIM, pos0 + p, FREQ_BASE);
          e.rope_neox(k(p), N_KV, HDIM, pos0 + p, FREQ_BASE);
        }
        for (let p = 0; p < P; p++) attend(a, { q: q(p), kvK: s.kvK, kvV: s.kvV, attn: xn(p), scores: this.scores }, pos0 + p);
        await this.mul(l, 'attn_output.weight', P, xn, row(up, H));
      }
      for (let p = 0; p < P; p++) { e.vec_add(x(p), up + p * H * 4, H); e.rmsnorm(x(p), w['ffn_norm.weight'], xn(p), H, EPS); }
      await this.mul(l, 'ffn_gate.weight', P, xn, row(gate, FF));
      await this.mul(l, 'ffn_up.weight', P, xn, row(up, FF));
      for (let p = 0; p < P; p++) { e.swiglu(gate + p * FF * 4, up + p * FF * 4, act, FF); a.u8(gate + p * FF * 4, FF * 4).set(a.u8(act, FF * 4)); }
      await this.mul(l, 'ffn_down.weight', P, row(gate, FF), xn);
      for (let p = 0; p < P; p++) { e.vec_add(x(p), xn(p), H); if (m.has_output_norm) e.rmsnorm(x(p), w.output_norm, x(p), H, EPS); }
    }
    return a.f32(x(P - 1), H).slice();
  }
  head(id) { return id < this.heads[0].row_end ? 0 : 1; }
  async embed(id, dest) {
    const h = this.head(id), m = this.heads[h];
    await this.page(this.trunks.length + h, (id - m.row_start) * m.row_bytes, m.row_bytes, this.small);
    this.a.e.dequant_row_q6_k(this.small, 0, H, dest);
  }
  async project(hidden) {
    const { a } = this;
    a.f32(this.out, H).set(hidden);
    for (const [h, m] of this.heads.entries()) {
      const step = Math.floor(this.scratchBytes / m.row_bytes);
      for (let r = 0; r < m.rows; r += step) {
        const k = Math.min(step, m.rows - r);
        await this.page(this.trunks.length + h, r * m.row_bytes, k * m.row_bytes);
        a.e.head_logits_summary_q6k(this.scratch, this.out, k, H, this.logits + (m.row_start + r) * 4, this.summary);
      }
    }
    return a.f32(this.logits, 65536).slice();
  }
}

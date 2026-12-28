// Bench Worker, local only. SpineDO streams, StageDO + CoordDO are the K-DO pipeline, ResidentDO is the reference.
import { DurableObject } from 'cloudflare:workers';
import wasm from './lfm2.wasm';
import manifest from './manifest.json';
import { decodeLobe, composeLobes, applyComposedDeltas } from './lobe.mjs';
import { SqliteLayerStore } from './lobe-pager.mjs';
import { H, Stage, StreamedSpine } from './spine.mjs';

const SHARDS = [...Object.values(manifest.trunks), ...Object.values(manifest.heads)];
const L = Object.keys(manifest.trunks).length;
const sha = async (v) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', v))].map((b) => b.toString(16).padStart(2, '0')).join('');
const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

// Greedy decode over any {forward(ids, pos), project(hidden)}. Hashes the raw f32 bits of every step.
async function generate(model, { ids, maxNew, lobe }) {
  const adapter = lobe ? composeLobes([decodeLobe(unb64(lobe))]) : null;
  const tokens = [], steps = [];
  let pos = 0, next = ids;
  for (let n = 0; n < maxNew; n++) {
    const hidden = await model.forward(next, pos);
    pos += next.length;
    const hiddenSha = await sha(hidden);
    if (adapter) applyComposedDeltas(hidden, adapter);
    const logits = await model.project(hidden);
    if (adapter) adapter.biasIds.forEach((id, i) => { logits[id] += adapter.biasVals[i]; });
    let best = 0;
    for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
    if (!Number.isFinite(logits[best])) throw new Error('logits are not finite');
    steps.push({ token: best, logit: logits[best], hidden_sha256: hiddenSha, logits_sha256: await sha(logits) });
    tokens.push(best); next = [best];
  }
  return { tokens, steps };
}

const store = (ctx, opts) => new SqliteLayerStore((q, ...p) => ctx.storage.sql.exec(q, ...p), opts);

export class SpineDO extends DurableObject {
  async put(i, chunkBytes, body) { return store(this.ctx, { chunkBytes }).writeLayer(i, new Uint8Array(await new Response(body).arrayBuffer())); }

  spine(o) {
    const s = this.store = store(this.ctx, { verifyHash: o.verify });
    return new StreamedSpine(wasm, manifest, s, {
      ctxLen: o.ctxLen, maxPrompt: o.maxPrompt, scratchBytes: o.scratchBytes, staging: o.staging,
      yieldEvery: o.yieldEvery || Infinity, pause: () => scheduler.wait(0)
    });
  }
  async run(o) {
    const m = this.spine(o), out = await generate(m, o);
    return { ...out, wasm_bytes: m.a.bytes, scratch_bytes: o.scratchBytes, weight_bytes_read: m.bytesRead };
  }
  // Reads every weight byte into the scratchpad and does nothing with it.
  async io(o) {
    const m = this.spine(o);
    for (const [i, s] of SHARDS.entries()) for (let at = 0; at < s.total_bytes; at += o.scratchBytes) await m.page(i, at, Math.min(o.scratchBytes, s.total_bytes - at));
    return { bytes: m.bytesRead, wasm_bytes: m.a.bytes };
  }
  // XORs one bit in place without touching the stored hash. Calling it twice restores the chunk.
  flip(layer, chunk) {
    const sql = this.ctx.storage.sql, d = new Uint8Array(sql.exec('SELECT data FROM lobe_chunks WHERE layer_id = ? AND chunk_idx = ?', layer, chunk).one().data);
    d[d.length >> 1] ^= 0x80;
    sql.exec('UPDATE lobe_chunks SET data = ? WHERE layer_id = ? AND chunk_idx = ?', d, layer, chunk);
    return { layer, chunk };
  }
}

export class StageDO extends DurableObject {
  async put(i, chunkBytes, body) { return store(this.ctx, { chunkBytes }).writeLayer(i, new Uint8Array(await new Response(body).arrayBuffer())); }
  wake(i, ctxLen) {
    this.stage = new Stage(wasm, SHARDS[i], ctxLen, (dest) => store(this.ctx).readLayerInto(i, dest));
    return this.stage.a.bytes;
  }
  reset() { this.stage.reset(); }
  forward(x, pos) { const f = new Float32Array(x); this.stage.forward(f, pos); return f.buffer; }
  embed(id) { return this.stage.embed(id).buffer; }
  project(x) { return this.stage.project(new Float32Array(x)).buffer; }
}

const join = (parts) => { const out = new Float32Array(parts.reduce((n, p) => n + p.byteLength / 4, 0)); let at = 0; for (const p of parts) { out.set(new Float32Array(p), at); at += p.byteLength / 4; } return out; };
const headOf = (id) => id < SHARDS[L].row_end ? L : L + 1;

export class CoordDO extends DurableObject {
  stub(i) { return this.env.STAGE.get(this.env.STAGE.idFromName(`stage-${i}`)); }
  async wake(ctxLen) { return Promise.all(SHARDS.map((_, i) => this.stub(i).wake(i, ctxLen))); }
  async run(o) {
    await Promise.all(SHARDS.slice(0, L).map((_, i) => this.stub(i).reset()));
    let hops = 0;
    const out = await generate({
      forward: async (ids, pos) => {
        let x = join(await Promise.all(ids.map((id) => this.stub(headOf(id)).embed(id)))).buffer;
        for (let i = 0; i < L; i++) { x = await this.stub(i).forward(x, pos); hops++; }
        return new Float32Array(x).slice(-H);
      },
      project: async (h) => join(await Promise.all([L, L + 1].map((i) => this.stub(i).project(h.buffer))))
    }, o);
    return { ...out, hops };
  }
}

// Holds the whole spine at once. A deployed DO cannot do this (128 MB); local workerd does not enforce the limit.
// Weights come straight from the request body and never touch SQLite.
export class ResidentDO extends DurableObject {
  stages = [];
  async put(i, ctxLen, body) {
    const b = new Uint8Array(await new Response(body).arrayBuffer());
    if (b.length !== SHARDS[i].total_bytes) throw new Error('short shard');
    this.stages[i] = new Stage(wasm, SHARDS[i], ctxLen, (dest) => dest.set(b));
  }
  async run(o) {
    this.stages.forEach((s) => s.reset());
    const out = await generate({
      forward: (ids, pos) => {
        const x = join(ids.map((id) => this.stages[headOf(id)].embed(id).buffer));
        for (let i = 0; i < L; i++) this.stages[i].forward(x, pos);
        return x.slice(-H);
      },
      project: (h) => join([L, L + 1].map((i) => this.stages[i].project(h).buffer))
    }, o);
    return { ...out, wasm_bytes: this.stages.reduce((n, s) => n + s.a.bytes, 0) };
  }
}

export default {
  async fetch(req, env) {
    const url = new URL(req.url), op = url.pathname.slice(1), q = (k) => Number(url.searchParams.get(k));
    const one = (ns, name = 'main') => ns.get(ns.idFromName(name));
    try {
      if (op === 'put-spine') return Response.json(await one(env.SPINE, `chunk-${q('chunk')}`).put(q('i'), q('chunk'), req.body));
      if (op === 'put-stage') return Response.json(await one(env.STAGE, `stage-${q('i')}`).put(q('i'), q('chunk'), req.body));
      if (op === 'put-resident') { await one(env.RESIDENT).put(q('i'), q('ctx'), req.body); return Response.json({}); }
      const o = await req.json();
      const spine = () => one(env.SPINE, `chunk-${o.chunk}`);
      const r = op === 'stream' ? await spine().run(o) : op === 'io' ? await spine().io(o) : op === 'flip' ? await spine().flip(o.layer, o.at)
        : op === 'pipeline-wake' ? await one(env.COORD).wake(o.ctxLen) : op === 'pipeline' ? await one(env.COORD).run(o)
        : op === 'resident' ? await one(env.RESIDENT).run(o) : null;
      return r ? Response.json(r) : new Response('no such op', { status: 404 });
    } catch (e) { return Response.json({ error: String(e.message || e) }, { status: 500 }); }
  }
};

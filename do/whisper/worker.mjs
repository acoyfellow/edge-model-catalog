// Whisper tiny.en (Q8_0) in one Durable Object. The Wasm engine is track-b/wasm/whisper-tiny-en.wasm
// from acoyfellow/bitnet-wasm. Weights are static assets, split because one asset is capped at 25 MiB.
import { DurableObject } from 'cloudflare:workers';
import wasmMod from './whisper-tiny-en.wasm';
import manifest from './manifest.json';
import { handle, reply, MAX_SECONDS, SAMPLE_RATE } from './access.mjs';

const PROMPT = [50257, 50362]; // start of transcript, no timestamps
const MAX_TOKENS = 96;

export class WhisperDO extends DurableObject {
  #ready = null;
  #runs = 0;

  #load() {
    this.#ready ??= this.#start().catch((e) => { this.#ready = null; throw e; });
    return this.#ready;
  }

  async #start() {
    const t0 = Date.now();
    const e = new WebAssembly.Instance(wasmMod, {}).exports;
    const weights = e.alloc(manifest.blob_bytes);
    if (!weights) throw new Error('not enough memory for the weights');
    let offset = 0, hash = 0x811c9dc5;
    for (const part of manifest.parts) {
      const res = await this.env.ASSETS.fetch(`https://assets.local/${part}`);
      if (!res.ok) throw new Error(`weights ${part}: HTTP ${res.status}`);
      for await (const chunk of res.body) {
        if (offset + chunk.length > manifest.blob_bytes) throw new Error('weights are too long');
        new Uint8Array(e.memory.buffer, weights + offset, chunk.length).set(chunk);
        for (let i = 0; i < chunk.length; i++) hash = Math.imul(hash ^ chunk[i], 0x01000193);
        offset += chunk.length;
      }
    }
    if (offset !== manifest.blob_bytes || (hash >>> 0) !== manifest.blob_fnv1a) throw new Error('weights failed the checksum');
    if (!e.whisper_setup(weights)) throw new Error('the engine rejected the weights');
    // Reserved once, so memory does not grow from one request to the next.
    const pcm = e.alloc(MAX_SECONDS * SAMPLE_RATE * 4), prompt = e.alloc(PROMPT.length * 4), out = e.alloc(MAX_TOKENS * 4);
    if (!pcm || !prompt || !out) throw new Error('not enough memory for the audio');
    const vocab = await (await this.env.ASSETS.fetch('https://assets.local/vocab.json')).json();
    return { e, pcm, prompt, out, vocab, load_ms: Date.now() - t0 };
  }

  async transcribe(bytes) {
    const cold = !this.#ready;
    const { e, pcm, prompt, out, vocab, load_ms } = await this.#load();
    const input = new Int16Array(bytes.slice().buffer);
    const samples = new Float32Array(e.memory.buffer, pcm, input.length);
    for (let i = 0; i < input.length; i++) samples[i] = input[i] / 32768;
    e.whisper_mel(pcm, input.length);
    e.whisper_encode();
    e.whisper_cross();
    new Uint32Array(e.memory.buffer, prompt, PROMPT.length).set(PROMPT);
    const n = e.whisper_decode(prompt, PROMPT.length, MAX_TOKENS, out);
    const tokens = [...new Uint32Array(e.memory.buffer, out, n)];
    return {
      text: tokens.map((t) => vocab[t] ?? '').join('').trim(),
      tokens: n, cut_off: n === MAX_TOKENS,
      audio_s: +(input.length / SAMPLE_RATE).toFixed(3),
      cold, load_ms: cold ? load_ms : 0, runs_since_load: ++this.#runs,
      wasm_memory_mib: +(e.mem_bytes() / 1048576).toFixed(2),
      weights_sha256: manifest.blob_sha256,
      object_id: this.ctx.id.toString(),
    };
  }
}

export default { fetch: (request, env) => handle(request, env).catch(() => reply(500, { error: 'failed' })) };

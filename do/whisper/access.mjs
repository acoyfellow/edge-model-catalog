// Request checks for the Whisper Durable Object. Everything here runs before the object is woken.
import { requireHttps, tokenMatches } from '../../gate/nemo-lab/worker.mjs';

export const MAX_SECONDS = 30;
export const SAMPLE_RATE = 16000;
export const MAX_WAV_BYTES = MAX_SECONDS * SAMPLE_RATE * 2 + 4096;

export const reply = (status, body, extra = {}) => new Response(JSON.stringify(body), {
  status, headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store', 'x-content-type-options': 'nosniff', ...extra }
});

// Reads 16 kHz mono 16-bit WAV and returns the samples as bytes, or throws a message for the caller.
export function readWav(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (o) => String.fromCharCode(bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]);
  if (bytes.length < 44 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('Send a WAV file.');
  let format = null;
  for (let o = 12; o + 8 <= bytes.length;) {
    const id = tag(o), size = dv.getUint32(o + 4, true), start = o + 8;
    if (id === 'fmt ' && start + 16 <= bytes.length) {
      format = { codec: dv.getUint16(start, true), channels: dv.getUint16(start + 2, true), rate: dv.getUint32(start + 4, true), bits: dv.getUint16(start + 14, true) };
    }
    if (id === 'data') {
      if (!format || format.codec !== 1 || format.channels !== 1 || format.rate !== SAMPLE_RATE || format.bits !== 16) throw new Error('Audio must be 16 kHz, mono, 16-bit PCM.');
      const length = Math.min(size, bytes.length - start) & ~1;
      if (length < 2) throw new Error('The WAV file has no audio.');
      if (length / 2 > MAX_SECONDS * SAMPLE_RATE) throw new Error(`Audio must be ${MAX_SECONDS} seconds or shorter.`);
      return bytes.slice(start, start + length);
    }
    o = start + size + (size & 1);
  }
  throw new Error('The WAV file has no audio.');
}

export async function handle(request, env) {
  const { pathname } = new URL(request.url);
  const insecure = requireHttps(request, false);
  if (insecure) return insecure;
  if (pathname === '/health') return reply(200, { service: 'whisper-do', model: 'openai/whisper-tiny.en', quant: 'Q8_0', durable_objects: 1, access: 'token required for /transcribe' });
  if (pathname !== '/transcribe') return reply(404, { error: 'not_found' });
  if (request.headers.get('origin')) return reply(403, { error: 'origin_not_allowed' });
  if (request.method !== 'POST') return reply(405, { error: 'method_not_allowed' }, { allow: 'POST' });
  if (!(await tokenMatches(request.headers.get('authorization'), env.WHISPER_TOKEN))) return reply(401, { error: 'token_required' }, { 'www-authenticate': 'Bearer' });
  if (!(Number(request.headers.get('content-length') ?? Infinity) <= MAX_WAV_BYTES)) return reply(413, { error: 'too_long', message: `Send ${MAX_SECONDS} seconds of audio or less.` });
  if (!env.WHISPER_LIMIT) return reply(503, { error: 'unavailable' });
  const { success } = await env.WHISPER_LIMIT.limit({ key: 'whisper' });
  if (!success) return reply(429, { error: 'rate_limited' }, { 'retry-after': '60' });
  let pcm;
  try { pcm = readWav(new Uint8Array(await request.arrayBuffer())); } catch (e) { return reply(400, { error: 'bad_audio', message: e.message }); }
  try {
    return reply(200, await env.WHISPER.get(env.WHISPER.idFromName('tiny-en-q8')).transcribe(pcm));
  } catch (e) {
    return reply(500, { error: 'run_failed', message: String(e?.message || e) });
  }
}

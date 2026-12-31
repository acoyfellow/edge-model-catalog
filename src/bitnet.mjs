import wasmMod from './bitnet/transformer-relaxed.wasm';
import { loadBitnetInstance, runNl2Cmd, WASM_BYTES } from './bitnet-core.mjs';
import { guardBitnet, MAX_QUERY } from './bitnet-guard.mjs';

let cached = null;

const reject = (status, error, message, extra = {}) => new Response(JSON.stringify({ error, message }), {
  status, headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store', 'x-content-type-options': 'nosniff', ...extra }
});

export async function handleBitnet(request, env) {
  const headers = {
    'content-type': 'application/json; charset=utf-8',
    'cache-control': 'no-store',
    'x-content-type-options': 'nosniff',
  };
  const denied = await guardBitnet(request, env);
  if (denied) return denied;
  if (request.method !== 'GET' && request.method !== 'POST') {
    return new Response(JSON.stringify({ error: 'method_not_allowed' }), { status: 405, headers });
  }

  let q = '';
  if (request.method === 'GET') {
    q = new URL(request.url).searchParams.get('q') || 'undo last git commit keep changes';
  } else {
    const body = await request.json().catch(() => null);
    q = String(body?.q ?? body?.query ?? 'undo last git commit keep changes');
  }
  if (q.length > MAX_QUERY) return reject(413, 'too_long', `Use ${MAX_QUERY} characters or fewer.`);

  const cold = !cached;
  if (!cached) {
    const origin = new URL(request.url).origin;
    const assetRes = await env.ASSETS.fetch(new Request(`${origin}/models/nl2cmd_bitnet.bnw1`));
    if (!assetRes.ok) {
      return new Response(JSON.stringify({ error: 'model_load_failed', status: assetRes.status }), { status: 500, headers });
    }
    const buf = await assetRes.arrayBuffer();
    cached = loadBitnetInstance(wasmMod, new Uint8Array(buf));
  }

  const out = runNl2Cmd(cached, q);
  return new Response(JSON.stringify({
    ...out,
    model: 'nl2cmd_bitnet.bnw1',
    model_bytes: 875660,
    wasm_bytes: WASM_BYTES,
    wasm_imports: 0,
    backend: cached.backend,
    colo: request.cf?.colo || 'local',
    cold,
    load_ms: cold ? cached.load_ms : 0,
    peak_wasm_heap_mib: cached.peak_wasm_heap_mib,
    peak_wasm_mem_mib: cached.peak_wasm_mem_mib,
  }), { status: 200, headers });
}

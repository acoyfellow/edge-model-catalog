import wasmMod from './bitnet/transformer-relaxed.wasm';
import { loadBitnetInstance, runNl2Cmd, WASM_BYTES } from './bitnet-core.mjs';

let cached = null;

export async function handleBitnet(request, env) {
  const headers = {
    'content-type': 'application/json; charset=utf-8',
    'cache-control': 'no-store',
    'access-control-allow-origin': '*',
    'access-control-allow-methods': 'GET, POST, OPTIONS',
    'access-control-allow-headers': 'content-type',
    'x-content-type-options': 'nosniff',
  };
  if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers });
  if (request.method !== 'GET' && request.method !== 'POST') {
    return new Response(JSON.stringify({ error: 'method_not_allowed' }), { status: 405, headers });
  }

  let q = '';
  if (request.method === 'GET') {
    q = new URL(request.url).searchParams.get('q') || 'undo last git commit keep changes';
  } else {
    const body = await request.json().catch(() => ({}));
    q = String(body.q ?? body.query ?? 'undo last git commit keep changes');
  }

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

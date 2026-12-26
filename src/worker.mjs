import table from '../public/weight-xray.json';
import { dissect, dissectGguf, DissectError, validateRepo } from './dissect.mjs';
import { handleMcp } from './mcp.mjs';

const json = (body, status, cache) => new Response(JSON.stringify(body), {
  status, headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': cache, 'access-control-allow-origin': '*', 'x-content-type-options': 'nosniff' }
});

export async function handleDissect(request, ctx, deps = {}) {
  if (request.method !== 'GET') return json({ error: 'method_not_allowed', message: 'Use GET.' }, 405, 'no-store');
  try {
    const sp = new URL(request.url).searchParams;
    const repo = validateRepo(sp.get('repo'));
    const gguf = sp.get('gguf');
    const cache = deps.cache ?? globalThis.caches?.default;
    const key = new Request(`${new URL(request.url).origin}/api/dissect?v=3&repo=${encodeURIComponent(repo)}${gguf ? `&gguf=${encodeURIComponent(gguf)}` : ''}`);
    const hit = await cache?.match(key);
    if (hit) return hit;
    const payload = gguf
      ? await dissectGguf(repo, gguf, { fetcher: deps.fetcher })
      : await dissect(repo, { table: deps.table ?? table, fetcher: deps.fetcher });
    const res = json(payload, 200, 'public, max-age=3600');
    if (cache) ctx.waitUntil(cache.put(key, res.clone()));
    return res;
  } catch (e) {
    if (e instanceof DissectError) return json({ error: e.code, message: e.message }, e.status, 'no-store');
    console.error('dissect failed', e);
    return json({ error: 'internal', message: 'Could not dissect that repo.' }, 500, 'no-store');
  }
}

export default {
  async fetch(request, env, ctx) {
    const { pathname } = new URL(request.url);
    if (pathname === '/mcp') return handleMcp(request, { table });
    if (pathname === '/api/dissect') return handleDissect(request, ctx);
    if (pathname.startsWith('/api/')) return json({ error: 'not_found', message: 'No such endpoint.' }, 404, 'no-store');
    return env.ASSETS.fetch(request);
  }
};

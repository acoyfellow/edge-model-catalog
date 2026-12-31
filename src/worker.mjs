import table from '../public/weight-xray.json';
import bench from '../public/workers-ai-bench.json';
import { dissect, dissectGguf, DissectError, validateRepo } from './dissect.mjs';
import { compareRepos } from './compare.mjs';
import { handleMcp } from './mcp.mjs';
import { handleBitnet } from './bitnet.mjs';
import { guardApi } from './api-guard.mjs';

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
    const key = new Request(`${new URL(request.url).origin}/api/dissect?v=6&repo=${encodeURIComponent(repo)}${gguf ? `&gguf=${encodeURIComponent(gguf)}` : ''}`);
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

export async function handleCompare(request, ctx, deps = {}) {
  if (request.method !== 'GET') return json({ error: 'method_not_allowed', message: 'Use GET.' }, 405, 'no-store');
  try {
    const sp = new URL(request.url).searchParams;
    const repoA = validateRepo(sp.get('a'));
    const repoB = validateRepo(sp.get('b'));
    const ggufA = sp.get('gguf_a') || undefined;
    const ggufB = sp.get('gguf_b') || undefined;
    const cache = deps.cache ?? globalThis.caches?.default;
    const key = new Request(`${new URL(request.url).origin}/api/compare?v=1&a=${encodeURIComponent(repoA)}&b=${encodeURIComponent(repoB)}${ggufA ? `&gguf_a=${encodeURIComponent(ggufA)}` : ''}${ggufB ? `&gguf_b=${encodeURIComponent(ggufB)}` : ''}`);
    const hit = await cache?.match(key);
    if (hit) return hit;
    const payload = await compareRepos(
      { repoA, repoB, ggufA, ggufB },
      { table: deps.table ?? table, bench: deps.bench ?? bench, fetcher: deps.fetcher }
    );
    const res = json(payload, 200, 'public, max-age=3600');
    if (cache) ctx.waitUntil(cache.put(key, res.clone()));
    return res;
  } catch (e) {
    if (e instanceof DissectError) return json({ error: e.code, message: e.message }, e.status, 'no-store');
    console.error('compare failed', e);
    return json({ error: 'internal', message: 'Could not compare those repos.' }, 500, 'no-store');
  }
}

export default {
  async fetch(request, env, ctx) {
    const { pathname } = new URL(request.url);
    if (pathname === '/mcp' || pathname === '/api/dissect' || pathname === '/api/compare') {
      const stopped = await guardApi(request, env);
      if (stopped) return stopped;
    }
    if (pathname === '/mcp') return handleMcp(request, { table, bench });
    if (pathname === '/api/dissect') return handleDissect(request, ctx);
    if (pathname === '/api/compare') return handleCompare(request, ctx);
    if (pathname === '/api/bitnet') return handleBitnet(request, env);
    if (pathname.startsWith('/api/')) return json({ error: 'not_found', message: 'No such endpoint.' }, 404, 'no-store');
    return env.ASSETS.fetch(request);
  }
};

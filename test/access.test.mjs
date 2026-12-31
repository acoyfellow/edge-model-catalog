import test from 'node:test';
import assert from 'node:assert/strict';
import { guardBitnet } from '../src/bitnet-guard.mjs';
import { guardApi, visitorKey, API_LIMIT_PER_MINUTE } from '../src/api-guard.mjs';
import { readFileSync } from 'node:fs';
import { register } from 'node:module';
import { handle } from '../gate/nemo-lab/worker.mjs';

const ok = { limit: async () => ({ success: true }) }, full = { limit: async () => ({ success: false }) };
const B = 'https://catalog.customer0.dev/api/bitnet', N = 'https://nemo-lab.customer0.dev';
const bit = (init, env = { BITNET_LIMIT: ok }) => guardBitnet(new Request(B, init), env);

test('bitnet: our page and plain clients pass, other websites do not', async () => {
  assert.equal(await bit({}), null);
  assert.equal(await bit({ headers: { origin: 'https://catalog.customer0.dev' } }), null);
  for (const origin of ['https://evil.example', 'null', 'https://catalog.customer0.dev.evil.example', 'http://catalog.customer0.dev']) {
    const r = await bit({ headers: { origin } });
    assert.equal(r.status, 403, origin);
    assert.equal(r.headers.get('access-control-allow-origin'), null);
  }
});

test('bitnet: rate limit, missing limiter and oversized bodies all stop the request', async () => {
  assert.equal((await bit({}, { BITNET_LIMIT: full })).status, 429);
  assert.equal((await bit({}, {})).status, 503);
  assert.equal((await bit({ method: 'POST', body: '{}', headers: { 'content-length': '99999' } })).status, 413);
  assert.equal((await bit({ method: 'POST', body: '{}' })).status, 411);
});

function gate(path, init = {}, env = {}) {
  const seen = [];
  const upstream = async (r) => { seen.push(r); return new Response('up', { headers: { 'access-control-allow-origin': '*' } }); };
  return handle(new Request(N + path, init), { GATE_TOKEN: 'secret', CHAT_LIMIT: ok, ...env }, upstream).then((res) => ({ res, seen }));
}
const auth = { authorization: 'Bearer secret' };

test('nemo-lab: anything that wakes the model needs the right token', async () => {
  for (const path of ['/api/chat', '/api/warm', '/api/anything-new']) {
    for (const headers of [{}, { authorization: 'Bearer wrong' }, { authorization: 'secret' }]) {
      const { res, seen } = await gate(path, { method: 'POST', headers });
      assert.equal(res.status, 401, path); assert.equal(seen.length, 0);
    }
  }
  const unset = await gate('/api/chat', { method: 'POST', headers: { authorization: 'Bearer undefined' } }, { GATE_TOKEN: undefined });
  assert.equal(unset.res.status, 401);
});

test('nemo-lab: a valid token passes, is not forwarded, and wildcard CORS is removed', async () => {
  const { res, seen } = await gate('/api/chat', { method: 'POST', body: '{}', headers: { ...auth, 'content-length': '2' } });
  assert.equal(res.status, 200); assert.equal(seen[0].headers.get('authorization'), null);
  assert.equal(res.headers.get('access-control-allow-origin'), null);
  assert.equal((await gate('/api/chat', { method: 'GET', headers: auth }, { CHAT_LIMIT: full })).res.status, 429);
});

test('nemo-lab: the page still loads and other websites are refused', async () => {
  assert.equal((await gate('/')).res.status, 200);
  const { res, seen } = await gate('/health', { headers: { origin: 'https://evil.example' } });
  assert.equal(res.status, 403); assert.equal(seen.length, 0);
});

test('public tools: open to any site, limited per visitor, with a readable refusal', async () => {
  const req = (path, init = {}) => new Request('https://catalog.customer0.dev' + path, { headers: { origin: 'https://other.example', 'cf-connecting-ip': '192.0.2.1' }, ...init });
  for (const path of ['/api/dissect?repo=a/b', '/api/compare?a=a/b&b=c/d', '/mcp']) {
    assert.equal(await guardApi(req(path), { API_LIMIT: ok }), null);
    const r = await guardApi(req(path), { API_LIMIT: full });
    assert.equal(r.status, 429); assert.equal(r.headers.get('retry-after'), '60'); assert.equal(r.headers.get('access-control-allow-origin'), '*');
    const body = await r.json();
    if (path === '/mcp') { assert.equal(body.jsonrpc, '2.0'); assert.match(body.error.message, /60 requests/); } else assert.equal(body.error, 'rate_limited');
    assert.equal((await guardApi(req(path), {})).status, 503);
  }
  assert.equal(await guardApi(req('/mcp', { method: 'OPTIONS' }), { API_LIMIT: full }), null);
  assert.match(readFileSync(new URL('../wrangler.jsonc', import.meta.url), 'utf8'), new RegExp(`"API_LIMIT".*"limit": ${API_LIMIT_PER_MINUTE},`));
});

test('visitors are counted by IPv4 address or IPv6 /64', () => {
  const key = (ip) => visitorKey(new Request('https://x.test', { headers: ip ? { 'cf-connecting-ip': ip } : {} }));
  assert.equal(key('192.0.2.1'), '192.0.2.1');
  assert.equal(key('2001:db8:1:2::9'), key('2001:0db8:0001:0002:aaaa:bbbb:cccc:dddd'));
  assert.notEqual(key('2001:db8:1:2::9'), key('2001:db8:1:3::9'));
  assert.equal(key('2001:db8::1'), '2001:db8:0:0::/64');
  assert.equal(key(''), 'unknown');
});

test('nemo-lab: odd spellings of a path never reach the app, even with a token', async () => {
  for (const path of ['//api/chat', '/x//api/chat', '/API/chat', '/Api/chat', '/api/CHAT', '/%61pi/chat', '/%2561pi/chat', '/api%2fchat', '/api/ch%61t', '/api;x/chat', '//api/ping', '/API/ping']) {
    for (const headers of [{}, auth]) {
      const { res, seen } = await gate(path, { headers });
      assert.equal(res.status, 404, path); assert.equal(seen.length, 0, path);
    }
  }
  for (const path of ['/api', '/api/', '/x/../api/chat', '/api/ping/']) {
    const { res, seen } = await gate(path);
    assert.equal(res.status, 401, path); assert.equal(seen.length, 0, path);
  }
  for (const path of ['/', '/health', '/api/ping', '/api/place', '/api/bench']) assert.equal((await gate(path)).seen.length, 1, path);
});

test('nemo-lab: plain http never reaches the app; pages move to https and the rest is refused', async () => {
  const plain = async (path, init) => {
    let seen = 0;
    const res = await handle(new Request(N.replace('https', 'http') + path, init), { GATE_TOKEN: 'secret', CHAT_LIMIT: ok }, async () => { seen++; return new Response('up'); });
    assert.equal(seen, 0, path);
    return res;
  };
  for (const path of ['/', '/health?x=1']) {
    const res = await plain(path);
    assert.equal(res.status, 308); assert.equal(res.headers.get('location'), N + path);
  }
  for (const [path, init] of [['/api/chat', { method: 'POST', headers: auth }], ['/api/chat', { headers: auth }], ['/api/ping', {}], ['/admin/iso', {}], ['//evil.example/', {}], ['/', { headers: auth }], ['/', { method: 'POST' }], ['/api/chat', { method: 'OPTIONS' }]]) {
    const res = await plain(path, init);
    assert.equal(res.status, 403, path); assert.equal((await res.json()).error, 'https_required');
  }
});

test('nemo-lab: oversized or unmeasured bodies are refused for every method', async () => {
  for (const method of ['POST', 'PUT', 'PATCH', 'DELETE']) for (const length of [undefined, 'abc', '', '16385']) {
    const { res, seen } = await gate('/api/chat', { method, headers: { ...auth, ...(length === undefined ? {} : { 'content-length': length }) } });
    assert.equal(res.status, 413, `${method} ${length}`); assert.equal(seen.length, 0);
  }
});

// The Worker itself, so removing a guard call fails a test. Wasm files are stubbed, and JSON imports work as they do when bundled.
register('data:text/javascript,' + encodeURIComponent(`export async function load(url, ctx, next) {
  if (url.endsWith('.wasm')) return { format: 'module', source: 'export default null', shortCircuit: true };
  return next(url, url.endsWith('.json') ? { ...ctx, format: 'json', importAttributes: { type: 'json' } } : ctx);
}`));
const { default: worker } = await import('../src/worker.mjs');
const call = (path, env, init) => worker.fetch(new Request('https://catalog.customer0.dev' + path, init), env, { waitUntil() {} });

test('worker: every limited endpoint really calls its guard', async () => {
  const env = { API_LIMIT: full, BITNET_LIMIT: full };
  for (const path of ['/api/dissect?repo=a/b', '/api/compare?a=a/b&b=c/d', '/mcp', '/api/bitnet?q=x']) assert.equal((await call(path, env)).status, 429, path);
});

test('worker: the demo refuses other sites and queries over 200 characters', async () => {
  const env = { BITNET_LIMIT: ok, ASSETS: { fetch: async () => { throw new Error('model must not load'); } } };
  assert.equal((await call('/api/bitnet?q=x', env, { headers: { origin: 'https://evil.example' } })).status, 403);
  for (const site of ['cross-site', 'same-site']) assert.equal((await call('/api/bitnet?q=x', env, { headers: { 'sec-fetch-site': site } })).status, 403);
  assert.equal((await call('/api/bitnet?q=' + 'x'.repeat(201), env)).status, 413);
  const body = JSON.stringify({ q: 'x'.repeat(201) });
  assert.equal((await call('/api/bitnet', env, { method: 'POST', body, headers: { 'content-length': String(body.length) } })).status, 413);
});

test('the deployed config has the demo limit the page describes', () => {
  assert.match(readFileSync(new URL('../wrangler.jsonc', import.meta.url), 'utf8'), /"BITNET_LIMIT".*"limit": 20, "period": 60/);
});

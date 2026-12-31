import test from 'node:test';
import assert from 'node:assert/strict';
import { guardBitnet } from '../src/bitnet-guard.mjs';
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

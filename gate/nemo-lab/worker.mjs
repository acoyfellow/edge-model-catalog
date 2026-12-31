// Sits in front of both Nemotron apps on routes, so the apps and their Durable Objects are untouched:
// nemo-lab.customer0.dev, and nemo-do, which answers at nemo.customer0.dev and nemo-do.customer0.dev.
// Everything that wakes the model needs a bearer token. Removing the route undoes this Worker.
export const ALLOWED_ORIGINS = new Set(['https://nemo-lab.customer0.dev', 'https://nemo.customer0.dev', 'https://nemo-do.customer0.dev']);
const MAX_BODY = 16384;
// The app checks its own admin token on these.
const APP_CHECKS_ADMIN = new Set(['/api/ping', '/api/place', '/api/bench']);

// The apps only use plain lower-case paths. Any other spelling is refused, so the gate and the app
// can never read the same path differently.
const oddPath = (p) => /[%\\;]|\/\//.test(p) || (/^\/api(\/|$)/i.test(p) && p !== p.toLowerCase());

const no = (status, error, message, extra = {}) => new Response(JSON.stringify({ error, message }), {
  status, headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store', 'x-content-type-options': 'nosniff', vary: 'Origin', ...extra }
});
// Tokens must not travel unencrypted. Page visits move to https; anything else is refused, not redirected,
// so a client set to http:// fails at once instead of leaking its token on every call.
export function requireHttps(request, isPage) {
  const url = new URL(request.url);
  if (url.protocol === 'https:') return null;
  if (isPage && ['GET', 'HEAD'].includes(request.method) && !request.headers.has('authorization')) {
    url.protocol = 'https:';
    return new Response(null, { status: 308, headers: { location: url.href, 'cache-control': 'no-store' } });
  }
  return no(403, 'https_required', 'Use https://. If you sent a token over http://, replace it.');
}
const digest = (s) => crypto.subtle.digest('SHA-256', new TextEncoder().encode(s));

export async function tokenMatches(header, expected) {
  if (!expected) return false;
  const given = /^Bearer (\S+)$/.exec(header || '')?.[1];
  if (!given) return false;
  const a = new Uint8Array(await digest(given)), b = new Uint8Array(await digest(expected));
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a[i] ^ b[i];
  return diff === 0;
}

export async function handle(request, env, upstream = fetch) {
  const { pathname } = new URL(request.url);
  const insecure = requireHttps(request, !oddPath(pathname) && !/^\/(api|admin)(\/|$)/.test(pathname));
  if (insecure) return insecure;
  const origin = request.headers.get('origin');
  const allowed = origin && ALLOWED_ORIGINS.has(origin);
  if (origin && !allowed) return no(403, 'origin_not_allowed', 'This site is not allowed to call this endpoint.');
  if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: { allow: 'GET, HEAD, POST, OPTIONS' } });

  if (oddPath(pathname)) return no(404, 'not_found', 'No such page.');
  if ((pathname === '/api' || pathname.startsWith('/api/')) && !APP_CHECKS_ADMIN.has(pathname)) {
    if (!(await tokenMatches(request.headers.get('authorization'), env.GATE_TOKEN))) {
      return no(401, 'token_required', 'Running this model needs an access token.', { 'www-authenticate': 'Bearer' });
    }
    const length = request.headers.get('content-length') ?? '';
    if (!['GET', 'HEAD'].includes(request.method) && (!/^\d+$/.test(length) || Number(length) > MAX_BODY)) {
      return no(413, 'too_long', 'Send a Content-Length of 16 KB or less.');
    }
    if (!env.CHAT_LIMIT) return no(503, 'unavailable', 'Rate limiting is not configured.');
    const { success } = await env.CHAT_LIMIT.limit({ key: 'nemotron' });
    if (!success) return no(429, 'rate_limited', 'Too many requests. Try again in a minute.', { 'retry-after': '60' });
  }

  // Never pass our token on to the app.
  const inner = new Request(request);
  inner.headers.delete('authorization');
  const res = await upstream(inner);
  const out = new Response(res.body, res);
  for (const h of [...out.headers.keys()]) if (h.startsWith('access-control-')) out.headers.delete(h);
  if (allowed) { out.headers.set('access-control-allow-origin', origin); out.headers.append('vary', 'Origin'); }
  return out;
}

export default { fetch: (request, env) => handle(request, env) };

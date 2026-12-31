// Access rules for /api/bitnet. The homepage demo stays open to people, so there is no login:
// other websites are refused, input is capped, and each address gets a per-minute limit.
import { visitorKey } from './api-guard.mjs';

export const ALLOWED_ORIGINS = new Set(['https://catalog.customer0.dev']);
export const MAX_QUERY = 200;
const MAX_BODY = 2048;

const no = (status, error, message, extra = {}) => new Response(JSON.stringify({ error, message }), {
  status, headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store', 'x-content-type-options': 'nosniff', vary: 'Origin', ...extra }
});

// Returns a Response when the request must stop here, or null when it may run.
export async function guardBitnet(request, env) {
  const origin = request.headers.get('origin');
  const site = request.headers.get('sec-fetch-site');
  if ((origin && !ALLOWED_ORIGINS.has(origin)) || site === 'cross-site' || site === 'same-site') {
    return no(403, 'origin_not_allowed', 'This endpoint can only be called from catalog.customer0.dev.');
  }
  if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: { allow: 'GET, POST, OPTIONS' } });
  if (request.method === 'POST') {
    const length = request.headers.get('content-length');
    if (length === null || !/^\d+$/.test(length)) return no(411, 'length_required', 'Send a Content-Length header.');
    if (Number(length) > MAX_BODY) return no(413, 'too_long', 'Request body is too large.');
  }
  if (!env.BITNET_LIMIT) return no(503, 'unavailable', 'Rate limiting is not configured.');
  const { success } = await env.BITNET_LIMIT.limit({ key: visitorKey(request) });
  if (!success) return no(429, 'rate_limited', 'Too many requests. Try again in a minute.', { 'retry-after': '60' });
  return null;
}

// Per-visitor limit for the public read-only tools: /api/dissect, /api/compare and /mcp.
// They stay open to other sites and agents, so there is no login and no origin check.
export const API_LIMIT_PER_MINUTE = 60;

// One IPv6 customer usually holds a whole /64, so count that as one visitor.
export function visitorKey(request) {
  const ip = request.headers.get('cf-connecting-ip') || 'unknown';
  if (!ip.includes(':') || ip.includes('.')) return ip;
  const [head, tail] = ip.toLowerCase().split('::');
  const left = head ? head.split(':') : [], right = tail ? tail.split(':') : [];
  const groups = tail === undefined ? left : [...left, ...Array(Math.max(0, 8 - left.length - right.length)).fill('0'), ...right];
  return groups.slice(0, 4).map((g) => g.replace(/^0+(?=.)/, '')).join(':') + '::/64';
}

// Returns a Response when the request must stop here, or null when it may run.
export async function guardApi(request, env) {
  if (request.method === 'OPTIONS') return null;
  const mcp = new URL(request.url).pathname === '/mcp';
  const stop = (status, error, message) => new Response(JSON.stringify(mcp
    ? { jsonrpc: '2.0', id: null, error: { code: -32000, message } }
    : { error, message }), {
    status, headers: {
      'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store', 'x-content-type-options': 'nosniff',
      'access-control-allow-origin': '*', 'access-control-expose-headers': 'retry-after', 'retry-after': '60'
    }
  });
  if (!env.API_LIMIT) return stop(503, 'unavailable', 'Rate limiting is not configured.');
  const { success } = await env.API_LIMIT.limit({ key: visitorKey(request) });
  return success ? null : stop(429, 'rate_limited', `Limit is ${API_LIMIT_PER_MINUTE} requests a minute. Try again in a minute.`);
}

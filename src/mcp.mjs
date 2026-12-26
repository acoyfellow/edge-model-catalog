import { dissect, dissectGguf, DissectError, MEASURED, trainabilityV1, band } from './dissect.mjs';

const PROTOCOL_VERSION = '2025-03-26';
const SERVER_INFO = { name: 'edge-model-catalog', version: '1.0.0' };

const CORS = {
  'access-control-allow-origin': '*',
  'access-control-allow-methods': 'GET, POST, OPTIONS',
  'access-control-allow-headers': 'content-type, accept, mcp-session-id',
  'x-content-type-options': 'nosniff'
};

const TOOLS = [
  {
    name: 'dissect',
    description: 'Inspect any public Hugging Face safetensors or GGUF model over HTTP Range (zero tensor downloads). Returns Cloudflare Durable Object layout (60 MiB slices), weight health (scanned or estimated), pruning potential, .lobe fit, and explicit provenance tags (measured | scanned | estimated | not_audited).',
    inputSchema: {
      type: 'object',
      properties: {
        repo: { type: 'string', description: 'Hugging Face repo ID, e.g. LiquidAI/LFM2-1.2B or bartowski/SmolLM2-135M-Instruct-GGUF' },
        gguf: { type: 'string', description: 'Optional specific .gguf filename inside the repo' }
      },
      required: ['repo'],
      additionalProperties: false
    }
  },
  {
    name: 'compare',
    description: 'Compare two public Hugging Face models side by side on Durable Object count, hops/token, estimated or measured ms/token, packed R2 size, peak RAM, weight health, and .lobe fit, with explicit provenance per field.',
    inputSchema: {
      type: 'object',
      properties: {
        repo_a: { type: 'string', description: 'First Hugging Face repo ID' },
        repo_b: { type: 'string', description: 'Second Hugging Face repo ID' },
        gguf_a: { type: 'string', description: 'Optional .gguf filename for repo_a' },
        gguf_b: { type: 'string', description: 'Optional .gguf filename for repo_b' }
      },
      required: ['repo_a', 'repo_b'],
      additionalProperties: false
    }
  },
  {
    name: 'list_verified',
    description: 'List the 15 weight-xray scanned models (with SHA-256 receipt and audit_status) and the 4 measured Durable Object inference runs.',
    inputSchema: {
      type: 'object',
      properties: {
        status: { type: 'string', enum: ['PASS', 'WARN', 'FAIL'], description: 'Optional filter by overall weight-xray status' },
        audit_status: { type: 'string', enum: ['ok', 'health_only', 'unsupported_layout'], description: 'Optional filter by dead-neuron audit status' }
      },
      additionalProperties: false
    }
  }
];

const jsonRes = (body, status = 200) => new Response(JSON.stringify(body), {
  status,
  headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store', ...CORS }
});

const rpcOk = (id, result) => jsonRes({ jsonrpc: '2.0', id, result });
const rpcErr = (id, code, message, status = 200) => jsonRes({ jsonrpc: '2.0', id, error: { code, message } }, status);

function summarizeForCompare(d) {
  const a = d.anatomy;
  return {
    repo: d.repo,
    file: d.file || null,
    verified: d.verified,
    provenance: d.provenance,
    type: a?.type ?? null,
    total_params: a?.total_params ?? null,
    active_params_per_token: a?.active_params_per_token ?? null,
    packed_mib: a?.packed?.mib ?? null,
    durable_objects: a?.durable_objects ?? null,
    hops_per_token: a?.hops_per_token ?? null,
    ms_per_token: a?.measured?.ms_per_token ?? a?.ms_per_token ?? null,
    ms_provenance: a?.measured ? 'measured' : 'estimated',
    est_peak_ram_mib: a?.est_peak_ram_mib ?? null,
    cold_wake_s: a?.cold_wake_s ?? null,
    health_status: d.health?.overall_status ?? null,
    trainability_score: d.health?.trainability?.score ?? null,
    lobe_fits: d.lobe?.fits ?? null,
    lobe_loads_today: d.lobe?.loads_today ?? false
  };
}

async function runTool(name, args, { table, fetcher }) {
  if (name === 'dissect') {
    const repo = args?.repo;
    const gguf = args?.gguf;
    return gguf
      ? await dissectGguf(repo, gguf, { fetcher })
      : await dissect(repo, { table, fetcher });
  }
  if (name === 'compare') {
    const [a, b] = await Promise.all([
      args?.gguf_a ? dissectGguf(args.repo_a, args.gguf_a, { fetcher }) : dissect(args?.repo_a, { table, fetcher }),
      args?.gguf_b ? dissectGguf(args.repo_b, args.gguf_b, { fetcher }) : dissect(args?.repo_b, { table, fetcher })
    ]);
    const sa = summarizeForCompare(a);
    const sb = summarizeForCompare(b);
    return {
      a: sa,
      b: sb,
      delta_b_minus_a: {
        durable_objects: (sb.durable_objects ?? 0) - (sa.durable_objects ?? 0),
        hops_per_token: (sb.hops_per_token ?? 0) - (sa.hops_per_token ?? 0),
        ms_per_token: (sb.ms_per_token ?? 0) - (sa.ms_per_token ?? 0),
        packed_mib: Math.round(((sb.packed_mib ?? 0) - (sa.packed_mib ?? 0)) * 10) / 10
      }
    };
  }
  if (name === 'list_verified') {
    let models = table.models.map((m) => {
      const s = trainabilityV1(m);
      return {
        repo: m.repo,
        kind: m.kind,
        overall_status: m.overall_status,
        audit_status: m.audit_status,
        provenance: {
          health: 'scanned',
          prune: m.audit_status === 'ok' ? 'scanned' : 'not_audited',
          measured_run: MEASURED[m.repo.toLowerCase()] ? 'measured' : null
        },
        trainability_score: s.score,
        trainability_band: band(s.score),
        exact_dead_pct: m.exact_dead_pct,
        network_mb_downloaded: m.network_mb_downloaded
      };
    });
    if (args?.status) models = models.filter((m) => m.overall_status === args.status);
    if (args?.audit_status) models = models.filter((m) => m.audit_status === args.audit_status);
    return {
      schema_version: table.schema_version,
      tool: table.tool,
      sha256: table.sha256,
      sha256_basis: table.sha256_basis || null,
      scanned_count: models.length,
      scanned_models: models,
      measured_runs: Object.entries(MEASURED).map(([repo, m]) => ({ repo, provenance: 'measured', ...m }))
    };
  }
  throw new DissectError(404, 'unknown_tool', `Unknown tool: ${name}`);
}

export async function handleMcp(request, deps = {}) {
  if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: CORS });
  if (request.method === 'GET') {
    return jsonRes({
      ...SERVER_INFO,
      protocolVersion: PROTOCOL_VERSION,
      transport: 'streamable-http',
      endpoint: '/mcp',
      tools: TOOLS.map((t) => ({ name: t.name, description: t.description }))
    });
  }
  if (request.method !== 'POST') return jsonRes({ error: 'method_not_allowed', message: 'Use GET or POST.' }, 405);

  let msg;
  try { msg = await request.json(); }
  catch { return rpcErr(null, -32700, 'Parse error: invalid JSON.', 400); }

  if (!msg || msg.jsonrpc !== '2.0' || typeof msg.method !== 'string') {
    return rpcErr(msg?.id ?? null, -32600, 'Invalid JSON-RPC 2.0 request.', 400);
  }

  const id = msg.id ?? null;
  if (msg.method === 'notifications/initialized') return new Response(null, { status: 202, headers: CORS });
  if (msg.method === 'initialize') {
    return rpcOk(id, { protocolVersion: PROTOCOL_VERSION, capabilities: { tools: {} }, serverInfo: SERVER_INFO });
  }
  if (msg.method === 'ping') return rpcOk(id, {});
  if (msg.method === 'tools/list') return rpcOk(id, { tools: TOOLS });
  if (msg.method === 'tools/call') {
    const name = msg.params?.name;
    const args = msg.params?.arguments || {};
    try {
      const result = await runTool(name, args, { table: deps.table, fetcher: deps.fetcher });
      return rpcOk(id, {
        content: [{ type: 'text', text: JSON.stringify(result, null, 2) }],
        structuredContent: result
      });
    } catch (e) {
      const message = e instanceof DissectError ? `${e.code}: ${e.message}` : String(e?.message || e);
      return rpcOk(id, {
        isError: true,
        content: [{ type: 'text', text: message }]
      });
    }
  }
  return rpcErr(id, -32601, `Method not found: ${msg.method}`);
}

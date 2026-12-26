import { dissect, dissectGguf } from './dissect.mjs';

const REPO_TO_WAI = {
  'openai/gpt-oss-20b': '@cf/openai/gpt-oss-20b',
  'meta-llama/llama-3.2-3b-instruct': '@cf/meta/llama-3.2-3b-instruct',
  'unsloth/llama-3.2-3b-instruct': '@cf/meta/llama-3.2-3b-instruct',
  'ibm-granite/granite-4.0-h-micro': '@cf/ibm-granite/granite-4.0-h-micro',
  'qwen/qwen3-30b-a3b': '@cf/qwen/qwen3-30b-a3b-fp8',
  'qwen/qwen3-30b-a3b-fp8': '@cf/qwen/qwen3-30b-a3b-fp8',
  'meta-llama/llama-3.2-1b-instruct': '@cf/meta/llama-3.2-1b-instruct',
  'unsloth/llama-3.2-1b-instruct': '@cf/meta/llama-3.2-1b-instruct'
};

export function lookupWorkersAi(repo, bench) {
  if (!repo || !bench?.models) return null;
  const id = REPO_TO_WAI[String(repo).trim().toLowerCase()];
  if (!id || !bench.models[id]) return null;
  const m = bench.models[id];
  return {
    model_id: id,
    status: m.status,
    price_in_per_m: m.price_in_per_m ?? null,
    price_out_per_m: m.price_out_per_m ?? null,
    median_decode_ms_per_tok: m.summary?.median_decode_ms_per_tok ?? null,
    median_ttft_ms: m.summary?.median_ttft_ms ?? null,
    provenance: m.status === 'live' ? 'measured' : 'recorded_deprecated'
  };
}

export function placementVerdict(d, bench) {
  const a = d.anatomy;
  const wai = lookupWorkersAi(d.repo, bench);
  const doInfo = a ? {
    durable_objects: a.durable_objects,
    hops_per_token: a.hops_per_token,
    ms_per_token: a.measured?.ms_per_token ?? a.ms_per_token,
    ms_provenance: a.measured ? 'measured' : 'estimated',
    packed_mib: a.packed.mib,
    est_peak_ram_mib: a.est_peak_ram_mib,
    cold_wake_s: a.cold_wake_s,
    idle_usd_per_mo: 0,
    lobe_fits: d.lobe?.fits ?? false,
    lobe_loads_today: d.lobe?.loads_today ?? false
  } : null;

  let where = 'durable_objects';
  let label = 'Durable Objects';
  let reason = 'Not hosted on Workers AI. Pin quantized weights in R2 ($0/mo idle).';

  if (wai?.status === 'live') {
    where = 'workers_ai';
    label = 'Workers AI';
    reason = `Live on ${wai.model_id} (${wai.median_decode_ms_per_tok} ms/tok, $${wai.price_out_per_m}/M out) — faster and cheaper than ${doInfo?.durable_objects ?? '?'} Durable Objects.`;
  } else if (wai?.status === 'deprecated_or_error') {
    where = 'durable_objects';
    label = 'Durable Objects';
    reason = `${wai.model_id} is deprecated on Workers AI. Durable Objects keep weights pinned in R2 (${doInfo?.durable_objects ?? '?'} DOs, $0/mo idle).`;
  } else if (d.lobe?.loads_today && doInfo) {
    where = 'durable_objects_lobe';
    label = 'Durable Objects + .lobe';
    reason = `Measured ${doInfo.ms_per_token} ms/tok on ${doInfo.durable_objects} DOs ($0/mo idle); published .lobe cartridges load today.`;
  } else if (doInfo) {
    reason = `Not hosted on Workers AI. Fits ${doInfo.durable_objects} Durable Objects (${doInfo.packed_mib} MiB in R2, ~${doInfo.ms_per_token} ms/tok, $0/mo idle).`;
  }

  return {
    repo: d.repo,
    file: d.file || null,
    verified: d.verified,
    provenance: d.provenance,
    type: a?.type ?? null,
    total_params: a?.total_params ?? null,
    active_params_per_token: a?.active_params_per_token ?? null,
    health_status: d.health?.overall_status ?? null,
    trainability_score: d.health?.trainability?.score ?? null,
    durable_objects: doInfo,
    workers_ai: wai,
    recommendation: { where, label, reason }
  };
}

export async function compareRepos({ repoA, repoB, ggufA, ggufB }, { table, bench, fetcher }) {
  const [da, db] = await Promise.all([
    ggufA ? dissectGguf(repoA, ggufA, { fetcher }) : dissect(repoA, { table, fetcher }),
    ggufB ? dissectGguf(repoB, ggufB, { fetcher }) : dissect(repoB, { table, fetcher })
  ]);
  const a = placementVerdict(da, bench);
  const b = placementVerdict(db, bench);
  return {
    a,
    b,
    delta_b_minus_a: {
      durable_objects: (b.durable_objects?.durable_objects ?? 0) - (a.durable_objects?.durable_objects ?? 0),
      hops_per_token: (b.durable_objects?.hops_per_token ?? 0) - (a.durable_objects?.hops_per_token ?? 0),
      ms_per_token: (b.durable_objects?.ms_per_token ?? 0) - (a.durable_objects?.ms_per_token ?? 0),
      packed_mib: Math.round(((b.durable_objects?.packed_mib ?? 0) - (a.durable_objects?.packed_mib ?? 0)) * 10) / 10
    }
  };
}

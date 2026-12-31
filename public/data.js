// Catalog: edge-model-catalog.md tables 3.A + 3.B. 30 MiB per DO, KV int8 @4k, native format (q4, ternary t2).
// name, short, type, params B, active B, weights MiB, DOs, hops, cold s, s/tok as-built, s/tok optimised, tok/s @b16, $/1M b1 session, $/1M b16 session
window.CATALOG = [
['Nemotron-Cascade-3-30B-A3B','Nemotron 30B','moe',31.58,3.23,16940,665,54,31.0,1.61,.347,13.5,1.98,.65],
['Qwen3-30B-A3B','Qwen3 30B','moe',30.53,3.04,16379,637,98,30.0,2.74,.517,16.8,2.73,.61],
['Qwen3-Next-80B-A3B','Qwen3 Next','moe',79.67,3.56,42741,1597,98,77.6,2.80,.555,14.1,3.98,.90],
['gpt-oss-20b','gpt-oss 20b','moe',20.91,3.61,11220,431,50,20.6,1.48,.319,16.2,1.66,.60],
['ERNIE-4.5-21B-A3B','ERNIE 21B','moe',21.83,3.35,11708,495,57,21.5,1.63,.326,13.8,1.92,.61],
['SmallThinker-21B-A3B','SmThinker 21B','moe',21.51,3.33,11537,483,106,21.2,2.99,.578,13.7,2.59,.63],
['DeepSeek-V2-Lite-16B-A2.4B','DeepSeek Lite','moe',15.71,2.45,8426,349,56,15.6,1.57,.301,16.1,1.62,.45],
['Moonlight-16B-A3B','Moonlight','moe',15.96,2.58,8562,353,56,15.8,1.57,.301,16.0,1.64,.47],
['Ling-mini-2.0-16B-A1.4B','Ling mini','moe',16.26,1.11,8720,356,41,16.1,1.12,.201,41.9,1.22,.25],
['Granite-4.0-H-Small-32B-A9B','Granite Small','moe',32.21,8.80,17277,729,121,31.6,3.51,.722,7.3,4.18,1.38],
['Granite-4.0-H-Tiny-7B-A1B','Granite Tiny','moe',6.94,1.47,3722,204,81,7.1,2.22,.401,17.4,1.58,.31],
['LFM2-8B-A1B','LFM2 8B','moe',8.34,1.56,4474,184,49,8.4,1.38,.268,18.7,1.07,.30],
['OLMoE-1B-7B-0125','OLMoE 7B','moe',6.92,1.18,3712,149,34,7.1,.96,.184,44.3,.88,.24],
['SmallThinker-4B-A0.6B','SmThinker 4B','moe',4.27,.86,2290,139,66,4.5,1.78,.308,24.0,1.03,.20],
['Jamba-Mini-52B-A12B','Jamba Mini','moe',51.57,11.84,27664,1159,82,50.4,2.44,.526,8.3,3.95,1.73],
['Qwen3-0.6B','Qwen3 0.6B','dense',.75,.60,403,35,30,1.1,.84,.162,62.5,.46,.13],
['Qwen3-1.7B','Qwen3 1.7B','dense',2.03,1.72,1090,69,58,2.3,1.61,.296,29.5,.95,.28],
['Qwen3-4B-2507','Qwen3 4B','dense',4.02,4.02,2158,116,73,4.3,2.06,.399,17.5,1.62,.59],
['Qwen3-8B','Qwen3 8B','dense',8.19,7.57,4394,169,74,8.3,2.16,.448,12.4,2.34,1.02],
['PaCoRe-8B','PaCoRe 8B','dense',8.19,7.57,4394,169,74,8.3,2.16,.448,12.4,2.34,1.02],
['Gemma-3-270M','Gemma 270M','dense',.27,.27,144,7,4,.8,.12,.029,79.8,.11,.05],
['Gemma-3-1B','Gemma 1B','dense',1.00,1.00,536,24,18,1.3,.57,.135,19.0,.44,.20],
['Gemma-3-4B','Gemma 4B','dense',3.88,3.88,2082,82,69,4.1,2.01,.416,11.4,1.50,.59],
['Llama-3.2-1B','Llama 1B','dense',1.24,1.24,663,38,33,1.5,.93,.178,35.3,.59,.20],
['Llama-3.2-3B','Llama 3B','dense',3.21,3.21,1723,93,57,3.5,1.61,.312,22.3,1.28,.47],
['Phi-4-mini','Phi-4 mini','dense',3.84,3.84,2058,108,65,4.1,1.84,.356,19.5,1.49,.55],
['SmolLM3-3B','SmolLM3 3B','dense',3.08,3.08,1650,78,73,3.3,2.09,.416,14.4,1.37,.48],
['Ministral-3-3B','Ministral 3B','dense',3.43,3.43,1839,87,53,3.7,1.52,.302,21.8,1.27,.49],
['SmolLM2-135M','SmolLM2 135M','dense',.13,.13,72,6,5,.8,.15,.031,59.3,.09,.05],
['SmolLM2-360M','SmolLM2 360M','dense',.36,.36,194,13,12,.8,.36,.079,45.2,.22,.09],
['LFM2-350M','LFM2 350M','hybrid',.35,.35,190,11,9,.8,.28,.063,50.1,.19,.08],
['LFM2-700M','LFM2 700M','hybrid',.74,.74,398,19,17,1.1,.53,.127,26.4,.37,.15],
['LFM2-1.2B','LFM2 1.2B','hybrid',1.17,1.17,628,36,33,1.5,.93,.180,24.9,.58,.20],
['LFM2-2.6B','LFM2 2.6B','hybrid',2.57,2.57,1378,64,61,2.8,1.75,.351,11.1,1.15,.44],
['Granite-4.0-H-350M','Granite 350M','hybrid',.34,.34,183,10,8,.8,.25,.058,35.9,.17,.09],
['Granite-4.0-H-1B','Granite 1B','hybrid',1.46,1.46,784,44,41,1.8,1.24,.279,23.4,.81,.26],
['Granite-4.0-H-Micro-3B','Granite Micro','hybrid',3.19,3.19,1712,85,81,3.4,2.31,.455,11.1,1.48,.52],
['Falcon-H1-0.5B','Falcon-H1 .5B','hybrid',.52,.49,280,15,14,.9,.43,.097,36.8,.28,.11],
['Falcon-H1-1.5B-Deep','Falcon-H1 1.5','hybrid',1.55,1.47,834,38,35,1.9,1.10,.261,23.1,.75,.29],
['Falcon-H1-3B','Falcon-H1 3B','hybrid',3.15,2.98,1689,73,66,3.4,1.91,.387,17.4,1.29,.45],
['Falcon-H1-7B','Falcon-H1 7B','hybrid',7.59,7.19,4069,149,90,7.7,2.64,.556,9.7,2.40,1.01],
['Jamba-Reasoning-3B','Jamba 3B','hybrid',3.20,3.03,1715,63,58,3.5,1.70,.358,11.8,1.21,.48],
['BitNet-b1.58-2B4T','BitNet 2B4T','ternary',2.41,2.41,673,37,31,1.6,1.44,.255,35.3,.79,.29],
['Falcon3-1B-1.58bit','Falcon3 1B','ternary',1.67,1.40,558,29,20,1.4,.87,.153,67.8,.49,.18],
['Falcon3-3B-1.58bit','Falcon3 3B','ternary',3.23,2.82,1010,61,46,2.2,1.57,.262,29.0,.91,.32],
['Falcon3-7B-1.58bit','Falcon3 7B','ternary',7.46,7.05,2018,101,58,4.0,2.18,.371,15.6,1.65,.71],
['Falcon3-10B-1.58bit','Falcon3 10B','ternary',10.31,9.90,2697,137,82,5.2,3.09,.524,11.1,2.31,.99],
['Spectra-TriLM-1.5B','TriLM 1.5B','ternary',1.52,1.41,423,29,26,1.1,1.08,.188,43.4,.54,.20],
['Spectra-TriLM-3.9B','TriLM 3.9B','ternary',3.99,3.84,1045,67,62,2.2,2.18,.364,31.5,1.20,.45],
['bitnet_b1_58-3B','1bitLLM 3B','ternary',3.32,3.32,823,55,53,1.8,1.87,.314,36.9,1.03,.40],
['Llama3-8B-1.58','Llama3 8B 1.58','ternary',8.03,7.50,2228,117,66,4.4,2.42,.409,14.6,1.81,.76]
].map((r, i) => ({ i, name: r[0], short: r[1], type: r[2], params: r[3], active: r[4], mib: r[5], dos: r[6], hops: r[7], cold: r[8], built: r[9], sec: r[10], agg: r[11], usd: r[12], usd16: r[13] }));

// Receipts E5, E2 (stacked), E2_wave2. avg = decode ms / tokens. The 13-pair harness logged decode / (tokens - 1), so its median eff_avg (669.93, 1025.67, 573.37)
// is rescaled by (n-1)/n to match. med = median step, only recorded on the 13-pair runs (median of 5 runs).
window.STAIRS = {
P2: { steps: [
  { avg: 1931.9, t: 'Coordinator star', n: 'E5, 1,502 DOs, EWR' },
  { avg: 936.45, t: 'Chain of 13', n: 'E5, 1,502 DOs, EWR' },
  { avg: 1020.72, t: 'Stacked, chain + draft 4', n: 'E2, 1,502 DOs, EWR' },
  { avg: 646.83, med: 610, t: '13 pairs at 60 MiB', n: 'E2, 1,489 DOs, IAD' }],
  say: 'Prompt: "Why is the sky blue?" Average drops from 1,932 to 647 ms per token (about 3× faster on the exact same prompt).' },
P1: { steps: [
  { avg: 2774.57, t: 'Coordinator star', n: 'E5, 1,502 DOs, EWR' },
  { avg: 1201.71, t: 'Chain of 13', n: 'E5, 1,502 DOs, EWR' },
  { avg: 900.14, t: 'Stacked, chain + draft 4', n: 'E2, 1,502 DOs, EWR' },
  { avg: 879.15, med: 588, t: '13 pairs at 60 MiB', n: 'E2, 1,489 DOs, IAD' }],
  say: 'Prompt: "Capital of France." The answer is only 7 tokens, so one slow step pulls the average to 879 ms even though the median step is 588 ms.' },
P6: { steps: [
  { avg: 690.88, t: 'Stacked, chain + draft 4', n: 'E2, 1,502 DOs, EWR' },
  { avg: 676.73, t: 'Stacked, chain + draft 3', n: 'E2, 1,502 DOs, EWR' },
  { avg: 569, t: 'Stacked, star + draft 3', n: 'E2, 1,502 DOs, EWR' },
  { avg: 568.86, med: 407, t: '13 pairs at 60 MiB', n: 'E2, 1,489 DOs, IAD' }],
  say: 'Prompt: a Python code edit. Average stays at 569 ms, while the median step drops to 407 ms and the best run hits 397 ms. The last setup generated 127 tokens instead of 64.' }
};

// Warm runs, p50 decode ms per token, in the order they ran.
const cyc = (a) => Array.from({ length: 20 }, (_, i) => a[i % a.length]);
window.RUNS = [
{ id: 'nemotron', name: 'Nemotron 30B', max: 700, p: cyc(['P1','P2','P5','P6-edit']),
  v: [617,672.5,663,434,588,610,592.5,401,601.5,580.5,586.5,459,579,592,564,397,569.5,614,591.5,407],
  facts: [['Where it ran','Cloudflare edge (IAD)'],['Durable Objects','1,489'],['Fastest median','397 ms (run 16)'],['Average on that run','562 ms/tok'],['Rerun on 31 Dec','3 of 3 answers complete, 1.2 to 9.2 s/tok'],['Quality checks','20 of 20 pass'],['Token match','Not tested yet'],['OOM crashes','0']] },
{ id: 'gemma', name: 'Gemma 270M', max: 150, p: cyc(['P1','P2','P5']),
  v: [65,65,65,65,65,65,65,66,64,65,65,64,82,65,64,65,64,65,65,65],
  facts: [['Where it ran','Local workerd'],['Durable Objects','7'],['Warm median','65 ms/tok'],['Matches llama.cpp','50 of 50 tokens in sequence'],['17 × 23','Says 17. So does llama.cpp'],['Largest DO','58.13 MiB of Wasm'],['OOM crashes','0']] },
{ id: 'lfm2', name: 'LFM2 1.2B', max: 150, p: cyc(['P1','P2','P3','P5']),
  v: [87,80,104,85,94,107,68,95,87,102,89,81,82,90,108,100,100,95,115,86],
  facts: [['Where it ran','Local workerd'],['Durable Objects','19'],['Warm median','90 ms/tok'],['Matches llama.cpp','57 of 57 tokens'],['MMLU-mini','90.63%, 29 of 32'],['GSM8K, 8 items','5 right, llama.cpp got 3'],['OOM crashes','0']] },
{ id: 'bitnet', name: 'BitNet 2B4T', max: 150, p: cyc(['P1','P2','P3','P5']),
  v: [107,99,58,91,90,98,120,99,96,72,97,79,83,76,87,80,90,141,113,103],
  facts: [['Where it ran','Local workerd'],['Durable Objects','17'],['Warm median','96 ms/tok'],['First checks','68–73 ms/tok'],['Matches llama.cpp','52 of 52 tokens'],['GSM8K, 8 items','4 right, same as llama.cpp'],['MMLU-mini','84.38%, llama.cpp 87.5%'],['OOM crashes','0']] }
];

// Did it generate text? [cpu|gpu, tokens/s in llama.cpp, 1 = also runs on deployed Durable Objects]. Receipt: catalog-51-runs-2026-12-31.json
window.RAN = {"Nemotron-Cascade-3-30B-A3B": ["gpu", 204.32, 1], "Qwen3-30B-A3B": ["gpu", 191.65, 0], "Qwen3-Next-80B-A3B": ["gpu", 143.53, 0], "gpt-oss-20b": ["gpu", 210.17, 0], "ERNIE-4.5-21B-A3B": ["gpu", 208.6, 0], "SmallThinker-21B-A3B": ["gpu", 176.44, 0], "DeepSeek-V2-Lite-16B-A2.4B": ["gpu", 235.86, 0], "Moonlight-16B-A3B": ["gpu", 207.94, 0], "Ling-mini-2.0-16B-A1.4B": ["gpu", 416.58, 0], "Granite-4.0-H-Small-32B-A9B": ["gpu", 104.43, 0], "Granite-4.0-H-Tiny-7B-A1B": ["cpu", 28.65, 0], "LFM2-8B-A1B": ["cpu", 33.31, 0], "OLMoE-1B-7B-0125": ["cpu", 41.66, 0], "SmallThinker-4B-A0.6B": ["cpu", 53.24, 0], "Jamba-Mini-52B-A12B": ["gpu", 110.48, 0], "Qwen3-0.6B": ["cpu", 73.73, 0], "Qwen3-1.7B": ["cpu", 28.65, 0], "Qwen3-4B-2507": ["cpu", 13.18, 0], "Qwen3-8B": ["cpu", 7.27, 0], "PaCoRe-8B": ["cpu", 5.29, 0], "Gemma-3-270M": ["cpu", 108.37, 0], "Gemma-3-1B": ["cpu", 36.17, 0], "Gemma-3-4B": ["cpu", 13.03, 0], "Llama-3.2-1B": ["cpu", 40.77, 0], "Llama-3.2-3B": ["cpu", 15.98, 0], "Phi-4-mini": ["cpu", 12.57, 0], "SmolLM3-3B": ["cpu", 17.01, 0], "Ministral-3-3B": ["cpu", 13.41, 0], "SmolLM2-135M": ["cpu", 220.79, 0], "SmolLM2-360M": ["cpu", 95.36, 0], "LFM2-350M": ["cpu", 151.69, 0], "LFM2-700M": ["cpu", 72.29, 0], "LFM2-1.2B": ["cpu", 44.08, 0], "LFM2-2.6B": ["cpu", 19.05, 0], "Granite-4.0-H-350M": ["cpu", 119.42, 0], "Granite-4.0-H-1B": ["cpu", 30.75, 0], "Granite-4.0-H-Micro-3B": ["cpu", 15.93, 0], "Falcon-H1-0.5B": ["cpu", 73.57, 0], "Falcon-H1-1.5B-Deep": ["cpu", 25.34, 0], "Falcon-H1-3B": ["cpu", 15.72, 0], "Falcon-H1-7B": ["cpu", 7.2, 0], "Jamba-Reasoning-3B": ["cpu", 9.87, 0], "BitNet-b1.58-2B4T": ["cpu", 23.54, 1], "Falcon3-1B-1.58bit": ["cpu", 38.53, 0], "Falcon3-3B-1.58bit": ["cpu", 21.12, 0], "Falcon3-7B-1.58bit": ["cpu", 14.52, 0], "Falcon3-10B-1.58bit": ["cpu", 9.49, 0], "Spectra-TriLM-1.5B": ["cpu", 63.46, 0], "Spectra-TriLM-3.9B": ["cpu", 28.13, 0], "bitnet_b1_58-3B": ["cpu", 6.44, 0], "Llama3-8B-1.58": ["cpu", 14.48, 0]};

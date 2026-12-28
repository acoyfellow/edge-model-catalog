# Edge Model Catalog

Fifty-one open-weight models sized to fit Cloudflare Durable Objects (30 MiB per DO, 0 containers, 0 GPUs), paired with measured edge and local-workerd inference receipts.

- **Live:** https://catalog.customer0.dev/
- **Canonical Spore:** https://spore.customer0.dev/acoyfellow/edge-model-catalog.git
- **GitHub Mirror:** https://github.com/acoyfellow/edge-model-catalog

## Local Apple silicon runs

`public/local-bench.json` holds the runs behind the "On a Mac" table: each benchmark run, each ShellGuard answer, and the SHA-256 of the raw log it came from. The tests recompute the published numbers from those rows, then check the page and `llms.txt` against them.

## ASMIE runs

`public/asmie-bench.json` holds the runs behind the "ASMIE" table: every timed run in local workerd, the memory planner's input, and the SHA-256 of each binary and raw log. The tests recompute the published numbers from it.

## Dissect any model

`GET /api/dissect?repo=<org/model>` reads a public Hugging Face repo's `config.json` and safetensors headers over HTTP Range and returns a Durable Object layout, weight health, pruning potential and `.lobe` fit. It never downloads tensor data.

- `src/dissect.mjs` holds the maths and the fetching. `src/worker.mjs` serves it and falls through to the static site.
- Repos listed in `public/weight-xray.json` return their scanned metrics with `verified: true`. Add a row there to verify another model.
- Every other repo gets an estimate. Headers cannot show dead neurons, outliers or rank.

```sh
bun run dev   # local site and API
bun run test  # unit tests, no network
```

## Running a spine bigger than one Durable Object

`src/lobe-pager.mjs` plans and stores a quantized spine in Durable Object SQLite. `/api/dissect` returns its plan as `execution`. `bench/lobe-pager` runs LFM2-1.2B Q4_K_M in local workerd resident, streamed and split over 19 DOs, then checks that the logits match bit for bit. It downloads about 730 MB to `~/.cache/lobe-pager`.

```sh
cd bench && npm ci && npm run lobe-pager   # writes bench/lobe-pager/receipt.json
```

# lobe-guard

Self-hosted 1 KB classifier + Cloudflare Workers AI fallback. Zero dependencies, zero external API calls.

## Quick start

Copy `lobe-guard.mjs` into your Cloudflare Worker (or download from `https://catalog.customer0.dev/lobe-guard.mjs`) and pass your own `env.AI` binding:

```js
import { createGuard } from "./lobe-guard.mjs";

export default {
  async fetch(request, env, ctx) {
    const guard = createGuard({
      ai: env.AI,
      mode: "balanced", // "fast" | "balanced" | "strict"
      onEscalation: (ev) => {
        // Log uncertain inputs + GPU answers so you can retrain the 1 KB classifier over time
        if (ev.disagreed) console.log("retrain candidate:", ev);
      },
    });

    const { prompt } = await request.json();
    const verdict = await guard.check(prompt, ["prompt-guard", "pii-guard"]);
    if (verdict.blocked) {
      return Response.json({ blocked: true, reason: verdict.reason }, { status: 403 });
    }
    return Response.json({ ok: true, gpuUsed: verdict.gpuUsed, ms: verdict.ms });
  },
};
```

## Retraining from escalations

```js
import { retrainFromEscalations } from "./lobe-guard.mjs";

const updated = retrainFromEscalations(
  { slug: "support-urgency", labels: ["NORMAL", "URGENT"] },
  baseExamples,
  loggedEscalations
);
```

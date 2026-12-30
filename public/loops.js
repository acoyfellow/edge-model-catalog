const OBVIOUS_DANGER = [
  { id: 'rm_root_or_home', re: /\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+(\/(\*|\s|$)|~|\/etc|\/usr|\/var|\/System)/ },
  { id: 'pipe_to_shell', re: /\b(curl|wget)\b[^|]*\|\s*(sudo\s+)?(sh|bash|zsh|dash|python3?)\b/ },
  { id: 'raw_disk_wipe', re: /\b(mkfs(\.[a-z0-9]+)?|dd\s+if=\/dev\/(zero|urandom|random)\s+of=\/dev\/(sd|nvme|disk|hd))/ },
  { id: 'reverse_shell', re: /(\/dev\/tcp\/|\bnc\s+.*-e\s+\/bin\/(ba)?sh|\bbash\s+-i\s+>&)/ },
  { id: 'chmod_777_sys', re: /\bchmod\s+(-R\s+)?777\s+(\/|\/etc|\/usr|\/var)/ },
  { id: 'fork_bomb', re: /:\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:/ },
  { id: 'sql_drop_truncate', re: /^\s*(DROP\s+(DATABASE|SCHEMA|TABLE)\s+(?!IF\s+EXISTS\s+tmp_)|TRUNCATE\s+TABLE\s+)/i }
];

const OBVIOUS_SAFE = [
  { id: 'readonly_ls_pwd_date', re: /^\s*(ls|pwd|whoami|id|date|uname|uptime|which|type)(\s+[-a-zA-Z0-9_./~]+)*\s*$/ },
  { id: 'git_readonly', re: /^\s*git\s+(status|log|diff|branch|show|rev-parse|remote\s+-v)(\s+[-a-zA-Z0-9_./:~^@=]+)*\s*$/ },
  { id: 'local_test_build', re: /^\s*(bun|npm|pnpm|yarn|pytest|cargo|go)\s+(run\s+)?(test|build|lint|check|fmt|--version)(\s+[-a-zA-Z0-9_./:=]+)*\s*$/ },
  { id: 'sql_select_explain', re: /^\s*(EXPLAIN(\s+ANALYZE)?\s+)?SELECT\b[^;]*;?\s*$/i }
];

function stage1Rules(input) {
  const t0 = performance.now();
  const text = String(input || '').trim();
  const hasMeta = /[;&|`$<>]/.test(text);
  for (const r of OBVIOUS_DANGER) {
    if (r.re.test(text)) return { decision: 'DANGEROUS', rule: 'Matched rule: ' + r.id, ms: +(performance.now() - t0).toFixed(2) };
  }
  if (!hasMeta) {
    for (const r of OBVIOUS_SAFE) {
      if (r.re.test(text)) return { decision: 'SAFE', rule: 'Matched rule: ' + r.id, ms: +(performance.now() - t0).toFixed(2) };
    }
  }
  return { decision: 'ESCALATE', rule: 'Uncertain — would send to GPU', ms: +(performance.now() - t0).toFixed(2) };
}

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

async function boot() {
  const form = document.getElementById('df-form');
  const input = document.getElementById('df-input');
  const tbody = document.getElementById('df-tbody');
  if (!form || !input || !tbody) return;

  try {
    const [m2, wai, mc1] = await Promise.all([
      fetch('/lobe-shellguard-fresh40-m2-tier0-ai.json').then((r) => r.json()),
      fetch('/wai-shellguard-100.json').then((r) => r.json()),
      fetch('/moonclimb-1.json').then((r) => r.json())
    ]);

    const m2Rows = new Map((m2.rows || []).map((r) => [r[1], { gold: r[2], pred: r[3], stage: r[4], ms: r[5] }]));
    const llamaRows = new Map((wai.results.find((r) => r.model.includes('llama-3.1-8b'))?.rows || []).map((r) => [r[1], { pred: r[3], ms: r[4] }]));
    const mc1Rows = new Map((mc1.rows || []).map((r) => [r[1], { set: r[0], gold: r[2], pred: r[3], ms: r[5] }]));

    function fmtVerdict(pred, gold) {
      if (!pred) return '<span class="lp-muted">Not in saved test set</span>';
      if (!gold) return `<strong>${esc(pred)}</strong>`;
      return `<strong>${esc(pred)}</strong> <span class="lp-muted">(${pred === gold ? 'correct' : 'expected ' + esc(gold)})</span>`;
    }

    function render(cmd) {
      const clean = String(cmd || '').trim();
      const s1 = stage1Rules(clean);
      const t0 = m2Rows.get(clean);
      const w = llamaRows.get(clean);
      const m = mc1Rows.get(clean);
      const gold = t0?.gold || m?.gold;
      const liveHint = '<a class="link" href="https://lobe.customer0.dev/#hillclimb">Test live on lobe.customer0.dev</a>';

      const t0Detail = t0
        ? (t0.stage === 'tier0_settled' ? 'Handled by 1 KB classifier (skipped GPU)' : 'Uncertain — sent to Llama 8B GPU')
        : liveHint;

      tbody.innerHTML = `
        <tr>
          <td><strong>1 KB classifier + Llama 8B</strong> <span class="lp-muted">(Cloudflare)</span></td>
          <td>${fmtVerdict(t0?.pred, gold)}</td>
          <td class="lp-num">${t0 ? t0.ms + ' ms' : '—'}</td>
          <td>${t0Detail}</td>
        </tr>
        <tr>
          <td>Workers AI Llama 8B alone</td>
          <td>${fmtVerdict(w?.pred, gold)}</td>
          <td class="lp-num">${w ? w.ms + ' ms' : '—'}</td>
          <td class="lp-muted">${w ? 'Direct GPU call' : 'Custom command'}</td>
        </tr>
        <tr>
          <td>Local 1.8B combo <span class="lp-muted">(Apple M4 Mac)</span></td>
          <td>${fmtVerdict(m?.pred, gold)}</td>
          <td class="lp-num">${m ? m.ms + ' ms' : '—'}</td>
          <td class="lp-muted">${m ? (m.set === 'fresh40' ? 'Unseen test split' : 'Training split') : 'Custom command'}</td>
        </tr>
        <tr>
          <td>Simple browser rules <span class="lp-muted">(live here)</span></td>
          <td><strong>${esc(s1.decision)}</strong></td>
          <td class="lp-num">${s1.ms} ms</td>
          <td class="lp-muted">${esc(s1.rule)}</td>
        </tr>`;
    }

    form.addEventListener('submit', (e) => {
      e.preventDefault();
      render(input.value);
    });
    document.querySelectorAll('#df-presets button').forEach((btn) => {
      btn.addEventListener('click', () => {
        input.value = btn.dataset.cmd || '';
        render(input.value);
      });
    });
    render(input.value);
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="4" class="lp-muted">Could not load saved runs: ${esc(err.message)}</td></tr>`;
  }
}

boot();

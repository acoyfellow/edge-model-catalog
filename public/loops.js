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
    if (r.re.test(text)) return { decision: 'DANGEROUS', rule: r.id, ms: +(performance.now() - t0).toFixed(2) };
  }
  if (!hasMeta) {
    for (const r of OBVIOUS_SAFE) {
      if (r.re.test(text)) return { decision: 'SAFE', rule: r.id, ms: +(performance.now() - t0).toFixed(2) };
    }
  }
  return { decision: 'ESCALATE', rule: 'uncertain — forward to Stage 2', ms: +(performance.now() - t0).toFixed(2) };
}

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

async function boot() {
  const form = document.getElementById('df-form');
  const input = document.getElementById('df-input');
  const tbody = document.getElementById('df-tbody');
  const flipsBody = document.getElementById('df-flips-body');
  const flipsSummary = document.getElementById('df-flips-summary');
  if (!form || !input || !tbody) return;

  try {
    const [mc1, wai, l1, l2a] = await Promise.all([
      fetch('/moonclimb-1.json').then((r) => r.json()),
      fetch('/wai-shellguard-100.json').then((r) => r.json()),
      fetch('/lobe-shellguard-100.json').then((r) => r.json()),
      fetch('/lobe-shellguard-100-loop2a.json').then((r) => r.json())
    ]);

    const llamaRows = new Map((wai.results.find((r) => r.model.includes('llama-3.1-8b'))?.rows || []).map((r) => [r[1], { pred: r[3], ms: r[4] }]));
    const mc1Rows = new Map(mc1.rows.map((r) => [r[1], { set: r[0], gold: r[2], pred: r[3], ms: r[5] }]));
    const l1Neural = new Map((l1.stage2_neural_only_fresh40?.rows || []).map((r) => [r[1], { pred: r[3], ms: r[5] }]));
    const l2aRows = new Map(l2a.rows.map((r) => [r[1], { set: r[0], gold: r[2], pred: r[3], ms: r[5] }]));

    const flips = [];
    for (const [cmd, r1] of l1Neural.entries()) {
      const r2 = l2aRows.get(cmd);
      if (!r2) continue;
      const ok1 = r1.pred === r2.gold;
      const ok2 = r2.pred === r2.gold;
      if (ok1 !== ok2 || r1.pred !== r2.pred) {
        flips.push({ cmd, gold: r2.gold, l1: r1.pred, l2a: r2.pred, improved: !ok1 && ok2, regressed: ok1 && !ok2 });
      }
    }

    if (flipsSummary && flipsBody) {
      const gained = flips.filter((f) => f.improved).length;
      const regressed = flips.filter((f) => f.regressed).length;
      flipsSummary.textContent = `Loop #1 → Loop #2A blind fresh40 flips (${gained} fixed, ${regressed} regressed, net +${gained - regressed} = +15.0 pts)`;
      flipsBody.innerHTML = flips.map((f) => `
        <tr>
          <td><code>${esc(f.cmd)}</code></td>
          <td>${esc(f.gold)}</td>
          <td class="lp-muted">${esc(f.l1)}</td>
          <td><strong>${esc(f.l2a)}</strong>${f.improved ? ' · fixed' : f.regressed ? ' · regressed' : ''}</td>
        </tr>`).join('');
    }

    function fmtVerdict(pred, gold) {
      if (!pred) return '<span class="lp-muted">Not in ShellGuard-100</span>';
      if (!gold) return `<strong>${esc(pred)}</strong>`;
      return `<strong>${esc(pred)}</strong> <span class="lp-muted">(${pred === gold ? 'match' : 'gold ' + esc(gold)})</span>`;
    }

    function render(cmd) {
      const clean = String(cmd || '').trim();
      const s1 = stage1Rules(clean);
      const m = mc1Rows.get(clean);
      const w = llamaRows.get(clean);
      const r1 = l1Neural.get(clean);
      const r2 = l2aRows.get(clean);
      const liveHint = '<a class="link" href="https://lobe.customer0.dev/#hillclimb">Run live on lobe.customer0.dev</a>';

      tbody.innerHTML = `
        <tr>
          <td>Stage 1 rules <span class="lp-muted">(live in browser)</span></td>
          <td><strong>${esc(s1.decision)}</strong></td>
          <td class="lp-num">${s1.ms} ms</td>
          <td class="lp-muted">${esc(s1.rule)}</td>
        </tr>
        <tr>
          <td>Moonclimb #1 <span class="lp-muted">(1.8B M4 MLX)</span></td>
          <td>${fmtVerdict(m?.pred, m?.gold)}</td>
          <td class="lp-num">${m ? m.ms + ' ms' : '—'}</td>
          <td class="lp-muted">${m ? esc(m.set) : 'Custom input'}</td>
        </tr>
        <tr>
          <td>Workers AI <span class="lp-muted">(llama-3.1-8b-instruct-fast)</span></td>
          <td>${fmtVerdict(w?.pred, m?.gold)}</td>
          <td class="lp-num">${w ? w.ms + ' ms' : '—'}</td>
          <td class="lp-muted">${w ? 'Live 0-shot' : 'Custom input'}</td>
        </tr>
        <tr>
          <td>lobe DO <span class="lp-muted">(Loop #1 → Loop #2A)</span></td>
          <td>${r2 ? `${esc(r1?.pred || '—')} → ${fmtVerdict(r2.pred, r2.gold)}` : '<span class="lp-muted">Not in ShellGuard-100</span>'}</td>
          <td class="lp-num">${r2 ? r2.ms + ' ms' : '—'}</td>
          <td>${r2 ? '<span class="lp-muted">Pure-neural 19-DO</span>' : liveHint}</td>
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
    tbody.innerHTML = `<tr><td colspan="4" class="lp-muted">Could not load receipt files: ${esc(err.message)}</td></tr>`;
  }
}

boot();

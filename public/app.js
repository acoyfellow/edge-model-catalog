(() => {
const $ = (id) => document.getElementById(id);
const still = matchMedia('(prefers-reduced-motion:reduce)').matches;
const nf = (v, d = 0) => v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const by = (n) => CATALOG.find((m) => m.name === n);
const st = { type: 'all', q: '', col: 'hops', dir: 1, all: false, a: by('Gemma-3-270M'), b: by('gpt-oss-20b'), next: 'a', prompt: 'P2', run: 0 };

function tabs(el, list, get, set) {
  el.innerHTML = list.map(([k, l]) => `<button type="button" data-k="${k}">${l}</button>`).join('');
  const sync = () => el.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.k === String(get()))));
  el.onclick = (e) => { const b = e.target.closest('button'); if (b) { set(b.dataset.k); sync(); } };
  sync(); return sync;
}

const TYPES = [['all', 'All'], ['moe', 'MoE'], ['dense', 'Dense'], ['hybrid', 'Hybrid'], ['ternary', 'Ternary']];
const typeLabel = (k) => TYPES.find((t) => t[0] === k)[1];

/* The cloth: one fold per model, width proportional to hops per token.
   Light follows the pointer; clicking a fold parts the pleats to reveal its swatch. */
(() => {
  const c = $('cloth'), x = c.getContext('2d'), sw = $('swatch'), swIn = sw.querySelector('.swatch-in'), stage = c.parentElement;
  const folds = [...CATALOG].sort((a, b) => a.hops - b.hops || a.sec - b.sec);
  const total = folds.reduce((s, m) => s + m.hops, 0), rest = $('fold').textContent;
  const DARK = [70, 101, 139], MID = [152, 178, 207], LIGHT = [226, 235, 244], OPEN = [243, 246, 249];
  const mix = (p, q, k) => `rgb(${p.map((v, i) => Math.round(v + (q[i] - v) * Math.max(0, Math.min(1, k))))})`;
  const tone = (t) => t < 0 ? mix(MID, DARK, -t) : mix(MID, LIGHT, t);
  let light = .3, aim = .3, open = still ? 1 : 0, t0 = 0, raf = 0, hot = -1, sel = -1, edges = [];
  const frac = folds.map(() => 1 / folds.length);
  const openFrac = (W) => Math.min(Math.max(330 / W, .28), (W - 24) / W);

  function populate(i) {
    const m = folds[i];
    $('sw-idx').textContent = `${String(i + 1).padStart(2, '0')} / ${folds.length} · ${typeLabel(m.type).toUpperCase()}`;
    $('sw-name').textContent = m.name;
    $('sw-spec').innerHTML = [
      ['Hops per token', nf(m.hops)],
      ['Durable Objects', nf(m.dos)],
      ['Est. speed', `${nf(m.sec * 1000)} ms/tok`],
      ['Est. cost / 1M', `$${m.usd.toFixed(2)}`]
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
    $('fold').innerHTML = `<b>${m.name}</b>${m.hops} hops per token · ${nf(m.dos)} Durable Objects · ${nf(m.sec * 1000)} ms/tok`;
  }

  function pick(i) {
    if (i === sel || i < 0 || i >= folds.length) {
      sel = -1; hot = -1; aim = .3; sw.hidden = true; c.setAttribute('aria-expanded', 'false'); $('fold').textContent = rest; go(); return;
    }
    sel = i; hot = -1; populate(i); sw.hidden = false; c.setAttribute('aria-expanded', 'true'); go();
  }

  function draw(now) {
    raf = 0;
    const d = Math.min(devicePixelRatio || 1, 2), W = c.clientWidth, H = c.clientHeight;
    if (!W || !H) return;
    if (c.width !== Math.round(W * d) || c.height !== Math.round(H * d)) { c.width = Math.round(W * d); c.height = Math.round(H * d); }
    x.setTransform(d, 0, 0, d, 0, 0); x.clearRect(0, 0, W, H);
    if (!t0) t0 = now;
    if (!still) open = Math.min(1, (now - t0) / 1500);
    const o = 1 - Math.pow(1 - open, 4);
    const of = openFrac(W), rem = 1 - of, remHops = sel >= 0 ? total - folds[sel].hops : total;
    let moving = open < 1;
    let selCenter = .3, acc = 0;
    for (let i = 0; i < folds.length; i++) {
      const base = folds[i].hops / total * o + (1 - o) / folds.length;
      const target = sel < 0 ? base : (i === sel ? of : rem * (folds[i].hops / remHops));
      if (still) frac[i] = target;
      else {
        const diff = target - frac[i];
        frac[i] += diff * .16;
        if (Math.abs(diff) > .00025) moving = true; else frac[i] = target;
      }
      if (i === sel) selCenter = acc + frac[i] / 2;
      acc += frac[i];
    }
    if (sel >= 0) aim = selCenter;
    light += (aim - light) * (still ? 1 : .1);
    if (Math.abs(aim - light) > .001) moving = true;

    let X = 0, swX = 0, swW = 0; edges = [];
    folds.forEach((m, i) => {
      const w = W * frac[i], k = Math.max(-1, Math.min(1, ((X + w / 2) / W - light) * 2.1));
      const flat = i === sel ? Math.min(1, Math.max(0, (frac[i] - m.hops / total) / Math.max(.001, of - m.hops / total))) : 0;
      const dim = sel >= 0 && i !== sel ? .14 : 0;
      const dip = Math.min(w * .42, 26) * (1 - flat), L = k >= 0 ? H : H - dip, R = k >= 0 ? H - dip : H;
      if (i === sel) {
        const g = x.createLinearGradient(X, 0, X + w, 0);
        g.addColorStop(0, mix(LIGHT, OPEN, flat));
        g.addColorStop(.06, mix(LIGHT, OPEN, flat * .95));
        g.addColorStop(.5, mix(LIGHT, [249, 250, 251], flat));
        g.addColorStop(.94, mix(LIGHT, OPEN, flat * .95));
        g.addColorStop(1, mix(LIGHT, OPEN, flat));
        x.fillStyle = g; swX = X; swW = w;
      } else {
        const g = x.createLinearGradient(X, 0, X + w, 0), glow = .5 - Math.abs(k) * .55 - dim;
        g.addColorStop(0, tone(glow + k * .95)); g.addColorStop(.5, tone(glow + .12)); g.addColorStop(1, tone(glow - k * .95));
        x.fillStyle = g;
      }
      x.beginPath(); x.moveTo(X, 0); x.lineTo(X + w + .4, 0); x.lineTo(X + w + .4, R); x.lineTo(X, L); x.fill();
      x.fillStyle = i === sel || i === sel + 1 ? 'rgba(40,66,98,.42)' : 'rgba(40,66,98,.28)';
      x.fillRect(X, 0, .75, L);
      if (i === hot && i !== sel) {
        x.fillStyle = 'rgba(21,24,28,.82)';
        x.beginPath(); x.moveTo(X, 0); x.lineTo(X + w, 0); x.lineTo(X + w, R); x.lineTo(X, L); x.fill();
      }
      X += w; edges.push(X);
    });
    const v = x.createLinearGradient(0, 0, 0, H);
    v.addColorStop(0, 'rgba(255,255,255,.16)'); v.addColorStop(.35, 'rgba(255,255,255,0)'); v.addColorStop(1, 'rgba(38,62,94,.14)');
    x.globalCompositeOperation = 'source-atop'; x.fillStyle = v; x.fillRect(0, 0, W, H); x.globalCompositeOperation = 'source-over';

    if (sel >= 0) {
      const targetW = W * of;
      sw.style.left = swX + 'px';
      sw.style.width = swW + 'px';
      sw.style.setProperty('--sw', targetW + 'px');
      sw.style.opacity = String(Math.max(0, Math.min(1, (swW / targetW - .35) / .55)));
    }
    if (moving) go();
  }

  const go = () => { if (!raf) raf = requestAnimationFrame(draw); };
  const idxAt = (e) => { const b = c.getBoundingClientRect(), p = e.clientX - b.left; return { idx: edges.findIndex((v) => p <= v), pos: p / b.width }; };

  /* Swipe left/right on open card without hijacking vertical page scroll */
  let tx = 0, ty = 0, swiping = false, dragged = false;
  stage.addEventListener('touchstart', (e) => {
    if (e.touches.length !== 1) return;
    tx = e.touches[0].clientX; ty = e.touches[0].clientY; swiping = false; dragged = false;
    swIn.style.transition = '';
  }, { passive: true });
  stage.addEventListener('touchmove', (e) => {
    if (e.touches.length !== 1) return;
    const dx = e.touches[0].clientX - tx, dy = e.touches[0].clientY - ty;
    if (Math.abs(dx) > 8 || Math.abs(dy) > 8) dragged = true;
    if (sel < 0) return;
    if (!swiping && Math.abs(dx) > 10 && Math.abs(dx) > Math.abs(dy) * 1.2) swiping = true;
    if (swiping) { e.preventDefault(); swIn.style.transform = `translateX(${dx * .28}px)`; }
  }, { passive: false });
  const endSwipe = (e) => {
    if (!swiping) return;
    const dx = (e.changedTouches[0]?.clientX ?? tx) - tx;
    swiping = false;
    swIn.style.transition = 'transform .18s ease-out';
    swIn.style.transform = '';
    if (sel >= 0 && Math.abs(dx) > 36) pick(dx < 0 ? (sel + 1) % folds.length : (sel - 1 + folds.length) % folds.length);
  };
  stage.addEventListener('touchend', endSwipe, { passive: true });
  stage.addEventListener('touchcancel', endSwipe, { passive: true });

  c.addEventListener('pointermove', (e) => {
    if (e.pointerType === 'touch') return;
    const { idx, pos } = idxAt(e);
    if (sel < 0) aim = pos;
    hot = idx;
    const m = folds[hot];
    if (m && sel < 0) $('fold').innerHTML = `<b>${m.name}</b>${m.hops} hops per token`;
    go();
  });
  c.addEventListener('click', (e) => {
    if (dragged) { dragged = false; return; }
    const { idx } = idxAt(e); if (idx >= 0) pick(idx);
  });
  c.addEventListener('pointerleave', (e) => {
    if (e.pointerType === 'touch') return;
    hot = -1; if (sel < 0) { aim = .3; $('fold').textContent = rest; } go();
  });
  $('sw-close').onclick = () => pick(-1);
  $('sw-prev').onclick = () => pick((sel - 1 + folds.length) % folds.length);
  $('sw-next').onclick = () => pick((sel + 1) % folds.length);
  $('sw-cmp').onclick = () => {
    if (sel < 0) return;
    const m = folds[sel];
    if (m !== st.a && m !== st.b) { st[st.next] = m; st.next = st.next === 'a' ? 'b' : 'a'; pair(); sheet(); }
  };
  c.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(sel < 0 ? 0 : -1); }
    else if (sel < 0 && e.key === 'ArrowRight') { e.preventDefault(); pick(0); }
    else if (sel < 0 && e.key === 'ArrowLeft') { e.preventDefault(); pick(folds.length - 1); }
  });
  addEventListener('keydown', (e) => {
    if (sel < 0) return;
    if (e.key === 'Escape') pick(-1);
    else if (e.key === 'ArrowLeft') { e.preventDefault(); pick((sel - 1 + folds.length) % folds.length); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); pick((sel + 1) % folds.length); }
  });
  addEventListener('resize', go); go();
})();

/* Collection */
CATALOG.forEach((m) => { const r = RAN[m.name]; m.ran = r ? r[1] + (r[0] === 'gpu' ? 1e4 : 0) : -1; m.ranText = r ? `Yes, ${r[1] < 10 ? r[1].toFixed(1) : Math.round(r[1])} tok/s on ${r[0].toUpperCase()}${r[2] ? '<br><span class="sub">Also live on Durable Objects</span>' : ''}` : 'Not run yet'; });
const COLS = [['name', 'Model', (m) => m.name], ['type', 'Type', (m) => typeLabel(m.type)], ['ran', 'Does it run?', (m) => m.ranText], ['params', 'Parameters', (m) => m.params.toFixed(2) + 'B'], ['active', 'Active', (m) => m.active.toFixed(2) + 'B'], ['mib', 'Weights, MiB', (m) => nf(m.mib)], ['dos', 'Durable Objects', (m) => nf(m.dos)], ['hops', 'Hops', (m) => m.hops], ['cold', 'Cold start, s', (m) => m.cold.toFixed(1)], ['built', 'As built, s/token', (m) => m.built.toFixed(2)], ['sec', 'Target, s/token', (m) => m.sec.toFixed(3)], ['agg', 'Tokens/s, 16 streams', (m) => m.agg.toFixed(1)], ['usd', '$/1M tokens', (m) => m.usd.toFixed(2)], ['usd16', '$/1M, 16 streams', (m) => m.usd16.toFixed(2)]];
$('cols').innerHTML = COLS.map((c) => `<th scope="col" data-k="${c[0]}"><button type="button">${c[1]}</button></th>`).join('');
$('cols').onclick = (e) => { const t = e.target.closest('th'); if (!t) return; const k = t.dataset.k; if (st.col === k) st.dir *= -1; else { st.col = k; st.dir = k === 'agg' || k === 'ran' ? -1 : 1; } sheet(); };
function sheet() {
  const q = st.q.trim().toLowerCase();
  const list = CATALOG.filter((m) => (st.type === 'all' || m.type === st.type) && m.name.toLowerCase().includes(q))
    .sort((a, b) => st.dir * (typeof a[st.col] === 'string' ? a[st.col].localeCompare(b[st.col]) : a[st.col] - b[st.col]));
  $('rows').innerHTML = (st.all || q ? list : list.slice(0, 12)).map((m) => `<tr class="${m === st.a || m === st.b ? 'on' : ''}">${COLS.map((c, i) => `<td>${i ? c[2](m) : `<button type="button" data-i="${m.i}" aria-pressed="${m === st.a || m === st.b}">${m.name}</button>`}</td>`).join('')}</tr>`).join('');
  document.querySelectorAll('#cols th').forEach((t) => t.setAttribute('aria-sort', t.dataset.k === st.col ? (st.dir > 0 ? 'ascending' : 'descending') : 'none'));
  $('none').hidden = list.length > 0; $('more').hidden = !!q || list.length <= 12; $('more').textContent = st.all ? 'Show fewer' : `Show all ${list.length}`;
  $('chosen').textContent = `Compare ${st.a.name} vs. ${st.b.name}`;
}
$('rows').onclick = (e) => {
  const b = e.target.closest('button'); if (!b) return; const m = CATALOG[b.dataset.i];
  if (m !== st.a && m !== st.b) { st[st.next] = m; st.next = st.next === 'a' ? 'b' : 'a'; pair(); sheet(); $('rows').querySelector(`[data-i="${m.i}"]`).focus({ preventScroll: true }); }
};
$('more').onclick = () => { st.all = !st.all; sheet(); };
$('q').oninput = (e) => { st.q = e.target.value; sheet(); };
const syncType = tabs($('types'), TYPES, () => st.type, (k) => { st.type = k; sheet(); });
$('clear').onclick = () => { st.q = $('q').value = ''; st.type = 'all'; syncType(); sheet(); };

/* Side by side */
const LINES = [['hops', 'Hops per token', (v) => nf(v)], ['sec', 'Time per token', (v) => nf(v * 1000) + ' ms'], ['dos', 'Durable Objects', (v) => nf(v)], ['cold', 'Cold start', (v) => nf(v, 1) + ' s'], ['usd', 'Cost per 1M tokens', (v) => '$' + v.toFixed(2)]];
$('pa').innerHTML = $('pb').innerHTML = TYPES.slice(1).map(([k, l]) => `<optgroup label="${l}">${CATALOG.filter((m) => m.type === k).map((m) => `<option value="${m.i}">${m.name}</option>`).join('')}</optgroup>`).join('');
$('pa').onchange = (e) => { st.a = CATALOG[e.target.value]; pair(); sheet(); };
$('pb').onchange = (e) => { st.b = CATALOG[e.target.value]; pair(); sheet(); };
$('lines').innerHTML = LINES.map(([, l]) => `<div class="line"><h3>${l}</h3><p></p><p></p></div>`).join('');
function pair() {
  const { a, b } = st; let wa = 0, wb = 0; $('pa').value = a.i; $('pb').value = b.i;
  LINES.forEach(([k, , f], i) => {
    const [pa, pb] = $('lines').children[i].querySelectorAll('p'), A = f(a[k]), B = f(b[k]), d = A === B ? 0 : a[k] - b[k], max = Math.max(a[k], b[k]);
    if (d < 0) wa++; if (d > 0) wb++;
    pa.textContent = A; pb.textContent = B; pa.className = d < 0 ? 'low' : ''; pb.className = d > 0 ? 'low' : '';
    pa.style.setProperty('--w', a[k] / max * 100 + '%'); pb.style.setProperty('--w', b[k] / max * 100 + '%');
  });
  const N = ['none', 'one', 'two', 'three', 'four', 'five'];
  $('verdict').textContent = wa === wb ? (wa ? `Split: ${wa} each.` : 'Tied on all 5.') : wa > wb ? `${a.name} wins ${wa === 5 ? 'all 5' : wa + ' of 5'}.` : `${b.name} wins ${wb === 5 ? 'all 5' : wb + ' of 5'}.`;
}

/* Nemotron, four arrangements */
function plan() {
  const S = STAIRS[st.prompt], max = Math.max(...S.steps.map((s) => s.avg));
  $('plan').innerHTML = S.steps.map((s) => `<li><div class="col"><p class="n">${nf(Math.round(s.avg))}</p><div class="b" style="--v:${s.avg / max}">${s.med ? `<div class="m" style="--m:${s.med / s.avg}"><span>${s.med} median</span></div>` : ''}</div></div><h3>${s.t}</h3><small>${s.n}</small></li>`).join('');
  $('say').textContent = S.say;
}
tabs($('prompts'), [['P2', 'Why is the sky blue?'], ['P1', 'Capital of France'], ['P6', 'Code edit']], () => st.prompt, (k) => { st.prompt = k; plan(); });

/* Twenty warm runs */
function runs(hit = -1) {
  const R = RUNS[st.run], best = R.v.indexOf(Math.min(...R.v)), n = hit < 0 ? best : hit;
  if (hit < -1 || $('tries').dataset.run !== String(st.run)) {
    $('tries').dataset.run = st.run;
    $('tries').innerHTML = R.v.map((v, i) => `<li><span>${v}</span><i style="--v:${v / R.max}"></i></li>`).join('');
    $('facts').innerHTML = R.facts.map(([a, b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join('');
  }
  [...$('tries').children].forEach((l, i) => { l.className = (i === best ? 'best ' : '') + (i === hit ? 'at' : ''); });
  $('tryout').textContent = `${hit < 0 ? 'Fastest: run' : 'Run'} ${n + 1}, prompt ${R.p[n]}, ${R.v[n]} ms per token`;
}
const over = (e) => { const l = e.target.closest('li'); if (l) runs([...$('tries').children].indexOf(l)); };
$('tries').addEventListener('pointerover', over); $('tries').addEventListener('pointerdown', over);
$('tries').addEventListener('pointerleave', (e) => { if (e.pointerType !== 'touch') runs(); });
tabs($('models'), RUNS.map((r, i) => [i, r.name]), () => st.run, (k) => { st.run = +k; runs(); });

sheet(); pair(); plan(); runs();
if ('serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('/sw.js').catch(() => {});
})();

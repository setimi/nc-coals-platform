/* NC-COALS Extraction Platform — Smart 3-Tier Engine Controller
   1. Local FastAPI Backend (/api/*) when running with uvicorn or Docker
   2. Real In-Browser Python via Pyodide WebAssembly (NumPy/SciPy/sklearn)
   3. Instant Pure-JS Mirror Engine on GitHub Pages (<100ms startup)
*/
(() => {
  'use strict';

  const state = {
    lang: 'fr',
    engine: 'js', // 'fastapi' | 'pyodide' | 'js'
    presets: null,
    benchmarks: null,
    lastResult: null,
    lastPlot: [],
    extractedByLang: { ar: [], fr: [] },
    alignDir: 'ar-fr',
    lastAlignment: null,
    neuralAvail: false,
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------- Theme ---------- */
  const applyTheme = (t) => {
    document.documentElement.setAttribute('data-theme', t);
    localStorage.setItem('nc_platform_theme', t);
    if (state.lastPlot.length) requestAnimationFrame(() => drawSpace(state.lastPlot));
    if (state.lastAlignment && state.lastAlignment.heatmap) requestAnimationFrame(() => renderHeatmap(state.lastAlignment.heatmap));
  };
  applyTheme(localStorage.getItem('nc_platform_theme') || 'light');
  $('themeBtn').addEventListener('click', () => {
    applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
  });

  /* ---------- View Navigation ---------- */
  document.querySelectorAll('.nav-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.view;
      document.querySelectorAll('.nav-pill').forEach((b) => { b.classList.toggle('active', b === btn); b.setAttribute('aria-selected', b === btn); });
      document.querySelectorAll('.view').forEach((v) => v.classList.toggle('active', v.dataset.pane === target));
      if (target === 'studio' && state.lastPlot.length) requestAnimationFrame(() => drawSpace(state.lastPlot));
    });
  });

  /* ---------- Config & Sliders ---------- */
  const parseSeeds = (s) => s.split(/[,،;\n]+/).map((x) => x.trim()).filter(Boolean);

  function readConfig() {
    return {
      text: $('corpusText').value,
      lang: state.lang,
      mode: $('modeSel').value,
      unified_ar: $('optUnif').checked,
      window_size: parseInt($('windowIn').value, 10),
      vocab_cap: parseInt($('vocabCapIn').value, 10),
      svd_dim: parseInt($('svdDimIn').value, 10),
      svd_n_iter: parseInt($('svdIterIn').value, 10),
      random_state: 42,
      max_ngram: parseInt($('maxNgramIn').value, 10),
      min_freq: parseInt($('minFreqIn').value, 10),
      top_k: parseInt($('topKIn').value, 10),
      alpha: parseFloat($('alphaIn').value),
      beta: parseFloat($('betaIn').value),
      gamma: parseFloat($('gammaIn').value),
      gate_penalty: parseFloat($('gatePenIn').value),
      use_contrastive: $('optContr').checked,
      use_cohesion: $('optCoh').checked,
      use_gate: $('optGate').checked,
      use_dual_stream: $('optDual').checked,
      use_cvalue: $('optCVal').checked,
      positive_seeds: parseSeeds($('posSeedsIn').value),
      negative_seeds: parseSeeds($('negSeedsIn').value),
    };
  }

  function syncSliderLabels() {
    $('alphaVal').textContent = Number($('alphaIn').value).toFixed(2);
    $('betaVal').textContent = Number($('betaIn').value).toFixed(2);
    $('gammaVal').textContent = Number($('gammaIn').value).toFixed(2);
    $('gatePenVal').textContent = Number($('gatePenIn').value).toFixed(2);
  }
  ['alphaIn', 'betaIn', 'gammaIn', 'gatePenIn'].forEach((id) => $(id).addEventListener('input', syncSliderLabels));

  /* ---------- Engine Label ---------- */
  function engineLabel() {
    if (state.engine === 'fastapi') return 'Python FastAPI';
    if (state.engine === 'pyodide') return 'Python WASM (SciPy/sklearn)';
    return 'Browser Engine';
  }

  /* ---------- Language & Step Presets ---------- */
  function setLanguage(lang, autoRun = true) {
    state.lang = lang;
    document.querySelectorAll('[data-lang]').forEach((b) => b.classList.toggle('active', b.dataset.lang === lang));
    const isAr = lang === 'ar';
    [$('corpusText'), $('posSeedsIn'), $('negSeedsIn')].forEach((el) => {
      el.classList.toggle('arabic', isAr);
      el.dir = isAr ? 'rtl' : 'ltr';
    });
    if (state.presets) {
      $('corpusText').value = state.presets.demo_texts[lang];
      $('posSeedsIn').value = state.presets.seeds[lang].positive.join(', ');
      $('negSeedsIn').value = state.presets.seeds[lang].negative.join(', ');
      const opt = state.presets.optimal_params[lang];
      if (opt) {
        $('vocabCapIn').value = opt.vocab_cap;
        $('windowIn').value = String(opt.window);
        $('svdDimIn').value = opt.svd_dim;
      }
    }
    if (autoRun) runExtraction();
  }
  document.querySelectorAll('[data-lang]').forEach((b) => b.addEventListener('click', () => setLanguage(b.dataset.lang, true)));

  document.querySelectorAll('[data-step]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.step;
      document.querySelectorAll('[data-step]').forEach((b) => b.classList.toggle('active', b === btn));
      const p = state.presets && state.presets.steps[id];
      if (!p) return;
      $('optUnif').checked = p.unified_ar;
      $('optContr').checked = p.use_contrastive;
      $('optCoh').checked = p.use_cohesion;
      $('optGate').checked = p.use_gate;
      $('optDual').checked = p.use_dual_stream;
      $('optCVal').checked = p.use_cvalue;
      $('maxNgramIn').value = p.max_ngram;
      runExtraction();
    });
  });

  /* ---------- Run Extraction ---------- */
  async function runExtraction() {
    const btn = $('runBtn');
    btn.disabled = true;
    const cfg = readConfig();
    $('statusBar').textContent = `Running ${engineLabel()}…`;
    try {
      let data;
      if (state.engine === 'fastapi') {
        const res = await fetch('./api/extract', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(cfg),
        });
        data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      } else if (state.engine === 'pyodide') {
        data = window.NCCoalsPyodide.extract(cfg);
      } else {
        data = window.NCCoalsClient.extract(cfg);
      }
      renderExtractionResult(data, engineLabel());
    } catch (err) {
      $('statusBar').textContent = `Error: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  function renderExtractionResult(data, sourceLabel) {
    state.lastResult = data;
    state.lastPlot = data.plot_points || [];
    state.extractedByLang[state.lang] = (data.candidates || [])
      .filter((c) => c.gate >= 1)
      .slice(0, 20)
      .map((c) => c.term);
    const s = data.stats;
    $('statusBar').textContent = `${sourceLabel} · ${data.all_scored_count} candidates · ${s.svd_dim}D SVD · ${s.runtime_ms} ms`;

    $('kpiStrip').innerHTML = `
      <div class="kpi"><span>Active Vocab</span><strong>${s.active_vocab.toLocaleString()}</strong></div>
      <div class="kpi"><span>Positive Aᵢⱼ</span><strong>${s.positive_cells.toLocaleString()}</strong></div>
      <div class="kpi"><span>Explained Var</span><strong>${(s.explained_variance * 100).toFixed(1)}%</strong></div>
      <div class="kpi"><span>Seeds (+ / −)</span><strong style="font-size:0.86rem;white-space:nowrap">${s.pos_seeds_matched}/${s.pos_seeds_total} · ${s.neg_seeds_matched}/${s.neg_seeds_total}</strong></div>
      <div class="kpi"><span>Scored Pool</span><strong>${s.scored_candidates.toLocaleString()}</strong></div>
      <div class="kpi"><span>Runtime</span><strong>${s.runtime_ms} ms</strong></div>
    `;
    renderResultsTable();
    drawSpace(state.lastPlot);
  }

  function renderResultsTable() {
    if (!state.lastResult) return;
    const q = ($('filterIn').value || '').trim().toLowerCase();
    const cands = state.lastResult.candidates || [];
    const rows = cands.filter((c) => !q || c.term.toLowerCase().includes(q) || c.gate_reason.toLowerCase().includes(q));
    const maxS = Math.max(0.001, ...cands.map((c) => c.score));
    const dirAttr = state.lang === 'ar' ? ' dir="rtl" class="arabic"' : '';

    $('resultsBody').innerHTML = rows.map((c) => {
      const pct = Math.max(0, Math.min(100, (c.score / maxS) * 100));
      const gBadge = c.gate < 1
        ? `<span class="badge b-pen" title="${esc(c.gate_reason)}">${c.gate.toFixed(2)}</span>`
        : `<span class="badge b-ok" title="${esc(c.gate_reason)}">1.00</span>`;
      const fDisplay = c.f_clean > c.f_raw ? `${c.f_raw}/<strong style="color:var(--accent)">${c.f_clean}</strong>` : `${c.f_raw}/${c.f_clean}`;
      return `<tr>
        <td class="num">${c.rank}</td>
        <td${dirAttr} style="font-weight:600">${esc(c.term)}</td>
        <td class="num">${c.tokens}</td>
        <td class="num">${fDisplay}</td>
        <td class="num">${c.semantic_score.toFixed(3)}</td>
        <td class="num">${c.cohesion.toFixed(3)}</td>
        <td class="num">${c.phrase_coals.toFixed(3)}</td>
        <td class="num">${c.cvalue_dual.toFixed(2)}</td>
        <td style="text-align:center">${gBadge}</td>
        <td class="num"><div class="score-cell"><div class="score-track"><div class="score-fill" style="width:${pct.toFixed(1)}%"></div></div><span>${c.score.toFixed(3)}</span></div></td>
      </tr>`;
    }).join('') || '<tr><td colspan="10" style="text-align:center;padding:1.2rem;color:var(--ink-muted)">No matching candidates.</td></tr>';
  }

  $('runBtn').addEventListener('click', runExtraction);
  $('filterIn').addEventListener('input', renderResultsTable);

  /* ---------- Upload .txt Corpus ---------- */
  $('corpusFile').addEventListener('change', async (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    if (state.engine === 'fastapi') {
      $('statusBar').textContent = `Uploading "${file.name}" to FastAPI (in memory)…`;
      const fd = new FormData();
      const cfg = readConfig();
      fd.append('file', file);
      Object.entries(cfg).forEach(([k, v]) => {
        if (k === 'text' || k === 'positive_seeds' || k === 'negative_seeds' || k === 'svd_n_iter' || k === 'random_state') return;
        fd.append(k, String(v));
      });
      try {
        const res = await fetch('./api/extract/upload', { method: 'POST', body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        renderExtractionResult(data, `Uploaded "${file.name}"`);
      } catch (err) {
        $('statusBar').textContent = `Upload error: ${err.message}`;
      } finally {
        ev.target.value = '';
      }
    } else {
      const reader = new FileReader();
      reader.onload = () => {
        $('corpusText').value = String(reader.result || '').slice(0, 200000);
        ev.target.value = '';
        runExtraction();
      };
      reader.readAsText(file, 'UTF-8');
    }
  });

  /* ---------- Exports ---------- */
  $('exportCsvBtn').addEventListener('click', async () => {
    try {
      let blob;
      if (state.engine === 'fastapi') {
        const res = await fetch('./api/export/csv', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(readConfig()),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        blob = await res.blob();
      } else {
        if (!state.lastResult) return;
        blob = new Blob([window.NCCoalsClient.toCsv(state.lastResult.candidates)], { type: 'text/csv;charset=utf-8' });
      }
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `nc-coals-rankings-${state.lang}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      $('statusBar').textContent = `CSV export failed: ${err.message}`;
    }
  });

  $('exportJsonBtn').addEventListener('click', () => {
    if (!state.lastResult) return;
    const blob = new Blob([JSON.stringify(state.lastResult, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `nc-coals-output-${state.lang}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  /* ---------- 2D SVD Canvas with Halos & Collision Avoidance ---------- */
  function drawSpace(points) {
    const canvas = $('spaceCanvas');
    const tip = $('spaceTip');
    if (!canvas || !points.length) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.max(320, canvas.getBoundingClientRect().width || 700);
    const H = 295;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    canvas.style.height = H + 'px';
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const css = getComputedStyle(document.documentElement);
    const colBg = css.getPropertyValue('--bg').trim() || '#FAF7F5';
    const colAccent = css.getPropertyValue('--accent').trim();
    const colClay = css.getPropertyValue('--clay').trim();
    const colInk = css.getPropertyValue('--ink').trim();
    const colMuted = css.getPropertyValue('--ink-muted').trim();
    const colBorder = css.getPropertyValue('--border').trim();

    ctx.clearRect(0, 0, W, H);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    points.forEach((p) => {
      if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
    });
    const px = (maxX - minX) * 0.14 || 0.2;
    const py = (maxY - minY) * 0.16 || 0.2;
    minX -= px; maxX += px; minY -= py; maxY += py;
    const pad = 28;
    const mapX = (x) => pad + ((x - minX) / (maxX - minX)) * (W - 2 * pad);
    const mapY = (y) => H - pad - ((y - minY) / (maxY - minY)) * (H - 2 * pad);

    ctx.strokeStyle = colBorder;
    ctx.lineWidth = 1;
    const zx = mapX(0), zy = mapY(0);
    if (zx > pad && zx < W - pad) { ctx.beginPath(); ctx.moveTo(zx, 8); ctx.lineTo(zx, H - 8); ctx.stroke(); }
    if (zy > 8 && zy < H - 8) { ctx.beginPath(); ctx.moveTo(8, zy); ctx.lineTo(W - 8, zy); ctx.stroke(); }
    ctx.fillStyle = colMuted;
    ctx.font = '10px JetBrains Mono, monospace';
    ctx.fillText('SVD dim 1', W - 68, H - 8);
    ctx.fillText('SVD dim 2', 10, 15);

    const ordered = points.slice().sort((a, b) => (a.kind === 'vocab' ? 0 : 1) - (b.kind === 'vocab' ? 0 : 1));
    const rendered = ordered.map((p) => {
      const cx = mapX(p.x), cy = mapY(p.y);
      const r = p.kind === 'vocab' ? Math.max(2.8, Math.min(5.2, 2.4 + p.freq * 0.35)) : 5.8;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fillStyle = p.kind === 'pos' ? colAccent : p.kind === 'neg' ? '#5c6670' : (p.score > 0.1 ? colClay : colMuted);
      ctx.globalAlpha = p.kind === 'vocab' ? 0.78 : 1;
      ctx.fill();
      ctx.globalAlpha = 1;
      return { cx, cy, r, p };
    });

    const placed = [];
    const collides = (b) => placed.some((o) => !(b.x2 < o.x1 || b.x1 > o.x2 || b.y2 < o.y1 || b.y1 > o.y2));
    ctx.textBaseline = 'middle';
    const labelOrder = rendered.slice().sort((a, b) => {
      const pr = (i) => i.p.kind === 'pos' ? 3 : i.p.kind === 'neg' ? 2 : 1;
      return (pr(b) - pr(a)) || (b.p.score - a.p.score);
    });
    labelOrder.forEach((item) => {
      const isSeed = item.p.kind !== 'vocab';
      ctx.font = (isSeed ? '600 ' : '') + '10.5px IBM Plex Sans Arabic, Plus Jakarta Sans, sans-serif';
      const tw = ctx.measureText(item.p.word).width;
      const tx = Math.min(W - tw - 8, Math.max(8, item.cx + item.r + 4));
      const ty = Math.min(H - 18, Math.max(14, item.cy));
      const box = { x1: tx - 3, y1: ty - 8, x2: tx + tw + 3, y2: ty + 8 };
      if (!collides(box)) {
        ctx.lineWidth = 3;
        ctx.strokeStyle = colBg;
        ctx.strokeText(item.p.word, tx, ty);
        ctx.fillStyle = item.p.kind === 'pos' ? colAccent : item.p.kind === 'neg' ? '#5c6670' : colInk;
        ctx.fillText(item.p.word, tx, ty);
        placed.push(box);
      }
    });

    canvas.onmousemove = (ev) => {
      const br = canvas.getBoundingClientRect();
      const mx = ev.clientX - br.left, my = ev.clientY - br.top;
      let hit = null, best = 14;
      rendered.forEach((item) => {
        const d = Math.hypot(item.cx - mx, item.cy - my);
        if (d < best) { best = d; hit = item; }
      });
      if (hit) {
        const tag = hit.p.kind === 'pos' ? 'S⁺' : hit.p.kind === 'neg' ? 'S⁻' : 'term';
        tip.textContent = `${hit.p.word} (${tag}) · s=${hit.p.score.toFixed(3)} · freq=${hit.p.freq}`;
        tip.style.left = Math.min(br.width - 190, Math.max(8, hit.cx + 10)) + 'px';
        tip.style.top = Math.max(8, hit.cy - 28) + 'px';
        tip.style.opacity = '1';
      } else {
        tip.style.opacity = '0';
      }
    };
    canvas.onmouseleave = () => { tip.style.opacity = '0'; };
  }
  window.addEventListener('resize', () => { if (state.lastPlot.length) drawSpace(state.lastPlot); });

  /* ---------- Compare Steps ---------- */
  $('runCompareBtn').addEventListener('click', async () => {
    const cfg = readConfig();
    const stepA = $('cmpStepA').value, stepB = $('cmpStepB').value;
    $('compareBody').innerHTML = `<tr><td colspan="7" style="text-align:center;padding:1.2rem;color:var(--ink-muted)">Running comparison via ${engineLabel()}…</td></tr>`;
    try {
      let data;
      if (state.engine === 'fastapi') {
        const res = await fetch('./api/compare', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...cfg, step_a: stepA, step_b: stepB }),
        });
        data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      } else if (state.engine === 'pyodide') {
        data = window.NCCoalsPyodide.compare(cfg, stepA, stepB);
      } else {
        data = window.NCCoalsClient.compare(cfg, state.presets.steps, stepA, stepB);
      }
      const dirAttr = state.lang === 'ar' ? ' dir="rtl" class="arabic"' : '';
      $('compareBody').innerHTML = data.deltas.map((d) => {
        let deltaHtml = '<span class="badge b-accent">NEW</span>';
        if (d.delta !== null) {
          deltaHtml = d.delta > 0
            ? `<span class="badge b-ok">▲ +${d.delta}</span>`
            : d.delta < 0
              ? `<span class="badge b-pen">▼ ${d.delta}</span>`
              : `<span class="badge b-amber">— 0</span>`;
        }
        return `<tr>
          <td class="num">${d.rank_b}</td>
          <td${dirAttr} style="font-weight:600">${esc(d.term)}</td>
          <td class="num">${d.tokens}</td>
          <td class="num">${d.rank_a !== null ? d.rank_a : '—'}</td>
          <td class="num">${deltaHtml}</td>
          <td style="text-align:center"><span class="badge ${d.gate < 1 ? 'b-pen' : 'b-ok'}">${d.gate.toFixed(2)}</span></td>
          <td class="num">${d.score_b.toFixed(3)}</td>
        </tr>`;
      }).join('');
    } catch (err) {
      $('compareBody').innerHTML = `<tr><td colspan="7" style="text-align:center;padding:1.2rem;color:var(--clay)">Error: ${esc(err.message)}</td></tr>`;
    }
  });

  /* ---------- Private Candidate Pool Evaluation ---------- */
  $('goldFile').addEventListener('change', (ev) => {
    const f = ev.target.files && ev.target.files[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => { $('goldInput').value = String(reader.result || ''); };
    reader.readAsText(f, 'UTF-8');
  });

  $('runEvalBtn').addEventListener('click', async () => {
    const lines = $('goldInput').value.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const items = [];
    lines.forEach((line) => {
      const m = line.match(/^(.*)[,;\t]\s*([YNUynu])$/);
      if (m) items.push({ term: m[1].replace(/^"|"$/g, '').trim(), label: m[2].toUpperCase() });
    });
    if (!items.length) {
      $('evalPoolMeta').textContent = 'Please provide at least one line in "term,Y" or "term,N" format.';
      return;
    }
    try {
      let data;
      const cfg = readConfig();
      if (state.engine === 'fastapi') {
        const res = await fetch('./api/evaluate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...cfg, gold_items: items }),
        });
        data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      } else if (state.engine === 'pyodide') {
        data = window.NCCoalsPyodide.evaluate(cfg, items);
      } else {
        data = window.NCCoalsClient.evaluate(cfg, items);
      }
      const ev = data.evaluation;
      $('evalPoolMeta').textContent = `Pool: ${ev.pool.Y} Y · ${ev.pool.N} N · ${ev.pool.U} U excluded · ${ev.pool.scorable_YN} scorable Y/N (${engineLabel()})`;
      $('evalMetricsBody').innerHTML = ev.metrics.map((m) => `
        <tr>
          <td class="num">@${m.k}</td>
          <td class="num">${m.retrieved}</td>
          <td class="num">${m.tp}</td>
          <td class="num">${m.precision.toFixed(2)}%</td>
          <td class="num">${m.pool_recall.toFixed(2)}%</td>
          <td class="num" style="font-weight:600;color:var(--accent)">${m.pool_f1.toFixed(2)}%</td>
          <td class="num">${m.ndcg.toFixed(4)}</td>
        </tr>
      `).join('');
      const dirAttr = state.lang === 'ar' ? ' dir="rtl" class="arabic"' : '';
      $('evalJudgedBody').innerHTML = ev.top_judged.map((j) => `
        <tr>
          <td class="num">${j.rank}</td>
          <td${dirAttr} style="font-weight:600">${esc(j.term)}</td>
          <td style="text-align:center"><span class="badge ${j.label === 'Y' ? 'b-ok' : 'b-pen'}">${j.label}</span></td>
          <td class="num">${j.score.toFixed(3)}</td>
        </tr>
      `).join('');
    } catch (err) {
      $('evalPoolMeta').textContent = `Error: ${err.message}`;
    }
  });

  /* ---------- Render Benchmarks ---------- */
  function renderBenchmarks(b) {
    const drawAb = (lang) => {
      document.querySelectorAll('[data-ab-lang]').forEach((x) => x.classList.toggle('active', x.dataset.abLang === lang));
      $('ablationList').innerHTML = b.ablation_t13[lang].map((r) => `
        <div class="bar-item ${r.highlight ? 'hi' : ''}">
          <div class="bar-top"><strong>${esc(r.step)} · ${esc(r.label)}</strong><span>P@50 ${r.p50.toFixed(1)}% (${r.tp50}) · F1@50 ${r.f150.toFixed(2)}%</span></div>
          <div class="bar-row"><span>P@10</span><div class="bar-bg"><div class="bar-fill" style="width:${r.p10}%;background:var(--accent)"></div></div><span style="text-align:right">${r.p10.toFixed(0)}%</span></div>
          <div class="bar-row"><span>P@25</span><div class="bar-bg"><div class="bar-fill" style="width:${r.p25}%;background:var(--clay)"></div></div><span style="text-align:right">${r.p25.toFixed(0)}%</span></div>
          <div class="bar-row"><span>F1@50</span><div class="bar-bg"><div class="bar-fill" style="width:${r.f150}%;background:var(--amber)"></div></div><span style="text-align:right">${r.f150.toFixed(1)}%</span></div>
        </div>
      `).join('');
    };
    document.querySelectorAll('[data-ab-lang]').forEach((x) => x.addEventListener('click', () => drawAb(x.dataset.abLang)));
    drawAb('ar');

    $('top15Body').innerHTML = b.top15_t14.map((r) => `
      <tr>
        <td class="num">${r.r}</td>
        <td dir="rtl" class="arabic">${esc(r.arB)} <span class="badge ${r.arBs === 'Y' ? 'b-ok' : 'b-pen'}">${esc(r.arBs)}</span></td>
        <td dir="rtl" class="arabic" style="font-weight:600;color:var(--accent)">${esc(r.arA)} <span class="badge b-ok">Y</span></td>
        <td>${esc(r.frB)} <span class="badge ${r.frBs === 'Y' ? 'b-ok' : 'b-pen'}">${esc(r.frBs)}</span></td>
        <td style="font-weight:600;color:var(--accent)">${esc(r.frA)} <span class="badge b-ok">Y</span></td>
      </tr>
    `).join('');

    const drawT7 = (lang) => {
      document.querySelectorAll('[data-t7-lang]').forEach((x) => x.classList.toggle('active', x.dataset.t7Lang === lang));
      $('t7List').innerHTML = b.baselines_t7[lang].map((r) => `
        <div class="bar-item ${r.highlight ? 'hi' : ''}">
          <div class="bar-top"><strong>${esc(r.model)} <span class="badge ${r.highlight ? 'b-accent' : 'b-amber'}">${esc(r.rank)}</span></strong><span>TP ${r.tp}/50 · F1@50 ${r.f150.toFixed(2)}%</span></div>
          <div class="bar-row"><span>F1@50</span><div class="bar-bg"><div class="bar-fill" style="width:${r.f150}%;background:${r.highlight ? 'var(--accent)' : 'var(--clay)'}"></div></div><span style="text-align:right">${r.f150.toFixed(1)}%</span></div>
        </div>
      `).join('');
    };
    document.querySelectorAll('[data-t7-lang]').forEach((x) => x.addEventListener('click', () => drawT7(x.dataset.t7Lang)));
    drawT7('fr');

    $('t8Body').innerHTML = b.stats_t8.map((r) => `
      <tr>
        <td><span class="badge b-accent">${esc(r.lang)}</span></td>
        <td>${esc(r.cmp)}</td>
        <td class="num" style="font-weight:600">${esc(r.df1)}</td>
        <td class="num">${esc(r.ci)}</td>
        <td class="num">${esc(r.p)} <span class="badge ${r.sig ? 'b-ok' : 'b-amber'}">${r.sig ? 'Sig.' : 'Trend'}</span></td>
      </tr>
    `).join('');

    $('t9Body').innerHTML = b.alignment_t9.map((r) => `
      <tr style="${r.highlight ? 'background:color-mix(in srgb,var(--accent-soft) 50%,transparent)' : ''}">
        <td style="font-weight:${r.highlight ? '600' : '400'}">${esc(r.set)}</td>
        <td>${esc(r.model)}</td>
        <td class="num">${r.acc1.toFixed(2)}%</td>
        <td class="num">${r.acc5.toFixed(2)}%</td>
        <td class="num">${r.acc10.toFixed(2)}%</td>
        <td class="num" style="font-weight:600;color:var(--accent)">${r.mrr.toFixed(4)}</td>
        <td>${esc(r.note)}</td>
      </tr>
    `).join('');

    $('pairsBody').innerHTML = b.gold_pairs_t16.map((p) => `
      <tr>
        <td class="num">${esc(p.id)}</td>
        <td dir="rtl" class="arabic" style="font-weight:600">${esc(p.ar)}</td>
        <td>${esc(p.fr)}</td>
        <td><span class="badge ${p.type === 'EXACT' ? 'b-ok' : 'b-amber'}">${esc(p.type)}</span></td>
        <td>${esc(p.sub)}</td>
      </tr>
    `).join('');

    $('test2Body').innerHTML = b.test2_sensitivity.map((r) => `
      <tr>
        <td>${esc(r.lang)}</td><td class="num">${esc(r.dim)}</td><td class="num">${r.tp50}</td>
        <td class="num">${esc(r.p50)}</td><td class="num">${esc(r.r50)}</td>
        <td class="num" style="font-weight:600">${esc(r.f1)}</td><td class="num">${esc(r.ndcg)}</td>
      </tr>
    `).join('');
  }

  /* ---------- Alignment Studio Controller (T9) ---------- */
  const parseLines = (v) => String(v || '').split(/\r?\n/).map((s) => s.trim()).filter(Boolean);

  function heatmapColor(val) {
    const v = Math.max(0, Math.min(1, val));
    const dark = document.documentElement.getAttribute('data-theme') === 'dark';
    if (dark) {
      const r = Math.round(36 + v * 175);
      const g = Math.round(28 + v * 75);
      const b = Math.round(30 + v * 90);
      return { bg: `rgb(${r},${g},${b})`, fg: v > 0.55 ? '#1A1012' : '#E9DFDA' };
    }
    const r = Math.round(246 - v * 108);
    const g = Math.round(238 - v * 169);
    const b = Math.round(234 - v * 152);
    return { bg: `rgb(${r},${g},${b})`, fg: v > 0.55 ? '#FFFFFF' : '#2C2222' };
  }

  function renderAlignmentTable() {
    if (!state.lastAlignment) return;
    const q = ($('alnFilterIn').value || '').trim().toLowerCase();
    const isArSrc = state.alignDir === 'ar-fr';
    const srcAttr = isArSrc ? ' dir="rtl" class="arabic"' : '';
    const tgtAttr = isArSrc ? '' : ' dir="rtl" class="arabic"';
    const rows = (state.lastAlignment.flat_pairs || []).filter((p) =>
      !q || p.source.toLowerCase().includes(q) || p.target.toLowerCase().includes(q) || p.status.includes(q)
    );
    const badgeFor = (st) => {
      if (st === 'mutual') return '<span class="badge b-ok">Mutual 1:1</span>';
      if (st === 'aligned') return '<span class="badge b-accent">Aligned</span>';
      if (st === 'non_mutual') return '<span class="badge b-amber">Non-1:1</span>';
      return '<span class="badge b-pen">Null (&lt;θ)</span>';
    };
    $('alnResultsBody').innerHTML = rows.map((p) => {
      const pct = Math.max(0, Math.min(100, p.similarity * 100));
      return `<tr>
        <td${srcAttr} style="font-weight:600">${esc(p.source)}</td>
        <td class="num">${p.rank}</td>
        <td${tgtAttr}>${esc(p.target)}</td>
        <td class="num"><div class="score-cell"><div class="score-track"><div class="score-fill" style="width:${pct.toFixed(1)}%"></div></div><span>${p.similarity.toFixed(4)}</span></div></td>
        <td style="text-align:center">${badgeFor(p.status)}</td>
      </tr>`;
    }).join('') || '<tr><td colspan="5" style="text-align:center;padding:1.2rem;color:var(--ink-muted)">No matching aligned pairs.</td></tr>';
  }

  function renderHeatmap(hm) {
    const el = $('alnHeatmap');
    if (!hm || !hm.source_labels || !hm.source_labels.length) { el.innerHTML = ''; return; }
    const isArSrc = state.alignDir === 'ar-fr';
    const srcCls = isArSrc ? ' class="arabic" dir="rtl"' : '';
    const headCols = hm.target_labels.map((t) => `<th class="hm-col-head" title="${esc(t)}">${esc(t.length > 22 ? t.slice(0, 21) + '…' : t)}</th>`).join('');
    const bodyRows = hm.source_labels.map((s, i) => {
      const cells = hm.values[i].map((v, j) => {
        const { bg, fg } = heatmapColor(v);
        return `<td class="hm-cell" style="background:${bg};color:${fg}" title="${esc(s)} ↔ ${esc(hm.target_labels[j])} : ${v.toFixed(4)}">${v.toFixed(2)}</td>`;
      }).join('');
      return `<tr><th${srcCls} style="text-align:${isArSrc ? 'right' : 'left'}" title="${esc(s)}">${esc(s.length > 24 ? s.slice(0, 23) + '…' : s)}</th>${cells}</tr>`;
    }).join('');
    el.innerHTML = `<table class="hm-table"><thead><tr><th></th>${headCols}</tr></thead><tbody>${bodyRows}</tbody></table>`;
  }

  async function runAlignment() {
    const btn = $('runAlignBtn');
    const source_terms = parseLines($('alnSrcTerms').value);
    const target_terms = parseLines($('alnTgtTerms').value);
    if (!source_terms.length || !target_terms.length) {
      $('alnStatusBar').textContent = 'Enter at least one source term and one target term.';
      return;
    }
    const payload = {
      source_terms,
      target_terms,
      model: $('alnModelSel').value,
      top_k: parseInt($('alnTopKIn').value, 10),
      threshold: parseFloat($('alnThrIn').value),
      mutual_only: $('alnMutualOnly').checked,
    };
    btn.disabled = true;
    $('alnStatusBar').textContent = 'Computing cross-lingual alignment…';
    try {
      let data;
      const canUseApi = state.engine === 'fastapi' && state.neuralAvail;
      if (canUseApi) {
        const res = await fetch('./api/align', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      } else {
        data = await window.NCCoalsAlign.align({
          ...payload,
          useNeural: window.NCCoalsAlign.isNeuralReady(),
        });
      }
      state.lastAlignment = data;
      const s = data.stats;
      $('alnModelMeta').textContent = `${data.model_id} · ${data.embedding_dim}D embeddings · ${s.runtime_ms} ms`;
      $('alnStatusBar').textContent = `${data.model} · ${s.source_count}×${s.target_count} matrix · ${s.accepted_top1} aligned / ${s.null_top1} null`;
      $('alnKpiStrip').innerHTML = `
        <div class="kpi"><span>Aligned Top-1</span><strong>${s.accepted_top1} / ${s.source_count}</strong></div>
        <div class="kpi"><span>Null (&lt;θ)</span><strong>${s.null_top1}</strong></div>
        <div class="kpi"><span>Mean Top-1 Cos</span><strong>${s.mean_top1_similarity.toFixed(4)}</strong></div>
        <div class="kpi"><span>Embed Dim</span><strong>${data.embedding_dim}D</strong></div>
      `;
      renderAlignmentTable();
      renderHeatmap(data.heatmap);
    } catch (err) {
      $('alnStatusBar').textContent = `Alignment error: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  function applyAlignDirection(dir) {
    state.alignDir = dir;
    document.querySelectorAll('[data-aln-dir]').forEach((b) => b.classList.toggle('active', b.dataset.alnDir === dir));
    const isArSrc = dir === 'ar-fr';
    $('alnSrcLabel').textContent = isArSrc ? 'Arabic (AR)' : 'French (FR)';
    $('alnTgtLabel').textContent = isArSrc ? 'French (FR)' : 'Arabic (AR)';
    $('alnSrcTerms').classList.toggle('arabic', isArSrc);
    $('alnSrcTerms').dir = isArSrc ? 'rtl' : 'ltr';
    $('alnTgtTerms').classList.toggle('arabic', !isArSrc);
    $('alnTgtTerms').dir = isArSrc ? 'ltr' : 'rtl';
    if (state.presets && state.presets.alignment_demo) {
      const ad = state.presets.alignment_demo;
      $('alnSrcTerms').value = (isArSrc ? ad.ar : ad.fr).join('\n');
      $('alnTgtTerms').value = (isArSrc ? ad.fr : ad.ar).join('\n');
      $('alnGoldInput').value = ad.gold_pairs.map((p) => isArSrc ? `${p.source},${p.target}` : `${p.target},${p.source}`).join('\n');
    }
    runAlignment();
  }

  function initAlignmentStudio() {
    $('alnThrIn').addEventListener('input', () => {
      $('alnThrVal').textContent = Number($('alnThrIn').value).toFixed(2);
    });
    document.querySelectorAll('[data-aln-dir]').forEach((b) => b.addEventListener('click', () => applyAlignDirection(b.dataset.alnDir)));
    $('runAlignBtn').addEventListener('click', runAlignment);
    $('alnFilterIn').addEventListener('input', renderAlignmentTable);
    $('alnTopKIn').addEventListener('change', runAlignment);
    $('alnThrIn').addEventListener('change', runAlignment);
    $('alnMutualOnly').addEventListener('change', runAlignment);

    $('pullSrcBtn').addEventListener('click', () => {
      const lang = state.alignDir === 'ar-fr' ? 'ar' : 'fr';
      const list = state.extractedByLang[lang];
      if (!list || !list.length) {
        $('alnStatusBar').textContent = `Run Extraction Studio in ${lang.toUpperCase()} first to pull live terms.`;
        return;
      }
      $('alnSrcTerms').value = list.join('\n');
      runAlignment();
    });
    $('pullTgtBtn').addEventListener('click', () => {
      const lang = state.alignDir === 'ar-fr' ? 'fr' : 'ar';
      const list = state.extractedByLang[lang];
      if (!list || !list.length) {
        $('alnStatusBar').textContent = `Run Extraction Studio in ${lang.toUpperCase()} first to pull live terms.`;
        return;
      }
      $('alnTgtTerms').value = list.join('\n');
      runAlignment();
    });

    $('loadMiniLmBtn').addEventListener('click', async () => {
      const btn = $('loadMiniLmBtn');
      btn.disabled = true;
      try {
        await window.NCCoalsAlign.loadMiniLM((msg) => {
          btn.textContent = msg;
          $('alnStatusBar').textContent = msg;
        });
        btn.textContent = 'MiniLM Loaded ✓';
        $('alnModeNotice').innerHTML = '<strong>Real Neural Alignment Active:</strong> Running quantized <code>Xenova/paraphrase-multilingual-MiniLM-L12-v2</code> (384D) locally in your browser via Transformers.js ONNX/WebAssembly.';
        runAlignment();
      } catch (err) {
        btn.disabled = false;
        btn.textContent = 'Load MiniLM (Neural)';
        $('alnStatusBar').textContent = `Could not load MiniLM: ${err.message}`;
      }
    });

    $('alnExportCsvBtn').addEventListener('click', () => {
      if (!state.lastAlignment) return;
      const csv = window.NCCoalsAlign.toCsv(state.lastAlignment);
      const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `nc-coals-alignment-${state.alignDir}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    });

    $('runAlignEvalBtn').addEventListener('click', async () => {
      const goldPairs = parseLines($('alnGoldInput').value).map((line) => {
        const parts = line.split(/[,;\t]/);
        return parts.length >= 2 ? { source: parts[0].trim(), target: parts.slice(1).join(',').trim() } : null;
      }).filter(Boolean);
      if (!goldPairs.length) {
        $('alnEvalMeta').textContent = 'Provide at least one "source,target" line.';
        return;
      }
      const opts = {
        source_terms: parseLines($('alnSrcTerms').value),
        target_terms: parseLines($('alnTgtTerms').value),
        model: $('alnModelSel').value,
        top_k: parseInt($('alnTopKIn').value, 10),
        threshold: 0,
        mutual_only: false,
        useNeural: window.NCCoalsAlign.isNeuralReady(),
      };
      try {
        let res;
        if (state.engine === 'fastapi' && state.neuralAvail) {
          const r = await fetch('./api/align/evaluate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ ...opts, gold_pairs: goldPairs }),
          });
          res = await r.json();
          if (!r.ok) throw new Error(res.detail || `HTTP ${r.status}`);
        } else {
          res = await window.NCCoalsAlign.evaluate(opts, goldPairs);
        }
        const m = res.metrics;
        $('alnEvalMeta').textContent = `Evaluated Q=${res.queries_evaluated} (${res.model})`;
        $('alnEvalStrip').style.display = 'block';
        $('alnEvalStrip').innerHTML = `
          <div class="align-kpi-strip" style="margin-bottom:0">
            <div class="kpi"><span>Acc@1</span><strong>${m.acc_at_1.toFixed(2)}%</strong></div>
            <div class="kpi"><span>Acc@5</span><strong>${m.acc_at_5.toFixed(2)}%</strong></div>
            <div class="kpi"><span>Acc@10</span><strong>${m.acc_at_10.toFixed(2)}%</strong></div>
            <div class="kpi"><span>MRR</span><strong style="color:var(--accent)">${m.mrr.toFixed(4)}</strong></div>
          </div>`;
      } catch (err) {
        $('alnEvalMeta').textContent = `Eval error: ${err.message}`;
      }
    });

    applyAlignDirection('ar-fr');
  }

  /* ---------- Pyodide One-Click Loader ---------- */
  $('wasmBtn').addEventListener('click', async () => {
    const btn = $('wasmBtn');
    btn.disabled = true;
    try {
      await window.NCCoalsPyodide.init((msg) => {
        btn.textContent = msg;
        $('statusBar').textContent = msg;
      });
      const v = window.NCCoalsPyodide.versions();
      state.engine = 'pyodide';
      btn.style.display = 'none';
      $('engineStatus').innerHTML = `<span class="engine-dot"></span>Python WASM`;
      $('engineStatus').title = `Real in-browser Python · NumPy ${v.numpy} · SciPy ${v.scipy} · sklearn ${v.sklearn}`;
      runExtraction();
    } catch (err) {
      btn.disabled = false;
      btn.textContent = 'Run Real Python';
      $('statusBar').textContent = `Pyodide load error: ${err.message} (staying on instant browser engine).`;
    }
  });

  /* ---------- Bootstrap ---------- */
  async function init() {
    syncSliderLabels();
    // 1. Try local FastAPI backend first
    try {
      const hRes = await fetch('./api/health', { cache: 'no-store' });
      if (hRes.ok) {
        const health = await hRes.json();
        const [pRes, bRes] = await Promise.all([fetch('./api/presets'), fetch('./api/benchmarks')]);
        state.presets = await pRes.json();
        state.benchmarks = await bRes.json();
        state.engine = 'fastapi';
        state.neuralAvail = Boolean(health.neural && health.neural.sentence_transformers);
        $('engineStatus').innerHTML = `<span class="engine-dot"></span>Python Ready`;
        $('engineStatus').title = `FastAPI · NumPy ${health.versions.numpy} · SciPy ${health.versions.scipy} · sklearn ${health.versions.sklearn}`;
        renderBenchmarks(state.benchmarks);
        setLanguage('fr', true);
        initAlignmentStudio();
        return;
      }
    } catch (_) {
      // Static hosting (GitHub Pages) — fall through cleanly
    }

    // 2. GitHub Pages Static Mode (instant JS engine + optional Pyodide & Transformers.js MiniLM)
    try {
      const res = await fetch('./static_data.json?v=3');
      const staticData = await res.json();
      state.presets = staticData.presets;
      state.benchmarks = staticData.benchmarks;
      state.engine = 'js';
      $('docsLink').style.display = 'none';
      $('wasmBtn').style.display = 'inline-flex';
      $('engineStatus').innerHTML = `<span class="engine-dot"></span>Live Demo`;
      $('engineStatus').title = 'Instant client-side engine active — click "Run Real Python" for Pyodide WASM or "Load MiniLM" in Alignment Studio.';
      renderBenchmarks(state.benchmarks);
      setLanguage('fr', true);
      initAlignmentStudio();
    } catch (err) {
      $('engineStatus').classList.add('offline');
      $('engineStatus').innerHTML = `<span class="engine-dot"></span>Load Error`;
      $('statusBar').textContent = `Startup error: ${err.message}`;
    }
  }
  init();
})();

/* Pure Client-Side NC-COALS Mirror Engine (used on GitHub Pages before Pyodide WASM loads) */
window.NCCoalsClient = (() => {
  'use strict';

  const STOP_FULL = {
    fr: new Set([
      'le','la','les','un','une','des','du','de','d','l','au','aux','à','a','en','dans','par','pour','sur','sous',
      'avec','sans','entre','vers','chez','ce','cet','cette','ces','qui','que','quoi','dont','où','ou','et','mais',
      'donc','or','ni','car','est','sont','était','être','avoir','ont','fait','font','il','elle','ils','elles',
      'on','nous','vous','se','sa','son','ses','leur','leurs','plus','moins','très','comme','aussi','tous','tout',
      'toute','toutes','ne','pas','n','s','y','qu','c','j','m','t'
    ]),
    ar: new Set([
      'في','من','على','إلى','الى','عن','مع','بين','حتى','منذ','خلال','عند','حول','ضد','نحو','ضمن','بوصفها','مثل','كما',
      'هو','هي','هم','هن','أنا','نحن','هذا','هذه','ذلك','تلك','الذي','التي','الذين','اللواتي','ما','لا','لم','لن',
      'إن','أن','ان','أو','او','و','ف','ب','ل','ك','قد','كان','كانت','يكون','تكون','تم','ثم','إذ','إذا','أي','غير','كل','بعض',
      'أكثر','أقل','جدا','فقط','مجرد','هنا','هناك','عبر','دون','بعد','قبل','فوق','تحت','بشكل','لها','له','بها','به','فيها','فيه'
    ])
  };
  const STOP_RESTR = {
    fr: new Set(['le','la','les','un','une','et','est','sont','dans','en','pour','par','sur','ce','cette','ces','qui','que','il','elle','ont','avec']),
    ar: new Set(['في','من','على','الى','إلى','عن','و','أو','او','هو','هي','هذا','هذه','كان','كانت','أن','ان','ما','لا'])
  };
  const GATE = {
    fr: {
      meta: new Set(['portail','catégorie','categorie','édition','edition','thème','theme','article','page','ensemble','élément','éléments']),
      verbs: new Set(['désigne','designe','inclut','appartiennent','vise','présenter','presente','montre','montrent','reunit','réunit','assurent','renforcent','illustrent','témoignent','temoignent','constituent','appuient','reste','font','partie','faisant','nécessitant','necessitant','être','avoir']),
      bareAdj: new Set(['archéologique','archeologique','historique','culturel','culturelle','traditionnel','traditionnelle','immatériel','immateriel','matériel','materiel','mondial','mondiale','national','nationale','ancien','ancienne','vivant','vivante','riche','général','generale','important','importante','locale','local','remarquable','social','sociale','populaire','scientifique','industriel'])
    },
    ar: {
      meta: new Set(['بوابة','بوابه','صفحة','صفحه','موضوع','تصنيف','تعريف','مصطلح','شيء','اخر','آخر','نوع','مدخل','مدخلا','عنصر','مجال','مجالا','مواد']),
      verbs: new Set(['يعتبر','تعتبر','يمثل','تمثل','يشمل','تضم','تعتمد','تهتم','تعكس','تبرز','يحفظ','يؤدي','تعمل','تتعرض','بأنه','بانه']),
      bareAdj: new Set(['ثقافي','ثقافيه','تاريخي','تاريخيه','اثري','اثريه','أثري','أثرية','شامل','شامله','انساني','انسانيه','إنساني','علمي','تقليدي','تقليديه','مادي','ماديه','لامادي','عام','عاما','عامة','واسع','واسعا','بارز','بارزه','اصيل','اصيله','قديم','قديمه','اساسي','اساسيه','جماعي','جماعيه','عالمي','عالميه','وطني','وطنيه','جزائري','جزائريه'])
    }
  };

  const AR_RE = /[\p{Script=Arabic}\p{M}]+|[\p{Script=Latin}\p{M}]+(?:[’'-][\p{Script=Latin}\p{M}]+)*/gu;
  const FR_RE = /\p{L}[\p{L}\p{M}]*(?:[’'][\p{L}\p{M}]+)*(?:-[\p{L}\p{M}]+)*/gu;
  const DIAC_RE = /[\u064b-\u065f\u0670\u06d6-\u06ed\u0640]/g;

  const tokenize = (s, lang) => ((s.match(lang === 'ar' ? AR_RE : FR_RE) || []).filter((w) => /\p{L}/u.test(w)));
  function normTok(w, lang, mode, unifiedAr) {
    if (mode === 'P0') return w;
    if (lang === 'ar') {
      let s = w.normalize('NFKC').replace(DIAC_RE, '').replace(/[أإآٱ]/g, 'ا').replace(/ى/g, 'ي');
      if (unifiedAr) s = s.replace(/ة/g, 'ه').replace(/ئ/g, 'ي').replace(/ؤ/g, 'و');
      return s;
    }
    return w.normalize('NFC').toLowerCase().replace(/’/g, "'");
  }
  const getStop = (lang, mode, unifiedAr) => {
    const out = new Set();
    (mode === 'P5' ? STOP_RESTR[lang] : STOP_FULL[lang]).forEach((w) => out.add(normTok(w, lang, 'P1', unifiedAr)));
    return out;
  };

  const mulberry32 = (seed) => {
    let a = seed >>> 0;
    return () => {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const vecNorm = (v) => Math.sqrt(dot(v, v));
  const normVec = (v) => { const n = vecNorm(v); if (n > 1e-12) for (let i = 0; i < v.length; i++) v[i] /= n; return v; };
  const spMV = (rows, x, n) => {
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const r = rows[i]; let s = 0;
      for (let k = 0; k < r.length; k++) s += r[k].v * x[r[k].j];
      y[i] = s;
    }
    return y;
  };

  function rankPct(vals) {
    const m = vals.length;
    if (m <= 1) return vals.map(() => 1.0);
    const idx = vals.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
    const out = new Array(m);
    for (let i = 0; i < m;) {
      let j = i;
      while (j + 1 < m && idx[j + 1].v === idx[i].v) j++;
      const p = ((i + 1 + j + 1) / 2 - 1) / (m - 1);
      for (let k = i; k <= j; k++) out[idx[k].i] = p;
      i = j + 1;
    }
    return out;
  }

  function posGate(toks, lang, stopFull, penalty) {
    const lex = GATE[lang];
    if (!toks.length) return [penalty, 'empty'];
    if (toks.some((t) => lex.meta.has(t))) return [penalty, 'metadata'];
    if (toks.length === 1) {
      const w = toks[0];
      if (stopFull.has(w)) return [penalty, 'stopword'];
      if (lex.verbs.has(w)) return [penalty, 'verb/meta'];
      if (lex.bareAdj.has(w)) return [penalty, 'bare adj'];
      return [1.0, 'nominal'];
    }
    if (stopFull.has(toks[0]) || stopFull.has(toks[toks.length - 1])) return [penalty, 'boundary stop'];
    if (lex.verbs.has(toks[0]) || lex.verbs.has(toks[toks.length - 1])) return [penalty, 'verb boundary'];
    if (toks.every((t) => lex.bareAdj.has(t) || stopFull.has(t))) return [penalty, 'adj fragment'];
    return [1.0, 'valid NP'];
  }

  function extractCore(cfg) {
    const t0 = performance.now();
    const {
      text = '', lang = 'fr', mode = 'P1', unified_ar = true, window_size = 2,
      vocab_cap = 5000, svd_dim = 50, svd_n_iter = 5, random_state = 42,
      max_ngram = 4, min_freq = 1, top_k = 100, beta = 0.55, gamma = 0.35, alpha = 0.40,
      gate_penalty = 0.15, use_contrastive = true, use_cohesion = true, use_gate = true,
      use_dual_stream = true, use_cvalue = true, positive_seeds = [], negative_seeds = []
    } = cfg;

    const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
    const stopFull = getStop(lang, 'P2', unified_ar);
    const stopAct = getStop(lang, mode, unified_ar);
    const strip = mode === 'P2' || mode === 'P5';

    const rawSurfLines = [], sRaw = [], sClean = [], sCoals = [];
    const surfCounts = new Map(), surfBest = new Map();
    let inputTokens = 0, removedStops = 0, normChanges = 0;

    for (const line of lines) {
      const toks = tokenize(line, lang);
      if (!toks.length) continue;
      const rn = [], cn = [], xn = [];
      for (const w of toks) {
        inputTokens++;
        const n = normTok(w, lang, mode === 'P0' ? 'P0' : 'P1', unified_ar);
        const nc = normTok(w, lang, 'P1', unified_ar);
        if (n !== w) normChanges++;
        rn.push(n);
        const ck = n + '\0' + w;
        const c = (surfCounts.get(ck) || 0) + 1;
        surfCounts.set(ck, c);
        if (!surfBest.has(n) || c > (surfCounts.get(n + '\0' + surfBest.get(n)) || 0)) surfBest.set(n, w);
        if (!stopFull.has(nc)) cn.push(n);
        if (strip && stopAct.has(nc)) removedStops++;
        else xn.push(n);
      }
      if (rn.length) { rawSurfLines.push(toks); sRaw.push(rn); }
      if (cn.length) sClean.push(cn);
      if (xn.length) sCoals.push(xn);
    }

    const vFreq = new Map();
    sCoals.forEach((l) => l.forEach((w) => vFreq.set(w, (vFreq.get(w) || 0) + 1)));
    const sortedV = Array.from(vFreq.entries()).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    const activeV = sortedV.slice(0, Math.min(vocab_cap, 1200));
    const n = activeV.length;
    if (n < 4) throw new Error('Input corpus is too small (need at least 4 distinct tokens).');

    const vocab = new Map(), vWords = new Array(n);
    for (let i = 0; i < n; i++) { vocab.set(activeV[i][0], i); vWords[i] = activeV[i][0]; }

    const pair = new Map(), rowSum = new Float64Array(n);
    let total = 0;
    for (const sent of sCoals) {
      const ids = sent.map((w) => vocab.has(w) ? vocab.get(w) : -1);
      for (let i = 0; i < ids.length; i++) {
        const a = ids[i]; if (a < 0) continue;
        for (let d = 1; d <= window_size; d++) {
          if (i + d >= ids.length) break;
          const b = ids[i + d]; if (b < 0) continue;
          const wt = window_size + 1 - d;
          pair.set(a * n + b, (pair.get(a * n + b) || 0) + wt);
          pair.set(b * n + a, (pair.get(b * n + a) || 0) + wt);
          rowSum[a] += wt; rowSum[b] += wt; total += 2 * wt;
        }
      }
    }

    const adj = Array.from({ length: n }, () => []);
    const aLookup = new Map();
    let posCells = 0, froSq = 0;
    pair.forEach((mij, key) => {
      const i = Math.floor(key / n), j = key - i * n;
      const ri = rowSum[i], sj = rowSum[j];
      const den = Math.sqrt(ri * (total - ri) * sj * (total - sj));
      if (den <= 0) return;
      const rho = (total * mij - ri * sj) / den;
      if (rho > 0) {
        const av = Math.sqrt(rho);
        adj[i].push({ j, v: av });
        aLookup.set(key, av);
        froSq += av * av;
        posCells++;
      }
    });
    if (!posCells) throw new Error('Positive correlation matrix is empty; try more text or wider window.');

    const d = Math.max(2, Math.min(svd_dim, n - 1, 64));
    const rng = mulberry32(random_state);
    const Q = [];
    for (let c = 0; c < d; c++) {
      const v = new Float64Array(n);
      for (let i = 0; i < n; i++) v[i] = rng() - 0.5;
      for (let p = 0; p < Q.length; p++) { const pr = dot(v, Q[p]); for (let i = 0; i < n; i++) v[i] -= pr * Q[p][i]; }
      Q.push(normVec(v));
    }
    const iters = Math.min(svd_n_iter, 6);
    for (let it = 0; it < iters; it++) {
      for (let c = 0; c < d; c++) Q[c] = spMV(adj, spMV(adj, Q[c], n), n);
      for (let c = 0; c < d; c++) {
        for (let p = 0; p < c; p++) { const pr = dot(Q[c], Q[p]); for (let i = 0; i < n; i++) Q[c][i] -= pr * Q[p][i]; }
        normVec(Q[c]);
      }
    }
    const sigmas = new Float64Array(d);
    let capSq = 0;
    for (let c = 0; c < d; c++) { sigmas[c] = vecNorm(spMV(adj, Q[c], n)); capSq += sigmas[c] * sigmas[c]; }
    const emb = Array.from({ length: n }, (_, i) => {
      const e = new Float64Array(d);
      for (let c = 0; c < d; c++) e[c] = Q[c][i] * sigmas[c];
      return normVec(e);
    });
    const expVar = froSq > 0 ? Math.min(1, capSq / froSq) : 0;

    const parseS = (arr) => Array.from(new Set(arr.flatMap((s) => tokenize(s, lang)).map((w) => normTok(w, lang, mode === 'P0' ? 'P0' : 'P1', unified_ar))));
    const posList = parseS(positive_seeds), negList = parseS(negative_seeds);
    const posIds = posList.filter((s) => vocab.has(s)).map((s) => vocab.get(s));
    const negIds = negList.filter((s) => vocab.has(s)).map((s) => vocab.get(s));
    const centroid = (ids) => {
      const c = new Float64Array(d);
      if (!ids.length) return c;
      ids.forEach((id) => { for (let k = 0; k < d; k++) c[k] += emb[id][k]; });
      return normVec(c);
    };
    const cPos = centroid(posIds), cNeg = centroid(negIds);
    const effB = use_contrastive ? beta : 0;
    const tokS = new Float64Array(n);
    for (let i = 0; i < n; i++) tokS[i] = (posIds.length ? dot(emb[i], cPos) : 0) - effB * (negIds.length ? dot(emb[i], cNeg) : 0);

    const fRawM = new Map(), fClnM = new Map(), dispM = new Map(), toksM = new Map();
    for (let li = 0; li < rawSurfLines.length; li++) {
      const sl = rawSurfLines[li], nl = sRaw[li];
      for (let i = 0; i < nl.length; i++) {
        const fs = stopFull.has(normTok(sl[i], lang, 'P1', unified_ar));
        for (let k = 1; k <= max_ngram; k++) {
          if (i + k > nl.length) break;
          if (k === 1 && fs) continue;
          if (k > 1 && (fs || stopFull.has(normTok(sl[i + k - 1], lang, 'P1', unified_ar)))) continue;
          const sub = nl.slice(i, i + k), key = sub.join(' ');
          fRawM.set(key, (fRawM.get(key) || 0) + 1);
          if (!dispM.has(key)) { dispM.set(key, sl.slice(i, i + k).join(' ')); toksM.set(key, sub); }
        }
      }
    }
    for (const nl of sClean) {
      for (let i = 0; i < nl.length; i++) {
        for (let k = 2; k <= max_ngram; k++) {
          if (i + k > nl.length) break;
          const sub = nl.slice(i, i + k), key = sub.join(' ');
          fClnM.set(key, (fClnM.get(key) || 0) + 1);
          if (!dispM.has(key) && use_dual_stream) { dispM.set(key, sub.map((t) => surfBest.get(t) || t).join(' ')); toksM.set(key, sub); }
        }
      }
    }

    const cands = [];
    let oov = 0;
    dispM.forEach((term, key) => {
      const toks = toksM.get(key), k = toks.length;
      const f_raw = fRawM.get(key) || 0, f_clean = fClnM.get(key) || 0;
      const f_dual = use_dual_stream ? Math.max(f_raw, f_clean) : f_raw;
      if (f_dual < min_freq) return;
      if (k === 1 && toks[0].length < 2) return;
      const ids = toks.map((t) => vocab.has(t) ? vocab.get(t) : -1);
      if (ids.some((id) => id < 0)) { oov++; return; }
      const sem = ids.reduce((s, id) => s + tokS[id], 0) / k;
      let coh = 0;
      if (k >= 2) {
        let sa = 0; for (let i = 0; i < k - 1; i++) sa += aLookup.get(ids[i] * n + ids[i + 1]) || 0;
        coh = sa / (k - 1);
      }
      const phrase = sem + (use_cohesion && k >= 2 ? gamma * coh : 0);
      const [gate, gate_reason] = use_gate ? posGate(toks, lang, stopFull, gate_penalty) : [1.0, 'off'];
      cands.push({ key, term, tokens: k, f_raw, f_clean, f_dual, semantic_score: +sem.toFixed(5), cohesion: +coh.toFixed(5), phrase_coals: +phrase.toFixed(5), gate: +gate.toFixed(3), gate_reason, cvalue_dual: 0, score: 0 });
    });

    const padded = cands.map((c) => [c.tokens, ' ' + c.key + ' ', c.f_dual]);
    for (const c of cands) {
      if (c.tokens === 1) c.cvalue_dual = +(Math.log2(1 + Math.max(c.f_raw, c.f_dual)) * Math.max(c.semantic_score, 0)).toFixed(5);
      else {
        const needle = ' ' + c.key + ' ';
        let sl = 0, cnt = 0;
        for (const [ok, pk, f] of padded) if (ok > c.tokens && pk.includes(needle)) { sl += f; cnt++; }
        const effF = cnt > 0 ? Math.max(0, c.f_dual - sl / cnt) : c.f_dual;
        c.cvalue_dual = +(Math.log2(c.tokens + 1) * effF).toFixed(5);
      }
    }

    if (cands.length) {
      const rpC = rankPct(cands.map((c) => c.phrase_coals));
      const rpV = rankPct(cands.map((c) => c.cvalue_dual));
      cands.forEach((c, i) => {
        const fused = use_cvalue ? alpha * rpC[i] + (1 - alpha) * rpV[i] : rpC[i];
        c.score = +(c.gate * fused).toFixed(5);
      });
    }
    cands.sort((a, b) => b.score - a.score || b.phrase_coals - a.phrase_coals || a.key.localeCompare(b.key));
    cands.forEach((c, i) => { c.rank = i + 1; });

    const posSet = new Set(posList), negSet = new Set(negList);
    const pts = [];
    for (let i = 0; i < n; i++) {
      const w = vWords[i];
      if (stopFull.has(w) && !posSet.has(w) && !negSet.has(w)) continue;
      pts.push({ word: surfBest.get(w) || w, norm: w, x: +emb[i][0].toFixed(5), y: +(emb[i][1] || 0).toFixed(5), score: +tokS[i].toFixed(4), freq: vFreq.get(w) || 0, kind: posSet.has(w) ? 'pos' : negSet.has(w) ? 'neg' : 'vocab' });
    }
    const plot = pts.filter((p) => p.kind !== 'vocab').concat(pts.filter((p) => p.kind === 'vocab').sort((a, b) => b.score - a.score || b.freq - a.freq).slice(0, 72));
    const lookup = new Map(cands.map((c) => [c.key, c]));

    return {
      candidates: cands.slice(0, top_k),
      all_scored_count: cands.length,
      plot_points: plot,
      stats: {
        input_lines: lines.length, nonempty_lines: sRaw.length, input_tokens: inputTokens,
        coals_tokens: sCoals.reduce((s, l) => s + l.length, 0), clean_tokens: sClean.reduce((s, l) => s + l.length, 0),
        removed_stopwords: removedStops, normalization_changes: normChanges,
        unique_raw_types: sortedV.length, unique_coals_types: sortedV.length,
        active_vocab: n, raw_pair_cells: pair.size, positive_cells: posCells,
        svd_dim: d, explained_variance: +expVar.toFixed(4),
        pos_seeds_matched: posIds.length, pos_seeds_total: posList.length,
        neg_seeds_matched: negIds.length, neg_seeds_total: negList.length,
        scored_candidates: cands.length, unscored_oov_candidates: oov,
        runtime_ms: +(performance.now() - t0).toFixed(2)
      },
      _lookup: lookup,
      _all: cands
    };
  }

  return {
    extract(cfg) {
      const r = extractCore(cfg);
      delete r._lookup; delete r._all;
      return r;
    },
    compare(cfg, stepsMap, stepA, stepB) {
      const applyP = (id) => ({ ...cfg, ...stepsMap[id] });
      const ra = extractCore(applyP(stepA));
      const rb = extractCore(applyP(stepB));
      const deltas = rb.candidates.slice(0, 25).map((item) => {
        const prev = ra._lookup.get(item.key);
        const rankA = prev ? prev.rank : null;
        return { term: item.term, tokens: item.tokens, rank_a: rankA, rank_b: item.rank, delta: rankA !== null ? rankA - item.rank : null, score_b: item.score, gate: item.gate };
      });
      return {
        step_a: { id: stepA, label: stepsMap[stepA].label, stats: ra.stats, top: ra.candidates.slice(0, 25) },
        step_b: { id: stepB, label: stepsMap[stepB].label, stats: rb.stats, top: rb.candidates.slice(0, 25) },
        deltas
      };
    },
    evaluate(cfg, goldItems) {
      const r = extractCore({ ...cfg, top_k: 5000 });
      const labelMap = new Map();
      for (const it of goldItems) {
        const term = (it.term || '').trim(), lbl = (it.label || '').trim().toUpperCase();
        if (!term || !['Y', 'N', 'U'].includes(lbl)) continue;
        const key = tokenize(term, cfg.lang).map((t) => normTok(t, cfg.lang, cfg.mode === 'P0' ? 'P0' : 'P1', cfg.unified_ar)).join(' ');
        if (key) labelMap.set(key, lbl);
      }
      let ty = 0, tn = 0, tu = 0;
      labelMap.forEach((v) => { if (v === 'Y') ty++; else if (v === 'N') tn++; else tu++; });
      const judged = r._all.filter((c) => ['Y', 'N'].includes(labelMap.get(c.key))).map((c) => ({ rank: c.rank, term: c.term, score: c.score, label: labelMap.get(c.key) }));
      const arr = judged.map((x) => x.label === 'Y' ? 1 : 0);
      const metrics = [10, 25, 50, 100].map((k) => {
        const sub = arr.slice(0, k), n = sub.length, tp = sub.reduce((a, b) => a + b, 0);
        const prec = n ? tp / n : 0, rec = ty ? tp / ty : 0, f1 = (prec + rec) ? 2 * prec * rec / (prec + rec) : 0;
        const dcg = sub.reduce((s, v, i) => s + v / Math.log2(i + 2), 0);
        let idl = 0; for (let i = 0; i < Math.min(n, ty); i++) idl += 1 / Math.log2(i + 2);
        return { k, retrieved: n, tp, precision: +(prec * 100).toFixed(2), pool_recall: +(rec * 100).toFixed(2), pool_f1: +(f1 * 100).toFixed(2), ndcg: +(idl ? dcg / idl : 0).toFixed(4) };
      });
      return { stats: r.stats, evaluation: { pool: { Y: ty, N: tn, U: tu, scorable_YN: judged.length }, metrics, top_judged: judged.slice(0, 50) } };
    },
    toCsv(cands) {
      const cols = ['rank', 'term', 'tokens', 'f_raw', 'f_clean', 'f_dual', 'semantic_score', 'cohesion', 'phrase_coals', 'cvalue_dual', 'gate_pos', 'gate_reason', 'nc_coals_score'];
      const lines = [cols.join(',')];
      cands.forEach((c) => lines.push([c.rank, `"${String(c.term).replace(/"/g, '""')}"`, c.tokens, c.f_raw, c.f_clean, c.f_dual, c.semantic_score, c.cohesion, c.phrase_coals, c.cvalue_dual, c.gate, c.gate_reason, c.score].join(',')));
      return '\ufeff' + lines.join('\n');
    }
  };
})();

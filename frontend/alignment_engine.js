/* Cross-Lingual Alignment Engine for Browser / GitHub Pages
   - Primary neural mode: real Xenova/paraphrase-multilingual-MiniLM-L12-v2 (ONNX/WASM via Transformers.js)
   - Instant preview mode: lightweight domain concept-overlap proxy so UI works immediately before downloading ONNX weights
*/
window.NCCoalsAlign = (() => {
  'use strict';

  const TRANSFORMERS_ESM = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.3.3';
  const BROWSER_MODEL_ID = 'Xenova/paraphrase-multilingual-MiniLM-L12-v2';

  let extractor = null;
  let loadingPromise = null;
  let neuralReady = false;

  // Lightweight multilingual heritage concept glosses strictly for instant offline preview mode
  const CONCEPT_KEYS = [
    ['heritage', ['تراث', 'موروث', 'patrimoine']],
    ['cultural', ['ثقاف', 'culture', 'culturel']],
    ['world', ['عالمي', 'mondial', 'unesco']],
    ['tangible', ['مادي', 'matériel', 'materiel']],
    ['intangible', ['لامادي', 'غير مادي', 'immatériel', 'immateriel']],
    ['protection', ['حماية', 'حمايه', 'protection', 'sauvegarde', 'convention', 'اتفاقية', 'اتفاقيه']],
    ['preservation', ['حفاظ', 'صون', 'إحياء', 'احياء', 'préservation', 'preservation', 'conservation']],
    ['customs', ['عادات', 'coutumes', 'rites', 'طقوس']],
    ['traditions', ['تقاليد', 'تقليدي', 'tradition', 'traditions', 'populaires']],
    ['list', ['قائمة', 'قائمه', 'liste']],
    ['sites', ['مواقع', 'معالم', 'sites', 'classés', 'classes', 'monuments', 'آثار', 'أثرية', 'اثريه']],
    ['written', ['كتب', 'مكتوب', 'مخطوطات', 'écrit', 'ecrit', 'manuscrits', 'archives']],
    ['architecture', ['عمارة', 'عماره', 'معماري', 'architecture', 'architectural']],
    ['music', ['موسيقى', 'موسيقي', 'مالوف', 'شعبي', 'musique', 'malouf', 'chaâbi', 'chaabi']],
    ['craft', ['حرف', 'فخار', 'نسيج', 'تطريز', 'زخارف', 'artisanat', 'poterie', 'tissage', 'broderie']],
    ['costume', ['أزياء', 'ازياء', 'ملابس', 'costume']],
    ['knowledge', ['معارف', 'خبرات', 'savoirs']],
    ['industrial', ['صناعي', 'industriel']],
    ['geological', ['جيولوجي', 'géologique', 'geologique']],
  ];

  const normText = (s) => String(s || '')
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[\u064b-\u065f\u0670\u0640]/g, '')
    .replace(/[أإآٱ]/g, 'ا')
    .replace(/ى/g, 'ي')
    .replace(/ة/g, 'ه')
    .trim();

  function previewEmbed(term) {
    const nt = normText(term);
    const vec = new Float32Array(CONCEPT_KEYS.length);
    for (let i = 0; i < CONCEPT_KEYS.length; i++) {
      const kws = CONCEPT_KEYS[i][1];
      let hits = 0;
      for (const kw of kws) {
        if (nt.includes(normText(kw))) hits += 1;
      }
      if (hits > 0) vec[i] = 1.0 + 0.15 * (hits - 1);
    }
    return vec;
  }

  function cosine(a, b) {
    let d = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    const den = Math.sqrt(na) * Math.sqrt(nb);
    return den > 1e-12 ? Math.max(-1, Math.min(1, d / den)) : 0;
  }

  async function loadMiniLM(onStatus) {
    if (neuralReady && extractor) return extractor;
    if (loadingPromise) return loadingPromise;
    loadingPromise = (async () => {
      onStatus?.('Loading Transformers.js runtime…');
      const { pipeline } = await import(TRANSFORMERS_ESM);
      onStatus?.('Downloading quantized MiniLM-L12-v2…');
      extractor = await pipeline('feature-extraction', BROWSER_MODEL_ID, {
        dtype: 'q8',
        progress_callback: (info) => {
          if (info && info.status === 'progress' && typeof info.progress === 'number') {
            onStatus?.(`Loading MiniLM… ${Math.round(info.progress)}%`);
          }
        },
      });
      neuralReady = true;
      onStatus?.('MiniLM ready in browser');
      return extractor;
    })();
    try {
      return await loadingPromise;
    } catch (err) {
      loadingPromise = null;
      throw err;
    }
  }

  async function encodeNeural(texts) {
    const fn = await loadMiniLM();
    const out = await fn(texts, { pooling: 'mean', normalize: true });
    const dim = out.dims[out.dims.length - 1];
    const data = out.data;
    const vecs = [];
    for (let i = 0; i < texts.length; i++) {
      vecs.push(data.slice(i * dim, (i + 1) * dim));
    }
    return { vecs, dim };
  }

  function buildResultFromEmbeddings(src, tgt, embS, embT, dim, modelKey, modelId, topK, threshold, mutualOnly, t0) {
    const nS = src.length, nT = tgt.length;
    const sim = Array.from({ length: nS }, (_, i) =>
      Array.from({ length: nT }, (_, j) => cosine(embS[i], embT[j]))
    );
    const bestTForS = sim.map((row) => row.reduce((bi, v, j) => (v > row[bi] ? j : bi), 0));
    const bestSForT = Array.from({ length: nT }, (_, j) =>
      sim.reduce((bi, row, i) => (row[j] > sim[bi][j] ? i : bi), 0)
    );

    const k = Math.max(1, Math.min(topK, nT));
    const alignments = [];
    const flat_pairs = [];

    for (let i = 0; i < nS; i++) {
      const order = Array.from({ length: nT }, (_, j) => j).sort((a, b) => sim[i][b] - sim[i][a]);
      const matches = [];
      for (let r = 0; r < k; r++) {
        const j = order[r];
        const score = sim[i][j];
        const mutual = bestTForS[i] === j && bestSForT[j] === i;
        const above = score >= threshold;
        let status = 'null';
        if (mutualOnly && !mutual) status = 'non_mutual';
        else if (above && mutual) status = 'mutual';
        else if (above) status = 'aligned';

        const entry = {
          rank: r + 1,
          target: tgt[j],
          target_index: j,
          similarity: +score.toFixed(4),
          mutual,
          above_threshold: above,
          status,
        };
        matches.push(entry);
        flat_pairs.push({
          source: src[i],
          rank: r + 1,
          target: tgt[j],
          similarity: +score.toFixed(4),
          mutual,
          status,
        });
      }
      const best = matches[0];
      alignments.push({
        source: src[i],
        source_index: i,
        best_target: best.similarity >= threshold && (!mutualOnly || best.mutual) ? best.target : null,
        best_similarity: best.similarity,
        best_status: best.status,
        matches,
      });
    }

    const hmS = Math.min(nS, 20), hmT = Math.min(nT, 20);
    const accepted = alignments.filter((a) => a.best_target !== null).length;
    const meanTop1 = alignments.reduce((s, a) => s + a.best_similarity, 0) / alignments.length;

    return {
      model: modelKey,
      model_id: modelId,
      embedding_dim: dim,
      stats: {
        source_count: nS,
        target_count: nT,
        accepted_top1: accepted,
        null_top1: nS - accepted,
        threshold,
        mutual_only: mutualOnly,
        mean_top1_similarity: +meanTop1.toFixed(4),
        runtime_ms: +(performance.now() - t0).toFixed(2),
      },
      alignments,
      flat_pairs,
      heatmap: {
        source_labels: src.slice(0, hmS),
        target_labels: tgt.slice(0, hmT),
        values: sim.slice(0, hmS).map((row) => row.slice(0, hmT).map((v) => +v.toFixed(4))),
      },
    };
  }

  async function align(opts) {
    const t0 = performance.now();
    const src = (opts.source_terms || []).map((s) => s.trim()).filter(Boolean);
    const tgt = (opts.target_terms || []).map((t) => t.trim()).filter(Boolean);
    if (!src.length || !tgt.length) throw new Error('Enter at least one source term and one target term.');

    if (opts.useNeural && neuralReady) {
      const sEnc = await encodeNeural(src);
      const tEnc = await encodeNeural(tgt);
      return buildResultFromEmbeddings(src, tgt, sEnc.vecs, tEnc.vecs, sEnc.dim, 'minilm-wasm', BROWSER_MODEL_ID, opts.top_k, opts.threshold, opts.mutual_only, t0);
    }

    const embS = src.map(previewEmbed);
    const embT = tgt.map(previewEmbed);
    return buildResultFromEmbeddings(src, tgt, embS, embT, CONCEPT_KEYS.length, 'preview', 'Heritage Concept Preview (click Load MiniLM for neural)', opts.top_k, opts.threshold, opts.mutual_only, t0);
  }

  async function evaluate(opts, goldPairs) {
    const goldMap = new Map();
    for (const p of goldPairs) {
      const s = (p.source || '').trim().toLowerCase();
      const t = (p.target || '').trim().toLowerCase();
      if (s && t) {
        if (!goldMap.has(s)) goldMap.set(s, new Set());
        goldMap.get(s).add(t);
      }
    }
    const queries = (opts.source_terms || []).map((s) => s.trim()).filter((s) => s && goldMap.has(s.toLowerCase()));
    if (!queries.length) throw new Error('No gold pair sources matched the active source term list.');

    const res = await align({ ...opts, source_terms: queries, top_k: opts.target_terms.length, threshold: 0.0, mutual_only: false });
    let a1 = 0, a5 = 0, a10 = 0, rrSum = 0;
    const details = queries.map((qSrc, idx) => {
      const refs = goldMap.get(qSrc.toLowerCase());
      const aln = res.alignments[idx];
      let found = null;
      for (const m of aln.matches) {
        if (refs.has(m.target.toLowerCase())) { found = m.rank; break; }
      }
      if (found !== null) {
        if (found <= 1) a1++;
        if (found <= 5) a5++;
        if (found <= 10) a10++;
        rrSum += 1 / found;
      }
      return {
        source: qSrc,
        expected: Array.from(refs)[0],
        top_predicted: aln.matches[0].target,
        top_similarity: aln.matches[0].similarity,
        first_gold_rank: found,
        reciprocal_rank: found ? +(1 / found).toFixed(4) : 0,
      };
    });
    const q = queries.length;
    return {
      model: res.model,
      model_id: res.model_id,
      queries_evaluated: q,
      metrics: {
        acc_at_1: +(100 * a1 / q).toFixed(2),
        acc_at_5: +(100 * a5 / q).toFixed(2),
        acc_at_10: +(100 * a10 / q).toFixed(2),
        mrr: +(rrSum / q).toFixed(4),
      },
      details,
    };
  }

  function toCsv(result) {
    const lines = ['source_term,rank,target_term,cosine_similarity,mutual_1to1,status,model'];
    (result.flat_pairs || []).forEach((p) => {
      lines.push([
        `"${String(p.source).replace(/"/g, '""')}"`,
        p.rank,
        `"${String(p.target).replace(/"/g, '""')}"`,
        p.similarity,
        p.mutual,
        p.status,
        result.model,
      ].join(','));
    });
    return '\ufeff' + lines.join('\n');
  }

  return {
    isNeuralReady: () => neuralReady,
    loadMiniLM,
    align,
    evaluate,
    toCsv,
  };
})();

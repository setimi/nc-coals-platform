/* Optional In-Browser Real Python Runtime via Pyodide WebAssembly (NumPy + SciPy + scikit-learn) */
window.NCCoalsPyodide = (() => {
  'use strict';

  const PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v0.27.2/full/pyodide.js';
  let pyodide = null;
  let ready = false;
  let loading = null;

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      if (document.querySelector(`script[src="${src}"]`)) return resolve();
      const s = document.createElement('script');
      s.src = src;
      s.onload = resolve;
      s.onerror = () => reject(new Error('Failed to load Pyodide CDN script.'));
      document.head.appendChild(s);
    });
  }

  async function init(onStatus) {
    if (ready && pyodide) return pyodide;
    if (loading) return loading;
    loading = (async () => {
      onStatus?.('Loading Pyodide runtime…');
      await loadScript(PYODIDE_URL);
      pyodide = await window.loadPyodide({
        indexURL: 'https://cdn.jsdelivr.net/pyodide/v0.27.2/full/',
      });
      onStatus?.('Loading NumPy, SciPy & scikit-learn…');
      await pyodide.loadPackage(['numpy', 'scipy', 'scikit-learn', 'regex']);

      onStatus?.('Mounting NC-COALS Python modules…');
      pyodide.FS.mkdirTree('/app/backend');
      const files = ['__init__.py', 'demo_data.py', 'preprocess.py', 'coals_engine.py'];
      for (const name of files) {
        const res = await fetch(`./py/${name}`);
        if (!res.ok) throw new Error(`Could not fetch ./py/${name} (${res.status})`);
        const code = await res.text();
        pyodide.FS.writeFile(`/app/backend/${name}`, code);
      }

      await pyodide.runPythonAsync(`
import sys, json
if '/app' not in sys.path:
    sys.path.insert(0, '/app')
import numpy, scipy, sklearn
from backend.coals_engine import NCCoalsConfig, apply_step_preset, evaluate_candidates, run_nc_coals
from backend.demo_data import STEP_PRESETS

def _build_cfg(d):
    return NCCoalsConfig(
        lang=d.get('lang','fr'),
        mode=d.get('mode','P1'),
        unified_ar=bool(d.get('unified_ar',True)),
        window_size=int(d.get('window_size',2)),
        vocab_cap=int(d.get('vocab_cap',5000)),
        svd_dim=int(d.get('svd_dim',50)),
        svd_n_iter=int(d.get('svd_n_iter',5)),
        random_state=int(d.get('random_state',42)),
        max_ngram=int(d.get('max_ngram',4)),
        min_freq=int(d.get('min_freq',1)),
        top_k=int(d.get('top_k',100)),
        beta=float(d.get('beta',0.55)),
        gamma=float(d.get('gamma',0.35)),
        alpha=float(d.get('alpha',0.40)),
        gate_penalty=float(d.get('gate_penalty',0.15)),
        use_contrastive=bool(d.get('use_contrastive',True)),
        use_cohesion=bool(d.get('use_cohesion',True)),
        use_gate=bool(d.get('use_gate',True)),
        use_dual_stream=bool(d.get('use_dual_stream',True)),
        use_cvalue=bool(d.get('use_cvalue',True)),
        positive_seeds=d.get('positive_seeds') or None,
        negative_seeds=d.get('negative_seeds') or None,
    )

def py_versions():
    return json.dumps({'numpy': numpy.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__})

def py_extract(payload_json):
    d = json.loads(payload_json)
    res = run_nc_coals(d['text'], _build_cfg(d))
    res.pop('scores_lookup', None)
    return json.dumps(res, ensure_ascii=False)

def py_compare(payload_json):
    d = json.loads(payload_json)
    base = _build_cfg(d)
    sa, sb = d.get('step_a','0a'), d.get('step_b','4b')
    ra = run_nc_coals(d['text'], apply_step_preset(base, sa))
    rb = run_nc_coals(d['text'], apply_step_preset(base, sb))
    la = ra['scores_lookup']
    deltas = []
    for item in rb['candidates'][:25]:
        prev = la.get(item['key'])
        rank_a = prev['rank'] if prev else None
        deltas.append({
            'term': item['term'], 'tokens': item['tokens'],
            'rank_a': rank_a, 'rank_b': item['rank'],
            'delta': (rank_a - item['rank']) if rank_a is not None else None,
            'score_b': item['score'], 'gate': item['gate'],
        })
    return json.dumps({
        'step_a': {'id': sa, 'label': STEP_PRESETS[sa]['label'], 'stats': ra['stats'], 'top': ra['candidates'][:25]},
        'step_b': {'id': sb, 'label': STEP_PRESETS[sb]['label'], 'stats': rb['stats'], 'top': rb['candidates'][:25]},
        'deltas': deltas,
    }, ensure_ascii=False)

def py_evaluate(payload_json):
    d = json.loads(payload_json)
    cfg = _build_cfg(d)
    cfg.top_k = max(cfg.top_k, 5000)
    res = run_nc_coals(d['text'], cfg)
    ev = evaluate_candidates(res['candidates'], d.get('gold_items', []), cfg.lang, cfg.mode, cfg.unified_ar)
    return json.dumps({'stats': res['stats'], 'evaluation': ev}, ensure_ascii=False)
`);
      ready = true;
      return pyodide;
    })();
    try {
      return await loading;
    } catch (err) {
      loading = null;
      throw err;
    }
  }

  return {
    isReady: () => ready,
    init,
    versions: () => JSON.parse(pyodide.runPython('py_versions()')),
    extract(cfg) {
      pyodide.globals.set('_payload', JSON.stringify(cfg));
      return JSON.parse(pyodide.runPython('py_extract(_payload)'));
    },
    compare(cfg, stepA, stepB) {
      pyodide.globals.set('_payload', JSON.stringify({ ...cfg, step_a: stepA, step_b: stepB }));
      return JSON.parse(pyodide.runPython('py_compare(_payload)'));
    },
    evaluate(cfg, goldItems) {
      pyodide.globals.set('_payload', JSON.stringify({ ...cfg, gold_items: goldItems }));
      return JSON.parse(pyodide.runPython('py_evaluate(_payload)'));
    },
  };
})();

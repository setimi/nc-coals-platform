"""Core Python NC-COALS (Nested Contrastive Phrase-COALS) engine.

Implements the exact mathematical pipeline described in:
  Setha Imene & Aliane Hassina (CERIST, Algiers),
  "A Hybrid Distributional–Neural Framework for Bilingual Terminology Extraction":
    1. Dual-stream preprocessing (P0 / P1 / P2 / P5 + optional Arabic unification)
    2. Symmetric ramped word-context co-occurrence matrix M (omega(d) = W + 1 - d)
    3. Contingency-table Pearson correlation rho_ij -> a_ij = sqrt(max(rho_ij, 0))
    4. Sparse TruncatedSVD -> L2-normalized semantic embeddings E
    5. Contrastive domain prototype scoring: s_cCOALS = e_i·c+ - beta*(e_i·c-)
    6. Pre-SVD intra-phrase cohesion: mean a_{w_i, w_{i+1}} with weight gamma
    7. Dual-stream frequency f_dual = max(f_raw, f_clean) and nested CValue_dual
    8. Morphosyntactic termhood gate Gate_POS in {penalty, 1.0}
    9. Average-tie rank-percentile fusion: Gate_POS * [alpha*RP(PhraseCOALS) + (1-alpha)*RP(CValue_dual)]
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from .demo_data import GATE_LEXICONS, PAPER_SEEDS, STEP_PRESETS
from .preprocess import build_dual_streams, normalize_token, tokenize


@dataclass
class NCCoalsConfig:
    lang: str = "fr"
    mode: str = "P1"
    unified_ar: bool = True
    window_size: int = 2
    vocab_cap: int = 5000
    svd_dim: int = 50
    svd_n_iter: int = 5
    random_state: int = 42
    max_ngram: int = 4
    min_freq: int = 1
    top_k: int = 120
    beta: float = 0.55
    gamma: float = 0.35
    alpha: float = 0.40
    gate_penalty: float = 0.15
    use_contrastive: bool = True
    use_cohesion: bool = True
    use_gate: bool = True
    use_dual_stream: bool = True
    use_cvalue: bool = True
    positive_seeds: Optional[List[str]] = None
    negative_seeds: Optional[List[str]] = None


def rank_percentiles(values: Sequence[float]) -> List[float]:
    """Exact average-tie rank percentile in [0, 1] matching Section 3.4.6."""
    m = len(values)
    if m <= 1:
        return [1.0] * m
    order = sorted(range(m), key=lambda i: values[i])
    out = [0.0] * m
    i = 0
    while i < m:
        j = i
        while j + 1 < m and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        pct = (avg_rank - 1.0) / (m - 1.0)
        for k in range(i, j + 1):
            out[order[k]] = pct
        i = j + 1
    return out


def compute_pos_gate(
    norm_tokens: Sequence[str],
    lang: str,
    stop_full: set,
    penalty: float = 0.15,
) -> Tuple[float, str]:
    """Rule-based morphosyntactic termhood gate (Section 3.4.5)."""
    lex = GATE_LEXICONS[lang]
    k = len(norm_tokens)
    if k == 0:
        return penalty, "empty"
    if any(t in lex["meta"] for t in norm_tokens):
        return penalty, "metadata"
    if k == 1:
        w = norm_tokens[0]
        if w in stop_full:
            return penalty, "stopword"
        if w in lex["verbs"]:
            return penalty, "verb/meta"
        if w in lex["bare_adj"]:
            return penalty, "bare adj"
        return 1.0, "nominal"
    if norm_tokens[0] in stop_full or norm_tokens[-1] in stop_full:
        return penalty, "boundary stop"
    if norm_tokens[0] in lex["verbs"] or norm_tokens[-1] in lex["verbs"]:
        return penalty, "verb boundary"
    if all(t in lex["bare_adj"] or t in stop_full for t in norm_tokens):
        return penalty, "adj fragment"
    return 1.0, "valid NP"


def _parse_seed_list(raw: Optional[List[str]], lang: str, mode: str, unified_ar: bool) -> List[str]:
    norm_mode = "P0" if mode == "P0" else "P1"
    out: List[str] = []
    seen = set()
    for entry in raw or []:
        for tok in tokenize(entry, lang):
            n = normalize_token(tok, lang, mode=norm_mode, unified_ar=unified_ar)
            if n and n not in seen:
                seen.add(n)
                out.append(n)
    return out


def _build_coals_space(
    s_coals: List[List[str]],
    vocab_cap: int,
    window_size: int,
    svd_dim: int,
    svd_n_iter: int,
    random_state: int,
) -> Dict[str, object]:
    """Build sparse COALS co-occurrence matrix, Pearson transform, and TruncatedSVD space."""
    vocab_counts = Counter(w for sent in s_coals for w in sent)
    most = vocab_counts.most_common(vocab_cap)
    vocab = {w: i for i, (w, _) in enumerate(most)}
    vocab_words = [w for w, _ in most]
    n = len(vocab)
    if n < 4:
        raise ValueError("Input corpus is too small (need at least 4 distinct tokens).")

    pair_counts: Counter = Counter()
    for sent in s_coals:
        ids = [vocab.get(w, -1) for w in sent]
        L = len(ids)
        for i, a in enumerate(ids):
            if a < 0:
                continue
            for d in range(1, window_size + 1):
                if i + d >= L:
                    break
                b = ids[i + d]
                if b < 0:
                    continue
                weight = window_size + 1 - d
                pair_counts[(a, b)] += weight
                pair_counts[(b, a)] += weight

    if not pair_counts:
        raise ValueError("No co-occurring token pairs found within the selected window.")

    rr, cc, dd = zip(*((i, j, float(v)) for (i, j), v in pair_counts.items()))
    M = coo_matrix((dd, (rr, cc)), shape=(n, n), dtype=np.float64).tocsr()

    rows = np.asarray(M.sum(axis=1)).ravel()
    cols = np.asarray(M.sum(axis=0)).ravel()
    total = float(rows.sum())
    co = M.tocoo()

    denom = np.sqrt(rows[co.row] * (total - rows[co.row]) * cols[co.col] * (total - cols[co.col]))
    rho = np.divide(
        total * co.data - rows[co.row] * cols[co.col],
        denom,
        out=np.zeros_like(co.data, dtype=np.float64),
        where=denom > 0,
    )
    good = rho > 0
    pos_rows = co.row[good]
    pos_cols = co.col[good]
    pos_vals = np.sqrt(rho[good])

    A = coo_matrix((pos_vals, (pos_rows, pos_cols)), shape=(n, n), dtype=np.float64).tocsr()
    if A.nnz == 0:
        raise ValueError("Positive correlation matrix A is empty; try a larger text or wider window.")

    n_components = max(2, min(svd_dim, n - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=random_state, n_iter=svd_n_iter)
    raw_vecs = svd.fit_transform(A)
    emb = normalize(raw_vecs)
    explained_var = float(np.sum(svd.explained_variance_ratio_))

    a_lookup = {(int(r), int(c)): float(v) for r, c, v in zip(pos_rows, pos_cols, pos_vals)}

    return {
        "vocab": vocab,
        "vocab_words": vocab_words,
        "vocab_counts": vocab_counts,
        "emb": emb,
        "n_components": n_components,
        "explained_var": explained_var,
        "positive_cells": int(A.nnz),
        "raw_pair_cells": int(M.nnz),
        "a_lookup": a_lookup,
    }


def run_nc_coals(text: str, cfg: NCCoalsConfig) -> Dict[str, object]:
    """Execute the full Python NC-COALS pipeline and return structured JSON-ready output."""
    t0 = time.perf_counter()
    if cfg.lang not in ("ar", "fr"):
        raise ValueError("Language must be 'ar' or 'fr'.")
    if cfg.mode not in ("P0", "P1", "P2", "P5"):
        raise ValueError("Preprocessing mode must be one of P0, P1, P2, P5.")

    streams = build_dual_streams(text, lang=cfg.lang, mode=cfg.mode, unified_ar=cfg.unified_ar)
    raw_surface_lines: List[List[str]] = streams["raw_surface_lines"]  # type: ignore[assignment]
    s_raw: List[List[str]] = streams["s_raw"]  # type: ignore[assignment]
    s_clean: List[List[str]] = streams["s_clean"]  # type: ignore[assignment]
    s_coals: List[List[str]] = streams["s_coals"]  # type: ignore[assignment]
    surface_map: Dict[str, str] = streams["surface_map"]  # type: ignore[assignment]
    stop_full: set = streams["stop_full"]  # type: ignore[assignment]

    space = _build_coals_space(
        s_coals=s_coals,
        vocab_cap=cfg.vocab_cap,
        window_size=cfg.window_size,
        svd_dim=cfg.svd_dim,
        svd_n_iter=cfg.svd_n_iter,
        random_state=cfg.random_state,
    )

    vocab: Dict[str, int] = space["vocab"]  # type: ignore[assignment]
    vocab_words: List[str] = space["vocab_words"]  # type: ignore[assignment]
    vocab_counts: Counter = space["vocab_counts"]  # type: ignore[assignment]
    emb: np.ndarray = space["emb"]  # type: ignore[assignment]
    a_lookup: Dict[Tuple[int, int], float] = space["a_lookup"]  # type: ignore[assignment]
    n_components: int = space["n_components"]  # type: ignore[assignment]

    # Seed inventories and contrastive centroids
    default_seeds = PAPER_SEEDS[cfg.lang]
    pos_seeds = _parse_seed_list(
        cfg.positive_seeds if cfg.positive_seeds is not None else default_seeds["positive"],
        cfg.lang,
        cfg.mode,
        cfg.unified_ar,
    )
    neg_seeds = _parse_seed_list(
        cfg.negative_seeds if cfg.negative_seeds is not None else default_seeds["negative"],
        cfg.lang,
        cfg.mode,
        cfg.unified_ar,
    )

    pos_ids = [vocab[s] for s in pos_seeds if s in vocab]
    neg_ids = [vocab[s] for s in neg_seeds if s in vocab]

    c_pos = normalize(emb[pos_ids].mean(axis=0, keepdims=True))[0] if pos_ids else np.zeros(n_components)
    c_neg = normalize(emb[neg_ids].mean(axis=0, keepdims=True))[0] if neg_ids else np.zeros(n_components)

    eff_beta = cfg.beta if cfg.use_contrastive else 0.0
    tok_scores = emb @ c_pos - eff_beta * (emb @ c_neg)

    # Candidate generation from dual streams
    cand_raw_freq: Counter = Counter()
    cand_clean_freq: Counter = Counter()
    cand_display: Dict[str, str] = {}
    cand_tokens: Dict[str, Tuple[str, ...]] = {}
    norm_cmp_mode = "P1"

    for surf_line, norm_line in zip(raw_surface_lines, s_raw):
        L = len(norm_line)
        for i in range(L):
            first_stop = normalize_token(surf_line[i], cfg.lang, norm_cmp_mode, cfg.unified_ar) in stop_full
            for k in range(1, cfg.max_ngram + 1):
                if i + k > L:
                    break
                if k == 1 and first_stop:
                    continue
                if k > 1:
                    last_stop = normalize_token(surf_line[i + k - 1], cfg.lang, norm_cmp_mode, cfg.unified_ar) in stop_full
                    if first_stop or last_stop:
                        continue
                sl = tuple(norm_line[i : i + k])
                key = " ".join(sl)
                cand_raw_freq[key] += 1
                if key not in cand_display:
                    cand_display[key] = " ".join(surf_line[i : i + k])
                    cand_tokens[key] = sl

    for norm_line in s_clean:
        L = len(norm_line)
        for i in range(L):
            for k in range(2, cfg.max_ngram + 1):
                if i + k > L:
                    break
                sl = tuple(norm_line[i : i + k])
                key = " ".join(sl)
                cand_clean_freq[key] += 1
                if key not in cand_display and cfg.use_dual_stream:
                    cand_display[key] = " ".join(surface_map.get(t, t) for t in sl)
                    cand_tokens[key] = sl

    candidates: List[Dict[str, object]] = []
    unscored_oov = 0

    for key, surface in cand_display.items():
        toks = cand_tokens[key]
        k = len(toks)
        f_raw = int(cand_raw_freq.get(key, 0))
        f_clean = int(cand_clean_freq.get(key, 0))
        f_dual = max(f_raw, f_clean) if cfg.use_dual_stream else f_raw
        if f_dual < cfg.min_freq:
            continue
        if k == 1 and len(toks[0]) < 2:
            continue

        ids = [vocab.get(t, -1) for t in toks]
        if any(idx < 0 for idx in ids):
            unscored_oov += 1
            continue

        mean_sem = float(np.mean(tok_scores[ids]))
        if k >= 2:
            cohesion = float(sum(a_lookup.get((ids[i], ids[i + 1]), 0.0) for i in range(k - 1)) / (k - 1))
        else:
            cohesion = 0.0

        phrase_coals = mean_sem + (cfg.gamma * cohesion if (cfg.use_cohesion and k >= 2) else 0.0)
        if cfg.use_gate:
            gate_val, gate_reason = compute_pos_gate(toks, cfg.lang, stop_full, penalty=cfg.gate_penalty)
        else:
            gate_val, gate_reason = 1.0, "off"

        candidates.append({
            "key": key,
            "term": surface,
            "tokens": k,
            "f_raw": f_raw,
            "f_clean": f_clean,
            "f_dual": f_dual,
            "semantic_score": round(mean_sem, 5),
            "cohesion": round(cohesion, 5),
            "phrase_coals": round(phrase_coals, 5),
            "gate": round(gate_val, 3),
            "gate_reason": gate_reason,
            "cvalue_dual": 0.0,
            "score": 0.0,
        })

    # Compute exact nested CValue_dual (Section 3.4.4)
    padded_keys = [(c["tokens"], f" {c['key']} ", int(c["f_dual"])) for c in candidates]
    for c in candidates:
        k = int(c["tokens"])
        if k == 1:
            cv = math.log2(1.0 + max(int(c["f_raw"]), int(c["f_dual"]))) * max(float(c["semantic_score"]), 0.0)
        else:
            needle = f" {c['key']} "
            longer_freqs = [f for ok, pk, f in padded_keys if ok > k and needle in pk]
            if longer_freqs:
                eff_f = max(0.0, float(c["f_dual"]) - sum(longer_freqs) / len(longer_freqs))
            else:
                eff_f = float(c["f_dual"])
            cv = math.log2(k + 1.0) * eff_f
        c["cvalue_dual"] = round(cv, 5)

    # Rank-percentile fusion (Section 3.4.6)
    if candidates:
        rp_coals = rank_percentiles([float(c["phrase_coals"]) for c in candidates])
        rp_cval = rank_percentiles([float(c["cvalue_dual"]) for c in candidates])
        for i, c in enumerate(candidates):
            if cfg.use_cvalue:
                fused = cfg.alpha * rp_coals[i] + (1.0 - cfg.alpha) * rp_cval[i]
            else:
                fused = rp_coals[i]
            c["rank_pct_coals"] = round(rp_coals[i], 4)
            c["rank_pct_cvalue"] = round(rp_cval[i], 4)
            c["score"] = round(float(c["gate"]) * fused, 5)

    candidates.sort(key=lambda c: (-float(c["score"]), -float(c["phrase_coals"]), str(c["key"])))
    for rank, c in enumerate(candidates, start=1):
        c["rank"] = rank

    # 2D SVD coordinates for visualization (seeds + highest-scoring terms)
    pos_set = set(pos_seeds)
    neg_set = set(neg_seeds)
    plot_points: List[Dict[str, object]] = []
    for i, w in enumerate(vocab_words):
        if w in stop_full and w not in pos_set and w not in neg_set:
            continue
        kind = "pos" if w in pos_set else "neg" if w in neg_set else "vocab"
        plot_points.append({
            "word": surface_map.get(w, w),
            "norm": w,
            "x": round(float(emb[i, 0]), 5),
            "y": round(float(emb[i, 1]) if n_components > 1 else 0.0, 5),
            "score": round(float(tok_scores[i]), 4),
            "freq": int(vocab_counts[w]),
            "kind": kind,
        })

    seed_pts = [p for p in plot_points if p["kind"] != "vocab"]
    vocab_pts = sorted(
        [p for p in plot_points if p["kind"] == "vocab"],
        key=lambda p: (-float(p["score"]), -int(p["freq"])),
    )[:72]

    runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    stats = {
        **streams["stats"],  # type: ignore[dict-item]
        "active_vocab": len(vocab),
        "raw_pair_cells": space["raw_pair_cells"],
        "positive_cells": space["positive_cells"],
        "svd_dim": n_components,
        "explained_variance": round(float(space["explained_var"]), 4),
        "pos_seeds_matched": len(pos_ids),
        "pos_seeds_total": len(pos_seeds),
        "neg_seeds_matched": len(neg_ids),
        "neg_seeds_total": len(neg_seeds),
        "scored_candidates": len(candidates),
        "unscored_oov_candidates": unscored_oov,
        "runtime_ms": runtime_ms,
    }

    return {
        "candidates": candidates[: cfg.top_k],
        "all_scored_count": len(candidates),
        "plot_points": seed_pts + vocab_pts,
        "stats": stats,
        "config": {
            "lang": cfg.lang,
            "mode": cfg.mode,
            "unified_ar": cfg.unified_ar,
            "window_size": cfg.window_size,
            "vocab_cap": cfg.vocab_cap,
            "svd_dim": cfg.svd_dim,
            "alpha": cfg.alpha,
            "beta": cfg.beta,
            "gamma": cfg.gamma,
            "gate_penalty": cfg.gate_penalty,
            "use_contrastive": cfg.use_contrastive,
            "use_cohesion": cfg.use_cohesion,
            "use_gate": cfg.use_gate,
            "use_dual_stream": cfg.use_dual_stream,
            "use_cvalue": cfg.use_cvalue,
        },
        "scores_lookup": {c["key"]: c for c in candidates},
    }


def apply_step_preset(base_cfg: NCCoalsConfig, step: str) -> NCCoalsConfig:
    if step not in STEP_PRESETS:
        raise ValueError(f"Unknown preset step '{step}'. Choose from: {', '.join(STEP_PRESETS)}")
    p = STEP_PRESETS[step]
    return NCCoalsConfig(
        lang=base_cfg.lang,
        mode=base_cfg.mode,
        unified_ar=bool(p["unified_ar"]),
        window_size=base_cfg.window_size,
        vocab_cap=base_cfg.vocab_cap,
        svd_dim=base_cfg.svd_dim,
        svd_n_iter=base_cfg.svd_n_iter,
        random_state=base_cfg.random_state,
        max_ngram=int(p["max_ngram"]),
        min_freq=base_cfg.min_freq,
        top_k=base_cfg.top_k,
        beta=base_cfg.beta,
        gamma=base_cfg.gamma,
        alpha=base_cfg.alpha,
        gate_penalty=base_cfg.gate_penalty,
        use_contrastive=bool(p["use_contrastive"]),
        use_cohesion=bool(p["use_cohesion"]),
        use_gate=bool(p["use_gate"]),
        use_dual_stream=bool(p["use_dual_stream"]),
        use_cvalue=bool(p["use_cvalue"]),
        positive_seeds=base_cfg.positive_seeds,
        negative_seeds=base_cfg.negative_seeds,
    )


def evaluate_candidates(
    ranked_candidates: List[Dict[str, object]],
    gold_items: List[Dict[str, str]],
    lang: str,
    mode: str,
    unified_ar: bool,
    cutoffs: Sequence[int] = (10, 25, 50, 100),
) -> Dict[str, object]:
    """Evaluate ranked candidates against user-supplied local Y/N/U labels (in memory only)."""
    label_map: Dict[str, Tuple[str, str]] = {}
    for item in gold_items:
        term = item.get("term", "").strip()
        lbl = item.get("label", "").strip().upper()
        if not term or lbl not in ("Y", "N", "U"):
            continue
        toks = tokenize(term, lang)
        key = " ".join(normalize_token(t, lang, "P0" if mode == "P0" else "P1", unified_ar) for t in toks)
        if key:
            label_map[key] = (lbl, term)

    total_y = sum(1 for lbl, _ in label_map.values() if lbl == "Y")
    total_n = sum(1 for lbl, _ in label_map.values() if lbl == "N")
    total_u = sum(1 for lbl, _ in label_map.values() if lbl == "U")

    judged_ranked = []
    for c in ranked_candidates:
        entry = label_map.get(str(c["key"]))
        if entry and entry[0] in ("Y", "N"):
            judged_ranked.append({
                "rank": c["rank"],
                "term": c["term"],
                "score": c["score"],
                "label": entry[0],
            })

    labels_arr = [1 if x["label"] == "Y" else 0 for x in judged_ranked]
    metrics = []
    for k in cutoffs:
        sub = labels_arr[:k]
        n = len(sub)
        tp = sum(sub)
        prec = tp / n if n else 0.0
        rec = tp / total_y if total_y else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        dcg = sum(v / math.log2(i + 2) for i, v in enumerate(sub))
        ideal = sum(1.0 / math.log2(i + 2) for i in range(min(n, total_y)))
        ndcg = dcg / ideal if ideal else 0.0
        metrics.append({
            "k": k,
            "retrieved": n,
            "tp": tp,
            "precision": round(prec * 100.0, 2),
            "pool_recall": round(rec * 100.0, 2),
            "pool_f1": round(f1 * 100.0, 2),
            "ndcg": round(ndcg, 4),
        })

    return {
        "pool": {"Y": total_y, "N": total_n, "U": total_u, "scorable_YN": len(judged_ranked)},
        "metrics": metrics,
        "top_judged": judged_ranked[:50],
    }

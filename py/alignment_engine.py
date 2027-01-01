"""Cross-lingual Arabic–French terminology alignment engine (T9).

Supports the two multilingual Transformer models evaluated in the paper:
  - minilm: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (bi-encoder)
  - mbert:  bert-base-multilingual-cased (mean pooling over non-padding tokens)

Models are lazily loaded on first request so the core NC-COALS FastAPI server stays
fast and lightweight when optional PyTorch / Transformers dependencies are not installed.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

MODEL_IDS = {
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "mbert": "bert-base-multilingual-cased",
}

_ENCODER_CACHE: Dict[str, Callable[[List[str]], np.ndarray]] = {}


def check_neural_availability() -> Dict[str, bool]:
    avail = {"sentence_transformers": False, "transformers": False, "torch": False}
    for key, mod in [
        ("sentence_transformers", "sentence_transformers"),
        ("transformers", "transformers"),
        ("torch", "torch"),
    ]:
        try:
            __import__(mod)
            avail[key] = True
        except ImportError:
            avail[key] = False
    return avail


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return mat / norms


def _get_encoder(model_key: str) -> Callable[[List[str]], np.ndarray]:
    if model_key not in MODEL_IDS:
        raise ValueError(f"Unsupported alignment model '{model_key}'. Choose from: {', '.join(MODEL_IDS)}")
    if model_key in _ENCODER_CACHE:
        return _ENCODER_CACHE[model_key]

    model_name = MODEL_IDS[model_key]

    if model_key == "minilm":
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Run: pip install -r requirements-neural.txt"
            ) from exc

        st_model = SentenceTransformer(model_name)

        def encode_minilm(texts: List[str]) -> np.ndarray:
            vecs = st_model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
            return np.asarray(vecs, dtype=np.float32)

        _ENCODER_CACHE[model_key] = encode_minilm
        return encode_minilm

    # Raw mBERT mean pooling (Section 3.5.2)
    try:
        import torch  # type: ignore
        from transformers import AutoModel, AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "torch and transformers are required for mBERT. Run: pip install -r requirements-neural.txt"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    def encode_mbert(texts: List[str]) -> np.ndarray:
        batch = tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**batch)
            hidden = outputs.last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
            summed = (hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled = (summed / counts).cpu().numpy()
        return _l2_normalize(np.asarray(pooled, dtype=np.float32))

    _ENCODER_CACHE[model_key] = encode_mbert
    return encode_mbert


def compute_alignment(
    source_terms: Sequence[str],
    target_terms: Sequence[str],
    model_key: str = "minilm",
    top_k: int = 3,
    threshold: float = 0.0,
    mutual_only: bool = False,
    custom_encoder: Optional[Callable[[List[str]], np.ndarray]] = None,
) -> Dict[str, object]:
    """Compute cross-lingual cosine similarity alignment between source and target term lists."""
    t0 = time.perf_counter()
    src = [s.strip() for s in source_terms if s and s.strip()]
    tgt = [t.strip() for t in target_terms if t and t.strip()]
    if not src or not tgt:
        raise ValueError("Both source and target term lists must contain at least one term.")

    encoder = custom_encoder if custom_encoder is not None else _get_encoder(model_key)
    emb_s = _l2_normalize(np.asarray(encoder(src), dtype=np.float32))
    emb_t = _l2_normalize(np.asarray(encoder(tgt), dtype=np.float32))

    sim_matrix = np.clip(emb_s @ emb_t.T, -1.0, 1.0)
    best_tgt_for_src = sim_matrix.argmax(axis=1)
    best_src_for_tgt = sim_matrix.argmax(axis=0)

    k = max(1, min(int(top_k), len(tgt)))
    alignments: List[Dict[str, object]] = []
    flat_pairs: List[Dict[str, object]] = []

    for i, s_term in enumerate(src):
        order = np.argsort(-sim_matrix[i])
        matches = []
        for rank_idx, j in enumerate(order[:k], start=1):
            score = float(sim_matrix[i, j])
            is_mutual = bool(best_tgt_for_src[i] == j and best_src_for_tgt[j] == i)
            above_thr = score >= threshold
            if mutual_only and not is_mutual:
                status = "non_mutual"
            elif above_thr and is_mutual:
                status = "mutual"
            elif above_thr:
                status = "aligned"
            else:
                status = "null"

            entry = {
                "rank": rank_idx,
                "target": tgt[j],
                "target_index": int(j),
                "similarity": round(score, 4),
                "mutual": is_mutual,
                "above_threshold": above_thr,
                "status": status,
            }
            matches.append(entry)
            flat_pairs.append({
                "source": s_term,
                "rank": rank_idx,
                "target": tgt[j],
                "similarity": round(score, 4),
                "mutual": is_mutual,
                "status": status,
            })

        best = matches[0]
        alignments.append({
            "source": s_term,
            "source_index": i,
            "best_target": best["target"] if best["similarity"] >= threshold and (not mutual_only or best["mutual"]) else None,
            "best_similarity": best["similarity"],
            "best_status": best["status"],
            "matches": matches,
        })

    # Compact heatmap payload (cap display to first 20x20 if massive)
    hm_s = min(len(src), 20)
    hm_t = min(len(tgt), 20)
    heatmap = {
        "source_labels": src[:hm_s],
        "target_labels": tgt[:hm_t],
        "values": [[round(float(sim_matrix[i, j]), 4) for j in range(hm_t)] for i in range(hm_s)],
    }

    runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    accepted = sum(1 for a in alignments if a["best_target"] is not None)
    return {
        "model": model_key,
        "model_id": MODEL_IDS.get(model_key, model_key),
        "embedding_dim": int(emb_s.shape[1]),
        "stats": {
            "source_count": len(src),
            "target_count": len(tgt),
            "accepted_top1": accepted,
            "null_top1": len(src) - accepted,
            "threshold": threshold,
            "mutual_only": mutual_only,
            "mean_top1_similarity": round(float(np.mean([a["best_similarity"] for a in alignments])), 4),
            "runtime_ms": runtime_ms,
        },
        "alignments": alignments,
        "flat_pairs": flat_pairs,
        "heatmap": heatmap,
    }


def evaluate_alignment(
    source_terms: Sequence[str],
    target_terms: Sequence[str],
    gold_pairs: Sequence[Dict[str, str]],
    model_key: str = "minilm",
    custom_encoder: Optional[Callable[[List[str]], np.ndarray]] = None,
) -> Dict[str, object]:
    """Evaluate bilingual retrieval using Accuracy@1, @5, @10 and MRR (Section 3.6.3)."""
    src = [s.strip() for s in source_terms if s and s.strip()]
    tgt = [t.strip() for t in target_terms if t and t.strip()]
    if not src or not tgt:
        raise ValueError("Source and target term lists must be non-empty.")

    gold_map: Dict[str, List[str]] = {}
    for p in gold_pairs:
        s = (p.get("source") or "").strip()
        t = (p.get("target") or "").strip()
        if s and t:
            gold_map.setdefault(s.casefold(), []).append(t.casefold())

    queries = []
    for s in src:
        refs = gold_map.get(s.casefold())
        if refs:
            queries.append((s, set(refs)))

    if not queries:
        raise ValueError("No gold pair sources matched the provided source term list.")

    # Full ranking against all targets
    res = compute_alignment(
        source_terms=[q[0] for q in queries],
        target_terms=tgt,
        model_key=model_key,
        top_k=len(tgt),
        threshold=0.0,
        custom_encoder=custom_encoder,
    )

    acc1 = acc5 = acc10 = 0
    rr_sum = 0.0
    details = []
    for (q_src, valid_tgts), aln in zip(queries, res["alignments"]):  # type: ignore[index]
        rank_found = None
        top_pred = aln["matches"][0]["target"]
        top_sim = aln["matches"][0]["similarity"]
        for m in aln["matches"]:
            if m["target"].casefold() in valid_tgts:
                rank_found = int(m["rank"])
                break
        if rank_found is not None:
            if rank_found <= 1:
                acc1 += 1
            if rank_found <= 5:
                acc5 += 1
            if rank_found <= 10:
                acc10 += 1
            rr_sum += 1.0 / rank_found
        details.append({
            "source": q_src,
            "expected": sorted(valid_tgts)[0],
            "top_predicted": top_pred,
            "top_similarity": top_sim,
            "first_gold_rank": rank_found,
            "reciprocal_rank": round((1.0 / rank_found) if rank_found else 0.0, 4),
        })

    q = len(queries)
    return {
        "model": model_key,
        "model_id": MODEL_IDS.get(model_key, model_key),
        "queries_evaluated": q,
        "metrics": {
            "acc_at_1": round(100.0 * acc1 / q, 2),
            "acc_at_5": round(100.0 * acc5 / q, 2),
            "acc_at_10": round(100.0 * acc10 / q, 2),
            "mrr": round(rr_sum / q, 4),
        },
        "details": details,
    }

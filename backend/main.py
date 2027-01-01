"""FastAPI application for the NC-COALS Bilingual Terminology Extraction Platform."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import scipy
import sklearn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .alignment_engine import (
    MODEL_IDS,
    check_neural_availability,
    compute_alignment,
    evaluate_alignment,
)
from .benchmarks import PAPER_BENCHMARKS
from .coals_engine import (
    NCCoalsConfig,
    apply_step_preset,
    evaluate_candidates,
    run_nc_coals,
)
from .demo_data import DEMO_ALIGNMENT_TERMS, DEMO_TEXTS, PAPER_SEEDS, STEP_PRESETS

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="NC-COALS Extraction Platform API",
    description=(
        "Python backend for Nested Contrastive Phrase-COALS (NC-COALS) "
        "Arabic–French terminology extraction. "
        "All uploaded corpora and evaluation labels are processed strictly in memory."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=10, description="Input Arabic or French text corpus.")
    lang: str = Field("fr", pattern="^(ar|fr)$")
    mode: str = Field("P1", pattern="^(P0|P1|P2|P5)$")
    unified_ar: bool = True
    window_size: int = Field(2, ge=1, le=8)
    vocab_cap: int = Field(5000, ge=50, le=15000)
    svd_dim: int = Field(50, ge=2, le=200)
    svd_n_iter: int = Field(5, ge=1, le=15)
    random_state: int = 42
    max_ngram: int = Field(4, ge=1, le=5)
    min_freq: int = Field(1, ge=1, le=20)
    top_k: int = Field(100, ge=10, le=500)
    beta: float = Field(0.55, ge=0.0, le=2.0)
    gamma: float = Field(0.35, ge=0.0, le=2.0)
    alpha: float = Field(0.40, ge=0.0, le=1.0)
    gate_penalty: float = Field(0.15, ge=0.01, le=1.0)
    use_contrastive: bool = True
    use_cohesion: bool = True
    use_gate: bool = True
    use_dual_stream: bool = True
    use_cvalue: bool = True
    positive_seeds: Optional[List[str]] = None
    negative_seeds: Optional[List[str]] = None


class CompareRequest(ExtractRequest):
    step_a: str = "0a"
    step_b: str = "4b"


class GoldItem(BaseModel):
    term: str
    label: str = Field(..., pattern="^(Y|N|U|y|n|u)$")


class EvaluateRequest(ExtractRequest):
    gold_items: List[GoldItem]


def _to_config(req: ExtractRequest) -> NCCoalsConfig:
    return NCCoalsConfig(
        lang=req.lang,
        mode=req.mode,
        unified_ar=req.unified_ar,
        window_size=req.window_size,
        vocab_cap=req.vocab_cap,
        svd_dim=req.svd_dim,
        svd_n_iter=req.svd_n_iter,
        random_state=req.random_state,
        max_ngram=req.max_ngram,
        min_freq=req.min_freq,
        top_k=req.top_k,
        beta=req.beta,
        gamma=req.gamma,
        alpha=req.alpha,
        gate_penalty=req.gate_penalty,
        use_contrastive=req.use_contrastive,
        use_cohesion=req.use_cohesion,
        use_gate=req.use_gate,
        use_dual_stream=req.use_dual_stream,
        use_cvalue=req.use_cvalue,
        positive_seeds=req.positive_seeds,
        negative_seeds=req.negative_seeds,
    )


def _strip_internal(result: Dict[str, object]) -> Dict[str, object]:
    return {k: v for k, v in result.items() if k != "scores_lookup"}


@app.get("/api/health")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "engine": "Python NC-COALS",
        "versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
        },
        "neural": check_neural_availability(),
        "privacy": "in-memory only; no uploaded corpora or labels are persisted",
    }


@app.get("/api/presets")
def presets() -> Dict[str, object]:
    return {
        "demo_texts": DEMO_TEXTS,
        "seeds": PAPER_SEEDS,
        "steps": STEP_PRESETS,
        "alignment_demo": DEMO_ALIGNMENT_TERMS,
        "alignment_models": MODEL_IDS,
        "optimal_params": PAPER_BENCHMARKS["meta"]["optimal_params"],
    }


@app.get("/api/benchmarks")
def benchmarks() -> Dict[str, object]:
    return PAPER_BENCHMARKS


@app.post("/api/extract")
def extract(req: ExtractRequest) -> Dict[str, object]:
    try:
        res = run_nc_coals(req.text, _to_config(req))
        return _strip_internal(res)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/extract/upload")
async def extract_upload(
    file: UploadFile = File(...),
    lang: str = Form("fr"),
    mode: str = Form("P1"),
    unified_ar: bool = Form(True),
    window_size: int = Form(2),
    vocab_cap: int = Form(5000),
    svd_dim: int = Form(50),
    alpha: float = Form(0.40),
    beta: float = Form(0.55),
    gamma: float = Form(0.35),
    gate_penalty: float = Form(0.15),
    max_ngram: int = Form(4),
    min_freq: int = Form(1),
    top_k: int = Form(100),
    use_contrastive: bool = Form(True),
    use_cohesion: bool = Form(True),
    use_gate: bool = Form(True),
    use_dual_stream: bool = Form(True),
    use_cvalue: bool = Form(True),
) -> Dict[str, object]:
    raw = await file.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 15 MB limit.")
    text = raw.decode("utf-8-sig", errors="replace")
    cfg = NCCoalsConfig(
        lang=lang,
        mode=mode,
        unified_ar=unified_ar,
        window_size=window_size,
        vocab_cap=vocab_cap,
        svd_dim=svd_dim,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        gate_penalty=gate_penalty,
        max_ngram=max_ngram,
        min_freq=min_freq,
        top_k=top_k,
        use_contrastive=use_contrastive,
        use_cohesion=use_cohesion,
        use_gate=use_gate,
        use_dual_stream=use_dual_stream,
        use_cvalue=use_cvalue,
    )
    try:
        res = _strip_internal(run_nc_coals(text, cfg))
        res["uploaded_filename"] = file.filename
        res["uploaded_bytes"] = len(raw)
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/compare")
def compare(req: CompareRequest) -> Dict[str, object]:
    try:
        base = _to_config(req)
        cfg_a = apply_step_preset(base, req.step_a)
        cfg_b = apply_step_preset(base, req.step_b)
        res_a = run_nc_coals(req.text, cfg_a)
        res_b = run_nc_coals(req.text, cfg_b)

        lookup_a: Dict[str, Dict[str, object]] = res_a["scores_lookup"]  # type: ignore[assignment]
        deltas = []
        for item in res_b["candidates"][:25]:  # type: ignore[index]
            prev = lookup_a.get(str(item["key"]))
            rank_a = int(prev["rank"]) if prev else None
            rank_b = int(item["rank"])
            deltas.append({
                "term": item["term"],
                "tokens": item["tokens"],
                "rank_a": rank_a,
                "rank_b": rank_b,
                "delta": (rank_a - rank_b) if rank_a is not None else None,
                "score_b": item["score"],
                "gate": item["gate"],
            })

        return {
            "step_a": {"id": req.step_a, "label": STEP_PRESETS[req.step_a]["label"], "stats": res_a["stats"], "top": res_a["candidates"][:25]},  # type: ignore[index]
            "step_b": {"id": req.step_b, "label": STEP_PRESETS[req.step_b]["label"], "stats": res_b["stats"], "top": res_b["candidates"][:25]},  # type: ignore[index]
            "deltas": deltas,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/evaluate")
def evaluate(req: EvaluateRequest) -> Dict[str, object]:
    try:
        cfg = _to_config(req)
        cfg.top_k = max(cfg.top_k, 5000)
        res = run_nc_coals(req.text, cfg)
        ev = evaluate_candidates(
            ranked_candidates=res["candidates"],  # type: ignore[arg-type]
            gold_items=[item.model_dump() for item in req.gold_items],
            lang=cfg.lang,
            mode=cfg.mode,
            unified_ar=cfg.unified_ar,
        )
        return {"stats": res["stats"], "evaluation": ev}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/export/csv")
def export_csv(req: ExtractRequest) -> StreamingResponse:
    try:
        cfg = _to_config(req)
        cfg.top_k = max(cfg.top_k, 1000)
        res = run_nc_coals(req.text, cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    buf = io.StringIO()
    buf.write("\ufeff")
    writer = csv.writer(buf)
    writer.writerow([
        "rank", "term", "tokens", "f_raw", "f_clean", "f_dual",
        "semantic_score", "cohesion", "phrase_coals",
        "cvalue_dual", "gate_pos", "gate_reason", "nc_coals_score",
    ])
    for c in res["candidates"]:  # type: ignore[attr-defined]
        writer.writerow([
            c["rank"], c["term"], c["tokens"], c["f_raw"], c["f_clean"], c["f_dual"],
            c["semantic_score"], c["cohesion"], c["phrase_coals"],
            c["cvalue_dual"], c["gate"], c["gate_reason"], c["score"],
        ])
    buf.seek(0)
    filename = f"nc-coals-rankings-{cfg.lang}.csv"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


class AlignRequest(BaseModel):
    source_terms: List[str] = Field(..., min_length=1)
    target_terms: List[str] = Field(..., min_length=1)
    model: str = Field("minilm", pattern="^(minilm|mbert)$")
    top_k: int = Field(3, ge=1, le=20)
    threshold: float = Field(0.0, ge=0.0, le=1.0)
    mutual_only: bool = False


class AlignGoldPair(BaseModel):
    source: str
    target: str


class AlignEvaluateRequest(AlignRequest):
    gold_pairs: List[AlignGoldPair]


@app.post("/api/align")
def align_terms(req: AlignRequest) -> Dict[str, object]:
    try:
        return compute_alignment(
            source_terms=req.source_terms,
            target_terms=req.target_terms,
            model_key=req.model,
            top_k=req.top_k,
            threshold=req.threshold,
            mutual_only=req.mutual_only,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/align/evaluate")
def align_evaluate(req: AlignEvaluateRequest) -> Dict[str, object]:
    try:
        return evaluate_alignment(
            source_terms=req.source_terms,
            target_terms=req.target_terms,
            gold_pairs=[p.model_dump() for p in req.gold_pairs],
            model_key=req.model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/align/export/csv")
def align_export_csv(req: AlignRequest) -> StreamingResponse:
    try:
        res = compute_alignment(
            source_terms=req.source_terms,
            target_terms=req.target_terms,
            model_key=req.model,
            top_k=req.top_k,
            threshold=req.threshold,
            mutual_only=req.mutual_only,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    buf = io.StringIO()
    buf.write("\ufeff")
    writer = csv.writer(buf)
    writer.writerow(["source_term", "rank", "target_term", "cosine_similarity", "mutual_1to1", "status", "model"])
    for p in res["flat_pairs"]:  # type: ignore[attr-defined]
        writer.writerow([p["source"], p["rank"], p["target"], p["similarity"], p["mutual"], p["status"], res["model"]])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="nc-coals-alignment-{req.model}.csv"'},
    )


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
    app.mount("/py", StaticFiles(directory=str(BASE_DIR / "backend")), name="py")
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

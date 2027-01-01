"""Automated test suite for the NC-COALS Python engine and FastAPI endpoints."""

from fastapi.testclient import TestClient

from backend.coals_engine import NCCoalsConfig, apply_step_preset, rank_percentiles, run_nc_coals
from backend.demo_data import DEMO_TEXTS
from backend.main import app

client = TestClient(app)


def test_rank_percentiles_ties():
    assert rank_percentiles([10.0, 20.0, 20.0, 30.0]) == [0.0, 0.5, 0.5, 1.0]
    assert rank_percentiles([5.0]) == [1.0]


def test_health_and_presets():
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    p = client.get("/api/presets")
    assert p.status_code == 200
    data = p.json()
    assert "fr" in data["demo_texts"] and "ar" in data["demo_texts"]
    assert "4b" in data["steps"] and "0a" in data["steps"]


def test_benchmarks_endpoint():
    r = client.get("/api/benchmarks")
    assert r.status_code == 200
    body = r.json()
    assert len(body["ablation_t13"]["ar"]) == 7
    assert len(body["top15_t14"]) == 15
    assert len(body["gold_pairs_t16"]) == 12


def test_extract_french_and_arabic():
    for lang in ("fr", "ar"):
        r = client.post("/api/extract", json={"text": DEMO_TEXTS[lang], "lang": lang, "svd_dim": 32})
        assert r.status_code == 200
        body = r.json()
        assert body["stats"]["active_vocab"] > 20
        assert body["stats"]["positive_cells"] > 20
        assert len(body["candidates"]) > 10
        assert len(body["plot_points"]) > 10


def test_compare_steps_changes_rankings():
    r = client.post(
        "/api/compare",
        json={"text": DEMO_TEXTS["fr"], "lang": "fr", "step_a": "0a", "step_b": "4b", "svd_dim": 32},
    )
    assert r.status_code == 200
    body = r.json()
    top_a = [x["term"] for x in body["step_a"]["top"][:5]]
    top_b = [x["term"] for x in body["step_b"]["top"][:5]]
    assert top_a != top_b
    assert len(body["deltas"]) == 25


def test_evaluate_private_pool():
    payload = {
        "text": DEMO_TEXTS["fr"],
        "lang": "fr",
        "svd_dim": 32,
        "gold_items": [
            {"term": "patrimoine culturel", "label": "Y"},
            {"term": "patrimoine culturel immatériel", "label": "Y"},
            {"term": "portail", "label": "N"},
            {"term": "terme absent oov", "label": "Y"},
            {"term": "culture", "label": "U"},
        ],
    }
    r = client.post("/api/evaluate", json=payload)
    assert r.status_code == 200
    ev = r.json()["evaluation"]
    assert ev["pool"]["Y"] == 3  # includes OOV Y in recall denominator
    assert ev["pool"]["U"] == 1
    assert ev["metrics"][0]["k"] == 10


def test_upload_and_csv_export():
    r = client.post(
        "/api/extract/upload",
        files={"file": ("sample.txt", DEMO_TEXTS["fr"].encode("utf-8"), "text/plain")},
        data={"lang": "fr", "svd_dim": "32"},
    )
    assert r.status_code == 200
    assert r.json()["uploaded_filename"] == "sample.txt"

    csv_r = client.post("/api/export/csv", json={"text": DEMO_TEXTS["ar"], "lang": "ar", "svd_dim": 32})
    assert csv_r.status_code == 200
    assert "text/csv" in csv_r.headers["content-type"]
    assert "nc_coals_score" in csv_r.text


def test_step_presets_apply_cleanly():
    base = NCCoalsConfig(lang="ar", svd_dim=32)
    c0 = apply_step_preset(base, "0a")
    c4 = apply_step_preset(base, "4b")
    r0 = run_nc_coals(DEMO_TEXTS["ar"], c0)
    r4 = run_nc_coals(DEMO_TEXTS["ar"], c4)
    assert r0["candidates"][0]["term"] != r4["candidates"][0]["term"]


def test_alignment_engine_math_and_evaluation():
    import numpy as np
    from backend.alignment_engine import compute_alignment, evaluate_alignment

    table = {
        "تراث": [1.0, 0.0, 0.0],
        "patrimoine": [0.99, 0.1, 0.0],
        "ثقافة": [0.0, 1.0, 0.0],
        "culture": [0.05, 0.99, 0.0],
        "ضوضاء": [0.0, 0.0, 1.0],
    }

    def fake_enc(texts):
        return np.array([table[t] for t in texts], dtype=np.float32)

    res = compute_alignment(
        source_terms=["تراث", "ثقافة", "ضوضاء"],
        target_terms=["patrimoine", "culture"],
        top_k=2,
        threshold=0.5,
        custom_encoder=fake_enc,
    )
    assert res["stats"]["accepted_top1"] == 2
    assert res["stats"]["null_top1"] == 1
    assert res["alignments"][0]["best_target"] == "patrimoine"
    assert res["alignments"][0]["best_status"] == "mutual"
    assert res["alignments"][2]["best_target"] is None

    ev = evaluate_alignment(
        source_terms=["تراث", "ثقافة"],
        target_terms=["patrimoine", "culture"],
        gold_pairs=[
            {"source": "تراث", "target": "patrimoine"},
            {"source": "ثقافة", "target": "culture"},
        ],
        custom_encoder=fake_enc,
    )
    assert ev["metrics"]["acc_at_1"] == 100.0
    assert ev["metrics"]["mrr"] == 1.0


def test_align_endpoint_graceful_without_torch():
    h = client.get("/api/health")
    assert "neural" in h.json()
    p = client.get("/api/presets")
    assert "alignment_demo" in p.json()
    r = client.post(
        "/api/align",
        json={"source_terms": ["تراث"], "target_terms": ["patrimoine"], "model": "minilm"},
    )
    # 503 if optional sentence-transformers isn't installed, 200 if it is
    assert r.status_code in (200, 503)

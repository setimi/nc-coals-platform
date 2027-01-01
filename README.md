# NC-COALS Platform

[![CI](https://github.com/setimi/nc-coals-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/setimi/nc-coals-platform/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live_Demo-GitHub_Pages-8A4552)](https://setimi.github.io/nc-coals-platform/)
[![License: MIT](https://img.shields.io/badge/License-MIT-B3746A)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](requirements.txt)
[![CITATION.cff](https://img.shields.io/badge/Cite-CITATION.cff-9E6E47)](CITATION.cff)

**Live GitHub Pages Demo:** **https://setimi.github.io/nc-coals-platform/** *(runs instantly in your browser, with a one-click **"Run Real Python"** button powered by Pyodide WebAssembly — `NumPy` + `SciPy` + `scikit-learn` — plus full local FastAPI backend support!)*

**Full-stack Arabic–French Bilingual Terminology Extraction Platform** implementing **Nested Contrastive Phrase-COALS (NC-COALS)** with a **Python FastAPI backend** (`NumPy` + `SciPy` sparse matrices + `scikit-learn` `TruncatedSVD`) and a clean, full-options web interface.

This repository is the **canonical source of truth** for the NC-COALS engine, API, evaluation scripts, and manuscript benchmarks linked from [setimi.github.io](https://setimi.github.io/#nccoals).

Based on:
> **Setha Imene & Aliane Hassina** (CERIST, Algiers, Algeria)  
> *A Hybrid Distributional–Neural Framework for Bilingual Terminology Extraction*

---

## Architecture

```text
nc-coals-platform/
├── backend/
│   ├── preprocess.py     # P0/P1/P2/P5 normalization, Arabic unification, dual-stream S_raw & S_clean
│   ├── coals_engine.py   # Sparse Pearson COALS, TruncatedSVD, S+/S- contrast, A_ij cohesion,
│   │                     # nested CValue_dual, Gate_POS, average-tie rank-percentile fusion, evaluation
│   ├── benchmarks.py     # Verified manuscript tables (T11–T16) & Test 2 sensitivity summary
│   ├── demo_data.py      # Short illustrative demo texts, exact paper seed sets, standard stopwords
│   └── main.py           # FastAPI REST API + OpenAPI /docs + serves frontend
├── frontend/
│   ├── index.html        # Extraction Studio, Compare Steps, Evaluate Pool, Benchmarks, API & Equations
│   ├── styles.css        # Editorial light/dark theme + Arabic RTL support
│   └── app.js            # Live backend client + 2D SVD canvas + CSV/JSON exports
├── tests/
│   └── test_api.py       # Automated pytest suite
├── Dockerfile
└── requirements.txt
```

## Privacy Guarantee

**No private research datasets are included in this repository.** The original Wikipedia cultural-heritage corpora (`Wiki_Patrimoine_Corpus_*`), private stopword dictionaries, and adjudicated label CSVs are excluded (see `.gitignore`). Uploaded `.txt` corpora and `Y/N/U` evaluation CSVs are processed **strictly in memory** and never written to disk.

---

## Quickstart (Local Python)

```bash
git clone https://github.com/setimi/nc-coals-platform.git
cd nc-coals-platform

python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

uvicorn backend.main:app --reload --port 8000
```

Open:
- **Platform UI:** `http://127.0.0.1:8000`
- **Interactive OpenAPI / Swagger Docs:** `http://127.0.0.1:8000/docs`

### Run Tests

```bash
pytest -v
```

### Run with Docker

```bash
docker build -t nc-coals-platform .
docker run --rm -p 8000:8000 nc-coals-platform
```

---

## Platform Features

1. **Extraction Studio** — Full control over every NC-COALS parameter:
   - Language toggle (`French` / `العربية` with full RTL support)
   - Upload any `.txt` corpus or paste text directly
   - One-click presets: `Step 0a Legacy COALS` → `Step 1` → `Step 2` → `Step 3` → `Step 4a` → `Step 4b NC-COALS`
   - Preprocessing modes (`P0`, `P1`, `P2`, `P5`), context window (`W`), vocab cap (`V` up to `15,000`), SVD dim (`D` up to `200`), `n_iter`, `max_ngram`, `min_freq`, `top_k`
   - Live sliders for `α` (`0.40`), `β` (`0.55`), `γ` (`0.35`), and `Gate_POS` penalty (`0.15`)
   - All 6 enhancement switches + editable positive (`S⁺`) & negative (`S⁻`) seed sets
   - Interactive **2D TruncatedSVD Semantic Space** canvas with collision-free labels & hover tooltips
   - **UTF-8 CSV** and **JSON** export
2. **Alignment Studio (T9)** — Cross-lingual **Arabic ↔ French** terminology alignment:
   - Pull extracted terms straight from **Extraction Studio** or paste custom lists
   - Live on GitHub Pages via **Transformers.js** (`Xenova/paraphrase-multilingual-MiniLM-L12-v2`, quantized ONNX/WebAssembly) + instant preview mode
   - Locally via Python FastAPI (`pip install -r requirements-neural.txt`) supporting both **`paraphrase-multilingual-MiniLM-L12-v2`** and **`bert-base-multilingual-cased`** (mean pooling)
   - Similarity threshold (`θ`), Top-K retrieval, **Mutual 1:1** toggle, **Cosine Similarity Heatmap**, `Acc@1`/`@5`/`@10`/`MRR` evaluation, and CSV export
3. **Compare Steps** — Run any two stages side-by-side (`0a` vs `4b`) in Python and inspect Top-25 rank shifts (`Δ`).
4. **Evaluate Pool** — Paste or upload your own private `term,Y|N|U` reference pool to compute `Precision@K`, `Pool Recall@K`, `Pool F1@K`, and `nDCG@K` locally.
5. **Paper Benchmarks** — Verified manuscript results (`Table 11`, `Table 12`, `Table 13`, `Table 14`, `Table 15`, `Table 16`) plus the clearly labeled Test 2 exploratory SVD sensitivity table.
6. **API & Equations** — Exact formulas and REST endpoint reference.

---

## REST API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Backend status & NumPy/SciPy/scikit-learn/neural availability |
| `GET` | `/api/presets` | Demo texts, paper `S⁺`/`S⁻` seeds, Step `0a`–`4b` presets, alignment demo |
| `GET` | `/api/benchmarks` | Verified manuscript tables & Test 2 sensitivity summary |
| `POST` | `/api/extract` | Run NC-COALS extraction on JSON text payload |
| `POST` | `/api/extract/upload` | Upload `.txt` corpus via `multipart/form-data` |
| `POST` | `/api/compare` | Side-by-side comparison of two pipeline presets |
| `POST` | `/api/evaluate` | Evaluate active config against a private `Y/N/U` pool |
| `POST` | `/api/export/csv` | Download ranked terminology as UTF-8 BOM CSV |
| `POST` | `/api/align` | Align Arabic ↔ French terms (MiniLM or mBERT) |
| `POST` | `/api/align/evaluate` | Evaluate retrieval (`Acc@1`/`@5`/`@10`, `MRR`) on gold pairs |
| `POST` | `/api/align/export/csv` | Download aligned bilingual pairs as UTF-8 BOM CSV |

---

## Screenshots

| Extraction Studio (French · Step 4b) | Alignment Studio (T9 · MiniLM / mBERT) |
| :---: | :---: |
| ![Extraction Studio](docs/screenshots/extraction-studio.png) | ![Alignment Studio](docs/screenshots/alignment-studio.png) |

| Arabic RTL Extraction Studio | Paper Benchmarks Suite (T11–T16) |
| :---: | :---: |
| ![Arabic RTL Extraction](docs/screenshots/extraction-arabic-rtl.png) | ![Benchmarks View](docs/screenshots/benchmarks-view.png) |

---

## Academic Citability & Deployment Mirrors

- **Automatic GitHub Citation:** A [`CITATION.cff`](CITATION.cff) file is included so GitHub renders a one-click **"Cite this repository"** button (BibTeX & APA).
- **Zenodo Software DOI (Recommended for `v1.0.0`):** Enable the repository in [Zenodo → GitHub](https://zenodo.org/account/settings/github/) before cutting the `v1.0.0` release to mint a permanent citable DOI.
- **Hugging Face Docker Space:** Because this repo includes a ready-to-run [`Dockerfile`](Dockerfile), you can mirror it directly to a Hugging Face Space (`sdk: docker`, port `8000`) to widen discovery across the NLP community.

## Citation

```bibtex
@unpublished{setha-aliane-2026-nccoals,
  title  = {A Hybrid Distributional--Neural Framework for Bilingual Terminology Extraction},
  author = {Setha, Imene and Aliane, Hassina},
  year   = {2026},
  note   = {CERIST (Research Center on Scientific and Technical Information), Algiers, Algeria. ORCID: 0000-0001-7555-5949}
}
```

## License

MIT License — see [LICENSE](LICENSE).

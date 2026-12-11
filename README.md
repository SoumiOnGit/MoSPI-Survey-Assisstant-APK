# MoSPI Survey Assistant — deployed app repository

AI-powered assistant for survey **field operations**: describe a fieldwork
situation in natural language (English or Hindi) and the system retrieves the
applicable guidance from the selected survey's approved manual, explains how
it applies, cites the document, section and PDF page, and states explicitly
when the documentation does not support an answer.

This repository contains **everything needed to run and rebuild the deployed
system**: the FastAPI backend (hosted on Render), the Flutter Android app
source, the knowledge base (manuals, chunks and search index) and the ONNX
embedding model.

| | |
|---|---|
| **Live backend** | `https://mospi-survey-assistant.onrender.com` — `GET /health` |
| **Ready-to-install APK** | Download from the [Releases](../../releases) page — no Flutter required |
| **Full development repository** (tests, evaluation reports, PRD) | https://github.com/SoumiOnGit/MoSPI-Survey-Assisstant |
| **Stack** | Python 3.13 · FastAPI · FAISS + BM25 (RRF) · Groq `openai/gpt-oss-120b` · Flutter |

## Repository structure

```
├── backend/          FastAPI service
│   ├── app/          routes, cache, generation queue
│   ├── retrieval/    hybrid search (FAISS + BM25 + RRF), query planning
│   ├── generation/   versioned prompt, claim-level answer validation
│   ├── ingestion/    PDF extraction, cleaning, chunking, indexing
│   ├── language/     Hindi detection, transliteration, translation
│   ├── rules/        deterministic rule-engine pilot (flagged off)
│   └── evaluation/   dataset, metrics, runner
├── mobile/           Flutter Android client (chat UI, survey picker, sources)
├── data/raw/         approved survey manuals (PDF) + manifests
├── data/processed/   extracted text and chunked passages
├── data/index/       FAISS vectors + BM25 index + chunk metadata
├── models/onnx/      exported MiniLM embedding model (CPU, ONNX Runtime)
├── docs/             cloud-deployment.md
├── Dockerfile        image used by Render
└── render.yaml       Render blueprint (auto-deploys on push to main)
```

## 1. Use the live service (no setup)

```bash
# health: index version, provider circuit, queue state
curl -s https://mospi-survey-assistant.onrender.com/health

# ask a question
curl -s -X POST https://mospi-survey-assistant.onrender.com/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How is the major activity of an enterprise determined?",
       "survey_id": "asisse_2026", "language": "en"}'
```

Responses carry `status` (`answered | insufficient_evidence |
conflicting_evidence | evidence_only`), a structured `answer`, `citations[]`
with manual/section/page, `warnings[]` and `provenance` (index version,
prompt version, validation results).

## 2. Run the backend locally

Prerequisites: **Python 3.13** and a free **Groq API key**
(https://console.groq.com). The index and embedding model are already in the
repository — no ingestion or index build is required.

```powershell
pip install -r requirements-cloud.txt

$env:MOSPI_GROQ_API_KEY   = "gsk_..."        # your key, never commit it
$env:MOSPI_LLM_PROVIDER   = "groq"
$env:MOSPI_GROQ_MODEL     = "openai/gpt-oss-120b"
$env:MOSPI_TRANSLATION    = "groq"
$env:MOSPI_EMBEDDING_BACKEND = "onnx"
$env:MOSPI_ONNX_MODEL_DIR = "./models/onnx/minilm"

uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Or with Docker (same image Render builds):

```bash
docker build -t mospi-survey-assistant .
docker run -p 8000:8000 -e MOSPI_GROQ_API_KEY=gsk_... mospi-survey-assistant
```

## 3. Build the Android app

Prerequisites: **Flutter 3.x** with the Android toolchain.

```powershell
cd mobile
flutter build apk --release
adb install -r build\app\outputs\flutter-apk\app-release.apk
```

The compiled default API base is the live backend above, so the freshly built
app works immediately. To point it at your own backend instead:

```powershell
flutter build apk --release --dart-define=API_BASE=https://your-backend.example.com --dart-define=API_TIMEOUT_S=320
```

## Deploying to Render

`render.yaml` is a Blueprint: connect this repo in Render → **New →
Blueprint**, set the secret **`MOSPI_GROQ_API_KEY`** in the dashboard
(it is intentionally `sync: false` and never stored here), and deploy. Every
push to `main` auto-deploys. Full details, environment-variable reference and
operational notes are in [`docs/cloud-deployment.md`](docs/cloud-deployment.md).

| Variable | Value | Purpose |
|---|---|---|
| `MOSPI_LLM_PROVIDER` | `groq` | hosted generation; no local fallback |
| `MOSPI_GROQ_API_KEY` | *(secret)* | Groq key, dashboard only |
| `MOSPI_GROQ_MODEL` | `openai/gpt-oss-120b` | generation model |
| `MOSPI_TRANSLATION` | `groq` | Hindi ↔ English bridge |
| `MOSPI_EMBEDDING_BACKEND` | `onnx` | CPU embeddings (~300 MB RSS) |
| `MOSPI_ONNX_MODEL_DIR` | `/app/models/onnx/minilm` | exported MiniLM |
| `MOSPI_HOSTED_LLM_MAX_TOKENS` | `900` | complete five-part answers |
| `MOSPI_GENERATION_HARD_TIMEOUT_S` | `120` | matches the app timeout |
| `MOSPI_CACHE` | `1` | versioned exact-answer cache |

## Surveys covered

ASISSE 2026 · ASUSE 2026 · CPI 2024 · NHIS 2026 · NIC 2025 · NCO 2015 ·
NSS 81st round 2026 · PLFS 2026 · UFS — each answer is restricted to the
survey selected in the app's picker.

## Notes

- Render free plan spins down after ~15 min idle; the first request then pays
  a 20–60 s cold start (the app's API timeout is 320 s).
- One generation runs at a time (queue `max_active: 1`) to respect the Groq
  free tier; a quota interruption degrades to `evidence_only` (passages are
  still shown) instead of hanging.
- The app contains **no API key**; all model calls happen server-side.

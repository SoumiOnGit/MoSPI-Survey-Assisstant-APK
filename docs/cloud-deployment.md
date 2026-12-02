# MoSPI Survey Assistant — cloud-only deployment

This image runs the existing FastAPI backend unchanged in behaviour, but with
**no local model inference**:

| Concern | Local (`requirements.txt`) | Cloud (this image) |
|---|---|---|
| Answer generation | Ollama / qwen2.5:3b | **Groq** `openai/gpt-oss-120b` |
| Hindi translation | local NLLB-200 (2.4 GB) | **Groq** via `MOSPI_TRANSLATION=groq` |
| Query embeddings | torch + Sentence Transformers | **ONNX Runtime** + exported MiniLM |
| Vector / keyword search | FAISS + BM25 | identical, baked into the image |
| Manuals, index, chunks | local `data/` | baked into the private image |

The cloud requirements file installs none of torch, transformers,
sentence-transformers, sentencepiece or Ollama, so no local LLM can run.

## Render setup

1. Create a **private** GitHub repo and push this folder (see the commands
   printed by the deployment helper).
2. In Render: **New → Blueprint**, connect the repo. `render.yaml` creates a
   free Docker web service named `mospi-survey-assistant`.
3. Set the secret **`MOSPI_GROQ_API_KEY`** in the dashboard (Environment).
   It is intentionally `sync: false` and never stored in the repo.
4. Deploy. Render builds from `Dockerfile`, serves HTTPS at
   `https://<service>.onrender.com`, and probes `GET /health`.

### Environment variables

| Variable | Value | Why |
|---|---|---|
| `MOSPI_LLM_PROVIDER` | `groq` | fail-closed Groq client; no Ollama fallback |
| `MOSPI_GROQ_API_KEY` | *(secret)* | set in dashboard |
| `MOSPI_GROQ_MODEL` | `openai/gpt-oss-120b` | confirmed generation model |
| `MOSPI_TRANSLATION` | `groq` | Hindi bridge through Groq; no local model |
| `MOSPI_RULE_ENGINE` | `0` | experimental rules stay disabled |
| `MOSPI_EMBEDDING_BACKEND` | `onnx` | 300 MB RSS instead of 620 MB |
| `MOSPI_ONNX_MODEL_DIR` | `/app/models/onnx/minilm` | exported MiniLM |
| `MOSPI_GENERATION_HARD_TIMEOUT_S` | `120` | matches the app timeout |
| `MOSPI_LLM_NUM_PREDICT` | `320` | answer length budget |

## Health and proof of no local inference

```bash
curl -s https://<service>.onrender.com/health
```

Expect: `"llm_provider": "groq"`, `"embedding_backend": "onnx"`,
`"index_version": "11325b0520a3"`, `"translation": {"enabled": true,
"backend": "groq", "installed": true}` and 7 `surveys_indexed`.

Application logs show one line per model call:

```
provider_ok provider=groq request_id=... model=openai/gpt-oss-120b ...
```

No `ollama`, `localhost:11434`, `torch` or `sentence-transformers` import
exists in this image.

## Index integrity

`data/index/hybrid_v1/index_meta.json` was rewritten so `chunks_file` points
at `/app/data/processed/<survey>/chunks.jsonl`. At startup `VectorIndex.load`
re-hashes each file and refuses to serve if a digest differs. All seven
digests were verified before upload; the index version stays
`11325b0520a3` (3,327 chunks, 384 dims, 7 surveys).

## Restart

Render restarts automatically on deploy and on failure. Manual:
**Dashboard → service → Manual Deploy → Deploy latest commit**, or
`POST` a deploy hook if configured. The free plan spins down after ~15 min
idle; the first request after that pays a 20–60 s cold start (the Android app
uses a 120 s timeout).

## Costs

- Render Free web service: **$0** (512 MB, 0.1 CPU, spin-down).
- Groq free tier: **$0** (~8K tokens/min; one active generation is enforced).
- **Total expected: $0/month.** Paid Render (2 GB) is the escape hatch if a
  future index/model needs more RAM (~$25/month).

## Limitations

- Free instance cold starts after idle.
- Groq free-tier rate limits: Hindi questions make ~4–5 extra translation
  calls; the built-in queue serialises them.
- Translation quality now depends on the Groq model; citation markers and
  numbers are still checked structurally (`translation_number_changed`,
  `translation_acronym_changed`) and preserved.

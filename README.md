# Finance Expense Classification & Anomaly Detection Assistant

A runnable **personal portfolio prototype** by Mayank Malhotra, developed with AI assistance. It demonstrates a multi-step expense-review workflow combining classical ML, deterministic policy checks, vector retrieval, and an optional LLM-based explanation path.

Read `docs/WALKTHROUGH.md` before discussing the project. Review, run, and modify the implementation so you can accurately explain your own contribution and the design trade-offs.

## What is actually implemented

- FastAPI: validated `/analyze`, bounded `/batch`, `/health`, interactive `/docs`.
- Public **synthetic** Indian narration dataset, pinned source revision + SHA-256 manifest.
- Scikit-learn character TF-IDF + logistic-regression category classifier.
- Isolation Forest baseline using log amount and hour-of-day sine/cosine.
- 100,000 generated INR transactions bundled as compressed CSV; seedable generator.
- LangGraph orchestration: score -> policy checks -> vector retrieval -> explanation.
- Qdrant local in-memory vector database with TF-IDF policy vectors (lexical, not neural semantic embeddings).
- Deterministic, cited evidence summary works with no API key.
- Optional two **tool-using LangChain LLM agents**: risk analyst and policy reviewer. Live OpenAI use requires your own key/model; optional agent suggestions are separated from authoritative calculated scores/rules.
- Tests include API validation, vector retrieval, leakage checks, rule boundaries, failure fallback, and scripted two-agent tool calling.

## Honest status

The offline graph is a workflow, **not autonomous multi-agent AI**. The optional LLM mode implements two agents, but no live OpenAI calls were made during delivery. A scripted model tests orchestration, not reasoning quality. Do not claim production deployment, real financial accuracy, cost savings, real fraud detection, or live-LLM validation from these tests.

The classifier predicts 16 spending-related categories from a small public synthetic source. Income/cash/transfer categories are excluded in training, but unsupported narrations can still receive a confident wrong label. A 0.55 confidence threshold is a heuristic, not a calibrated guarantee. Anomaly and policy results are separate: a large expense may trigger policy review without being fraud.

## Quick start — Python 3.12

From this repository folder:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux instead:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs. Use `data/example_request.json` with POST `/analyze`.
The repository includes model artifacts trained for the bundled datasets. Joblib artifacts can execute code when loaded: only use artifacts from a source you trust. To regenerate the models and evaluation report, follow the reproduction commands below. If dependency versions differ, retrain rather than forcing incompatible artifacts to load.

Terminal example (macOS/Linux; on Windows use `curl.exe`):

```bash
curl -X POST http://127.0.0.1:8000/analyze -H 'Content-Type: application/json' --data-binary @data/example_request.json
```

The service binds to localhost by default. It has no user authentication, tenancy, durable job queue, or payment integration. Do not expose it publicly as-is. Batch size is capped at 100; the 100k dataset is for offline training/evaluation, not a single HTTP request. Retries of `/analyze` have no money-movement or database-write side effects. Duplicate IDs in a batch remain separate independent analyses.

## Reproduce the training run

```bash
python -m scripts.download_public
python -m scripts.generate_data --rows 100000 --seed 42
python -m scripts.train
python -m pytest -q
```

To generate a larger stress fixture, use `--rows 1000000`. Runtime and accuracy on that size were not measured in this delivery. No credentials are needed for the bundled public source; downloads require internet. `download_public` saves the author's dataset card and a pinned source manifest. The generator is original project code and produces fake data; it never enriches public narrations with invented amounts passed off as real.

## Data sources and limits

1. Public category baseline: https://huggingface.co/datasets/Sumeetgpt/indian-transaction-categorization-synthetic
   - Downloaded revision `3d999ade82265b95f66db004f967cc3219009df6`.
   - Source card says 970 rows, 21 categories, entirely synthetic, MIT license.
   - The original card is bundled at `data/PUBLIC_DATASET_CARD.md`; attribution belongs to Sumeetgpt. Check upstream terms before redistribution. Dataset brand names are not endorsements.
   - Amounts/timestamps are absent. This source cannot validate monetary anomaly detection.
2. Optional larger public source: https://huggingface.co/datasets/mitulshah/transaction-categorization
   - Source card reports 4,501,043 narrations; mostly synthetic; MIT metadata.
   - Files are gated: accept the owner's terms through Hugging Face yourself.
   - `scripts/import_large_public.py` imports up to 100k rows with a pinned revision after you have access. It was not executed in this delivery. It does not silently retrain the baseline or pretend those rows were evaluated.
   - Optional dependencies: `pip install huggingface_hub pyarrow`. Set `HF_TOKEN` locally then run `python -m scripts.import_large_public`.
   - It has no amount or anomaly label. Use it for a separate category experiment; map its taxonomy before combining datasets.
3. `data/synthetic_transactions.csv.gz`: 100k original generated records, 2.5% expected injected large nighttime transactions. Exact counts appear in evaluation outputs. Demo policy thresholds are invented and clearly labeled.

## Measured results

See `artifacts/metrics.json` for full per-class metrics and confusion matrix.
- Classification: macro-F1 **0.9485**, held-out **157** rows. Normalized text groups are disjoint. Vocabulary is fitted on training data only. Merchant/template overlap can still make the task easy; this is not unseen-merchant or real-bank generalization.
- Anomaly detection: last 20k synthetic rows held out; threshold chosen from normal validation data. Precision **0.6778**, recall **1.0000**, F1 **0.8080** on **446 injected cases**. These are intentionally easy injected anomalies, not fraud labels.
- Model threshold is the 99th percentile of normal validation anomaly scores. Threshold changes trade precision against recall and require validation before test evaluation.
- No accuracy threshold is hard-coded into tests to conceal a weak model. Tests check contracts and separation; metrics report actual results.

## Optional live two-agent RAG mode

Use an account/model that supports chat tool calling. Calls can incur charges. Only the submitted demo expense/evidence is sent. Set variables in the process environment; `.env.example` is a reference and is not auto-loaded.

PowerShell:
```powershell
$env:ENABLE_LLM="1"
$env:OPENAI_MODEL="YOUR_TOOL_CAPABLE_MODEL"
$env:OPENAI_API_KEY="YOUR_KEY"
python -m uvicorn app.main:app --reload
```
macOS/Linux:
```bash
export ENABLE_LLM=1
export OPENAI_MODEL=YOUR_TOOL_CAPABLE_MODEL
export OPENAI_API_KEY=YOUR_KEY
python -m uvicorn app.main:app --reload
```

Each agent can call `inspect_evidence` and `search_policy`. Tool execution is required before accepting a finding. JSON is validated; unknown citation IDs are rejected. Each agent has a recursion bound of eight steps, client timeout and one retry. Failure is returned as `failed_offline_fallback`; it is never reported as successful agent execution. The deterministic result remains available.

A valid citation ID alone does not establish that every generated sentence is supported. LLM suggestions are explicitly unverified. Inspect each suggestion against its evidence and build a human-labeled evaluation set before claiming groundedness. A prompt is not a complete prompt-injection defense. This application gives agents only read tools and no authority to modify rules or approve payment.

## Repository map

- `app/schemas.py`: request contracts and validation.
- `app/models.py`: feature construction + trained-model inference.
- `app/retrieval.py`: LangChain Documents, TF-IDF and Qdrant retrieval.
- `app/workflow.py`: LangGraph and optional LangChain agent calls.
- `app/main.py`: FastAPI lifecycle and endpoints.
- `scripts/`: pinned data download, synthetic generator, train/evaluate, optional large importer.
- `tests/test_system.py`: functional and integration tests.
- `docs/WALKTHROUGH.md`: explanations, design trade-offs, exercises and interview questions.
- `policies/demo_policy.json`: five short demo policy clauses; clause IDs are citation units.
- `artifacts/`: models, threshold and actual evaluation results.

## Reproducibility and safety notes

- The checked-in model artifacts correspond to the bundled datasets; regenerate them with `python -m scripts.train` after changing the training data or feature code.
- The optional live LLM path is disabled by default. Keep `OPENAI_API_KEY` and any Hugging Face token in local environment variables; never commit `.env` or credentials.
- The local API has no authentication or tenant isolation and is not configured for public deployment.
- The bundled transaction records are synthetic. Do not describe the evaluation as production finance or fraud-detection performance.

## Accurate resume wording

After you have run and understood the offline implementation:
- Built a FastAPI expense-review prototype using scikit-learn for category classification on a public synthetic transaction dataset and Isolation Forest anomaly detection on a 100,000-row synthetic test dataset.
- Implemented a LangGraph workflow with Qdrant policy retrieval, cited evidence summaries, input validation and automated tests; added an optional two-agent LangChain/OpenAI explanation path.

Only after running and reviewing live agent results, change the second bullet to:
- Implemented and tested a two-agent LangChain workflow orchestrated with LangGraph to review model findings against retrieved policy clauses.

Keep actual dates, use “personal project”, and describe AI assistance accurately if asked. Finishing this now does not make a previous unfinished-project claim historically true.

## References

- https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html
- https://scikit-learn.org/stable/common_pitfalls.html
- https://docs.langchain.com/oss/python/langchain/agents
- https://docs.langchain.com/oss/python/langgraph/graph-api
- https://github.com/qdrant/qdrant-client
- https://fastapi.tiangolo.com/tutorial/

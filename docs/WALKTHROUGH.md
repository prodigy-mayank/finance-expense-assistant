# Understand it before the interview

## 1. Explain the problem in 45 seconds

“I built a local expense review prototype with three distinct checks: category prediction, statistical anomaly scoring, and deterministic demo-policy checks. Classification uses a public synthetic narration dataset. Amount-based anomaly detection uses separately generated data because the public source has no amounts. A graph coordinates the checks and retrieves relevant policy clauses. Optional LLM agents write review suggestions, but they cannot change scores or approve expenses.”

## 2. Trace one request

Use `data/example_request.json`: INR 25,000, missing receipt, timestamp 02:00.
1. Pydantic validates shape and supported currency. Negative amounts, malformed dates and unknown fields are rejected with HTTP 422.
2. The fitted classifier converts description character n-grams into a TF-IDF vector and predicts a category. This is supervised learning: source category labels train logistic regression.
3. `features` transforms amount with log1p and represents hour on a circle using sine/cosine. Isolation Forest scores rarity under a clean synthetic baseline. More negative `score_samples` becomes a larger returned anomaly score after negation.
4. Independent policy rules flag missing receipt and amounts strictly greater than INR 10,000. The boundary at exactly 10,000 is tested.
5. Policy clauses become LangChain Document objects. TF-IDF vectors are stored in actual Qdrant local mode. Query vectors retrieve related clauses; exact triggered rules are also included so approximate ranking cannot hide a required citation.
6. The default result is a factual template tied to computed fields, not an LLM answer. Optional mode runs a risk agent and a policy agent, each with read-only tools. Their generated suggestions are returned separately with unverified status.
7. The response exposes graph trace, scores, threshold, flags, citations, mode and failure status.

## 3. Why two datasets?

The public dataset is a small categorization resource, not a record of real payments. It has no numeric expense amounts. Combining its descriptions with invented numbers without disclosure would create misleading evaluation. We therefore train category prediction separately and benchmark anomaly behavior with explicitly synthetic data. The latter uses different category names but does not feed category into the anomaly model.

Large row count is not evidence of representative data. The 100k generator varies values and IDs but uses a small template vocabulary. It is useful for software testing, reproducibility, and known anomaly scenarios, not for estimating deployment accuracy.

## 4. Understand the models

### Category classifier
Character n-grams tolerate merchant spelling fragments and narration formats. Logistic regression is a fast, inspectable baseline. Its probabilities are not guaranteed calibrated. The 0.55 review threshold is a demo heuristic; select a real threshold on a validation set based on review cost and per-class performance. A 16-class output does not mean the service understands all business expense categories.

Normalize reference numbers before splitting, remove duplicate normalized descriptions, discard conflicting-label groups, and hold out disjoint groups. The vectorizer fits only on training text. This blocks exact normalized-description leakage but not merchant/template overlap. A stronger future experiment holds out merchants, source institutions, and later dates using real labeled data.

### Anomaly detector
Isolation Forest learns unusual combinations without fraud labels. This project deliberately fits on known-normal generated rows. A real application rarely has perfectly clean normal data. Validate robustness to contamination before deployment. Use log amount to reduce scale skew; cyclical hour avoids treating 23:00 and 00:00 as far apart.

Training/validation/test are separate contiguous ranges. Test rows never choose the threshold. Injection flags are used to select a clean training baseline and compute synthetic evaluation, never as feature inputs. The test recall of 1.0 arises from an easy injected mechanism, not universal anomaly detection. Precision 0.678 is a useful discussion: false positives are costly and need human review.

## 5. RAG and agents: precise vocabulary

Retrieval = Qdrant search over TF-IDF vectors. These are lexical vectors, not neural embeddings; synonym matching is limited. Five policy clauses are already small chunks with stable IDs. Arbitrary overlapping chunking would add complexity without benefit here. To add long PDFs later, preserve page/version metadata, split by sections, benchmark retrieval, and rebuild/version the index.

Offline mode = LangGraph deterministic workflow + retrieval + evidence summary. Do not describe it as autonomous multi-agent RAG. Live mode = two role-specific LangChain agents with model-directed tool calling, coordinated by the graph. The risk reviewer and policy reviewer are not an unlimited swarm. They have no writable financial tools. There is no checkpoint persistence, durable memory or human approval UI in this prototype.

RAG does not guarantee truth. Known citation IDs only establish identifiers exist. Claim-level grounding, missing-evidence behavior, contradictory policies and malicious document instructions need a labeled evaluation set plus human review. A successful scripted test proves the software path works, not that a live model reasons well.

## 6. API and engineering decisions

Synchronous endpoints run blocking scikit-learn/Qdrant work through FastAPI's normal sync route execution. Simply changing `def` to `async def` would not make CPU-bound scoring asynchronous. Larger workloads require batch vectorization or job queues. The batch endpoint is intentionally capped at 100 and recomputes per request; it is not optimized for enterprise throughput.

Models load on startup, so missing model files fail clearly. Qdrant policy storage is in-memory and recreated from versioned JSON, sufficient for this small fixed policy corpus. There is no durable transaction database. Requests do not move money. Returned scores and suggestions can be audited by the caller, but this project does not implement an audit-log retention system.

Demo currency is INR only. Cross-currency comparisons without exchange-rate dates and conversion policy would be wrong. Positive amounts only; refunds need their own contract. Production validation would use decimal monetary amounts, timezone policy and immutable source IDs. The simple float representation here is used for ML features and threshold demos, not financial ledger arithmetic.

## 7. Hands-on learning sequence (about 4 hours)

1. 30 minutes: create environment, run tests and invoke Swagger. Explain every response key.
2. 30 minutes: read schemas and main. Add a valid endpoint test without AI-generated solution.
3. 45 minutes: read train/model code. Reproduce metrics. Explain leakage and classifier vs anomaly objectives.
4. 30 minutes: read retrieval and policies. Search “receipt missing”, then an unknown string. Explain why lexical retrieval fails on some synonyms.
5. 45 minutes: read workflow; draw all four nodes. Trace one normal and one policy-flagged expense. If you have a key, enable agents on synthetic data and inspect actual tool behavior.
6. 30 minutes: record a five-minute demonstration, fix one issue, and commit your own change.
7. 30 minutes: answer the questions below without looking at code.

## 8. Interview practice

- Why did you choose logistic regression rather than a transformer?
- Where do category labels come from? How many examples were held out?
- How could merchant-level leakage remain despite normalized-text grouping?
- Why does an anomaly not mean fraud? What does the threshold represent?
- How would you reduce false positives? Which split would tune the threshold?
- Why can't the public source validate amount anomalies?
- What is LangChain doing? What is LangGraph doing? What is Qdrant doing?
- Why are there only five policy chunks? Would embeddings improve retrieval?
- What happens if the LLM never calls inspect_evidence, returns invalid JSON, or cites an unknown policy?
- What do scripted tests prove and not prove?
- How would you add authentication, user isolation, persistent storage and approval workflows?
- Which features did you personally implement or modify after receiving the scaffold?

## 9. Useful changes YOU can implement

- Add a receipt attachment URL field with safe URL validation; never fetch arbitrary URLs server-side.
- Add calibrated classification probabilities using a separate validation approach.
- Add an explicit “unsupported narration” outcome with evaluated examples of income/transfers.
- Replace TF-IDF with a local sentence embedding model and compare retrieval on 20 labeled queries.
- Add an audit table with request ID, model version and policy version; use redacted descriptions.
- Measure batch throughput and p95 latency on your own machine. Record environment and workload.
- Add a front end only after you can demonstrate the API and explain the models.

## 10. Verification ledger

See `artifacts/test_results.txt`, `artifacts/metrics.json`, `artifacts/example_response.json` and `artifacts/verification.json`. Live paid-provider behavior, Docker build, million-row performance and gated dataset import are not verified. Do not replace “not run” with “passed” in a presentation.

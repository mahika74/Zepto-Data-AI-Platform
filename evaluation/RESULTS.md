# Zepto Policy RAG Retrieval Benchmark

**Run date:** 6 December 2026  
**Repository:** [Zepto Data & AI Platform](https://github.com/mahika74/Zepto-Data-AI-Platform)  
**Benchmark script:** `evaluation/benchmark_zepto_policy_retrieval.py`

## Measured results

| Metric | Result |
|---|---:|
| Labelled queries | 20 |
| Knowledge-base documents | 8 |
| Hit@1 | **95.0% (19/20)** |
| Hit@3 | **100.0% (20/20)** |
| MRR@3 | **0.975** |
| Mean retrieval latency | **8.661 ms** |
| Median retrieval latency | 8.241 ms |
| p95 retrieval latency | 11.516 ms |

The expected source ranked first for 19 queries. For the remaining account-information query, the expected source ranked second. All 20 expected sources appeared within the top three results.

## What was measured

The benchmark runs the project's actual `all-MiniLM-L6-v2` embedding model and ChromaDB-backed `build_index()` and `search()` functions. It uses 20 manually labelled paraphrased customer questions, with one expected source document per query.

Latency is local query-embedding plus vector-search time after the embedding model has loaded. It excludes model cold-start, answer generation, and HTTP or production deployment latency.

## Corpus provenance and scope

The eight source documents are concise project summaries of selected sections of the published [Zepto Terms of Use](https://staticweb.zepto.com/terms-of-service/), Version 1.5, last updated 20 August 2026. They cover account information, payment methods, product prices, delivery fees/ETAs, returns, cancellations, refunds, and customer support/security.

These summaries are not a complete policy corpus or legal advice. Product-specific checkout conditions and later source revisions may apply.

## Interpretation

This is a small, curated retrieval benchmark, not a statistically conclusive production evaluation. Hit@3 measures whether the manually expected source appears among the top three results; it does not measure answer correctness, user satisfaction, or broad production RAG quality. The reported latency is a warm-model local retrieval measurement, not an end-to-end API response time.

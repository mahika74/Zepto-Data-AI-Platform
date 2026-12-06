#!/usr/bin/env python3
"""Evaluate the actual Zepto policy embedding + Chroma retrieval path.

Uses the repository's support_assistant.embeddings model, index builder and
search() function. Creates a temporary Chroma store, so the user's persistent
application index is never modified.

Run from the repository root:
    python evaluation/benchmark_zepto_policy_retrieval.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Force the production embedding module to use an isolated temporary Chroma DB.
_TEMP_CHROMA = tempfile.TemporaryDirectory(prefix="zepto-policy-eval-")
os.environ["ZEPTO_CHROMA_PATH"] = str(Path(_TEMP_CHROMA.name) / "chroma_db")
os.environ["ZEPTO_CHROMA_COLLECTION"] = "zepto_policy_eval"

from support_assistant import embeddings  # noqa: E402

TOP_K = 3

# Each query has one manually assigned gold document based on the official
# Zepto Terms of Use summary stored in support_assistant/docs/.
TEST_CASES = [
    {
        "id": "account_accuracy",
        "query": "Who is responsible for keeping my Zepto account information correct and up to date?",
        "expected_source": "doc_01",
    },
    {
        "id": "account_credentials",
        "query": "What should users do to protect their account login credentials?",
        "expected_source": "doc_01",
    },
    {
        "id": "payment_methods",
        "query": "Where can I see which payment options are available for my order?",
        "expected_source": "doc_02",
    },
    {
        "id": "payment_processor_terms",
        "query": "Can a third-party payment gateway have separate terms for processing my transaction?",
        "expected_source": "doc_02",
    },
    {
        "id": "seller_product_prices",
        "query": "Who determines the prices of products listed on the Zepto platform?",
        "expected_source": "doc_03",
    },
    {
        "id": "price_changes",
        "query": "Can the listed product price change, and when should I verify it?",
        "expected_source": "doc_03",
    },
    {
        "id": "eta_variability",
        "query": "Why might my delivery arrive later than the estimated arrival time shown in the app?",
        "expected_source": "doc_04",
    },
    {
        "id": "extra_delivery_fees",
        "query": "Where are rain, surge, late night and small cart charges shown before I pay?",
        "expected_source": "doc_04",
    },
    {
        "id": "delivery_eta_factors",
        "query": "Can traffic, bad weather or high demand affect an order's delivery estimate?",
        "expected_source": "doc_04",
    },
    {
        "id": "wrong_or_damaged_item",
        "query": "What can I do if the delivered product is incorrect or arrived damaged?",
        "expected_source": "doc_05",
    },
    {
        "id": "return_condition",
        "query": "Do eligible products need to be unopened, unused and returned within the allowed time?",
        "expected_source": "doc_05",
    },
    {
        "id": "gift_card_returns",
        "query": "Can a customer return a Zepto digital gift card or voucher?",
        "expected_source": "doc_05",
    },
    {
        "id": "cancellation_acceptance",
        "query": "Does a cancellation request from a customer automatically cancel the order?",
        "expected_source": "doc_06",
    },
    {
        "id": "seller_cancellation",
        "query": "What happens when the seller cancels an order because an item is out of stock?",
        "expected_source": "doc_06",
    },
    {
        "id": "refund_processing_period",
        "query": "How long can an eligible refund take after the return is verified and approved?",
        "expected_source": "doc_07",
    },
    {
        "id": "prepaid_refund_destination",
        "query": "Where is the refund credited when I paid for my order online in advance?",
        "expected_source": "doc_07",
    },
    {
        "id": "cod_refund_destination",
        "query": "How is a refund issued for an order that was paid for with cash on delivery?",
        "expected_source": "doc_07",
    },
    {
        "id": "order_support_channel",
        "query": "How do I contact Zepto about a problem with an order or refund?",
        "expected_source": "doc_08",
    },
    {
        "id": "fraud_sensitive_credentials",
        "query": "Should I share my OTP, CVV or UPI PIN with a person claiming to be Zepto support?",
        "expected_source": "doc_08",
    },
    {
        "id": "grievance_timeline",
        "query": "Within how much time should Zepto acknowledge and resolve a customer grievance?",
        "expected_source": "doc_08",
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=str(ROOT / "evaluation" / "zepto_policy_retrieval_results.json"),
        help="Path for the machine-readable JSON report.",
    )
    args = parser.parse_args()

    report_path = Path(args.output).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    documents, source_ids, _ = embeddings.load_policy_documents()
    expected_ids = {case["expected_source"] for case in TEST_CASES}
    missing_gold = sorted(expected_ids - set(source_ids))
    if missing_gold:
        raise RuntimeError(
            "Evaluation references missing policy source IDs: "
            + ", ".join(missing_gold)
        )

    print(f"Loaded {len(documents)} non-empty policy documents.")
    print(f"Loading embedding model: {embeddings.MODEL_NAME}")
    embeddings.build_index()

    rows = []
    durations = []

    for index, case in enumerate(TEST_CASES, start=1):
        started = time.perf_counter()
        result = embeddings.search(case["query"], n_results=TOP_K)
        elapsed = time.perf_counter() - started
        durations.append(elapsed)

        ranked_ids = result["ids"][0]
        distances = result.get("distances", [[]])[0] if result.get("distances") else []
        expected = case["expected_source"]

        rank = (
            ranked_ids.index(expected) + 1
            if expected in ranked_ids
            else None
        )

        row = {
            "case_id": case["id"],
            "query": case["query"],
            "expected_source": expected,
            "rank": rank,
            "hit_at_1": rank == 1,
            "hit_at_3": rank is not None and rank <= TOP_K,
            "reciprocal_rank_at_3": round(1.0 / rank, 6) if rank else 0.0,
            "retrieved_sources": ranked_ids,
            "cosine_distances": [
                round(float(value), 6) for value in distances
            ],
            "retrieval_latency_ms": round(elapsed * 1000, 3),
        }
        rows.append(row)
        print(
            f"[{index:02d}/{len(TEST_CASES)}] {case['id']}: "
            f"rank={rank}, retrieved={ranked_ids}, "
            f"{row['retrieval_latency_ms']} ms",
            flush=True,
        )

    total = len(rows)
    hits_1 = sum(row["hit_at_1"] for row in rows)
    hits_3 = sum(row["hit_at_3"] for row in rows)
    mrr_3 = statistics.mean(row["reciprocal_rank_at_3"] for row in rows)
    mean_ms = statistics.mean(durations) * 1000
    median_ms = statistics.median(durations) * 1000
    p95_ms = percentile([value * 1000 for value in durations], 0.95)

    corpus_manifest = []
    for source_id in sorted(source_ids):
        source_file = embeddings.DOCS_PATH / f"{source_id}.txt"
        corpus_manifest.append({
            "source_id": source_id,
            "file": source_file.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(source_file),
            "characters": len(source_file.read_text(encoding="utf-8")),
        })

    report = {
        "evaluation": "Zepto policy RAG semantic retrieval benchmark",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository": "https://github.com/mahika74/Zepto-Data-AI-Platform",
        "embedding_model": embeddings.MODEL_NAME,
        "vector_store": "ChromaDB",
        "similarity_metric": "cosine",
        "top_k": TOP_K,
        "corpus": {
            "document_count": len(source_ids),
            "documents": corpus_manifest,
            "policy_source": embeddings.POLICY_SOURCE_URL,
            "policy_source_version": embeddings.POLICY_SOURCE_VERSION,
            "policy_source_last_updated": embeddings.POLICY_SOURCE_LAST_UPDATED,
            "scope": (
                "Eight concise project summaries of the published Zepto Terms "
                "of Use. Not a complete policy corpus; product-specific terms "
                "and subsequent source revisions may apply."
            ),
        },
        "summary": {
            "query_count": total,
            "hit_at_1_count": hits_1,
            "hit_at_1_pct": round(hits_1 / total * 100, 2),
            "hit_at_3_count": hits_3,
            "hit_at_3_pct": round(hits_3 / total * 100, 2),
            "mrr_at_3": round(mrr_3, 4),
            "mean_retrieval_latency_ms": round(mean_ms, 3),
            "median_retrieval_latency_ms": round(median_ms, 3),
            "p95_retrieval_latency_ms": round(p95_ms, 3) if p95_ms is not None else None,
        },
        "methodology": [
            "Each query has one manually assigned relevant source document.",
            "The benchmark runs the project's actual build_index() and search() functions.",
            "Embeddings are generated with the same all-MiniLM-L6-v2 model and normalized before cosine search.",
            "Chroma uses an isolated temporary persistent directory; the application's stored index is not overwritten.",
            "Hit@k checks whether the expected source appears in the top-k results; MRR@3 rewards higher-ranked relevant sources.",
            "Latency measures local query embedding plus Chroma retrieval after model loading; it excludes answer generation and API/network latency.",
        ],
        "cases": rows,
    }

    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nRETRIEVAL EVALUATION SUMMARY")
    print(json.dumps(report["summary"], indent=2))
    print(f"\nReport saved to: {report_path}")

    # Quality gate: fail CI if corpus coverage or top-3 retrieval is below 80%.
    return 0 if hits_3 / total >= 0.80 else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        _TEMP_CHROMA.cleanup()

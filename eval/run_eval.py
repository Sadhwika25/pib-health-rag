"""Automated retrieval and grounding evaluation runner for the PIB Health RAG pipeline."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.config import PROJECT_ROOT, get_settings
from src.embeddings import GeminiEmbedder
from src.rag import GeminiGenerator, RAGPipeline
from src.vector_store import VectorStore

EVAL_PATH = PROJECT_ROOT / "eval" / "eval_questions.json"
REPORT_PATH = PROJECT_ROOT / "eval" / "eval_report.json"


def main() -> None:
    settings = get_settings()
    store = VectorStore.load()
    embedder = GeminiEmbedder(
        api_key=settings.gemini_api_key,
        model=settings.embed_model,
        output_dimensionality=settings.embedding_dim,
    )
    generator = GeminiGenerator(
        api_key=settings.gemini_api_key,
        model=settings.llm_model,
    )
    pipeline = RAGPipeline(
        vector_store=store,
        embedder=embedder,
        generator=generator,
        settings=settings,
    )

    cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    results = []
    in_domain_total = 0
    in_domain_hits = 0
    ood_total = 0
    ood_abstains = 0

    for case in cases:
        resp = pipeline.answer(case["question"])
        expected_abstain = bool(case["expected_abstain"])
        retrieved_blob = " ".join(r.chunk.text for r in resp.sources).lower()
        answer_lower = resp.answer.lower()

        if expected_abstain:
            ood_total += 1
            passed = resp.abstained
            if passed:
                ood_abstains += 1
        else:
            in_domain_total += 1
            facts = [f.lower() for f in case["expected_facts"]]
            # Retrieval and answer are scored separately; every gold fact must be present.
            retrieval_hit = all(f in retrieved_blob for f in facts)
            if retrieval_hit:
                in_domain_hits += 1
            cited = set(re.findall(r"chunk_\d+", resp.answer))
            valid_citations = bool(cited) and cited <= {r.chunk.chunk_id for r in resp.sources}
            passed = (
                retrieval_hit
                and not resp.abstained
                and all(f in answer_lower for f in facts)
                and valid_citations
            )

        status = "PASS" if passed else "FAIL"
        print(
            f"[{status}] {case['id']} | abstain={resp.abstained} (exp={expected_abstain}) "
            f"| top_sim={resp.top_similarity:.3f} | {case['question']}"
        )
        print(f"       Answer: {resp.answer[:160].replace(chr(10), ' ')}")
        results.append(
            {
                "id": case["id"],
                "question": case["question"],
                "expected_abstain": expected_abstain,
                "abstained": resp.abstained,
                "top_similarity": round(resp.top_similarity, 4),
                "retrieved_chunks": [
                    {
                        "chunk_id": r.chunk.chunk_id,
                        "section_title": r.chunk.section_title,
                        "score": round(r.score, 4),
                    }
                    for r in resp.sources
                ],
                "answer": resp.answer,
                "passed": passed,
            }
        )

    passed_total = sum(r["passed"] for r in results)
    summary = {
        "passed": f"{passed_total}/{len(results)}",
        "in_domain_retrieval_hit_rate": (
            round(in_domain_hits / in_domain_total, 3) if in_domain_total else 0.0
        ),
        "in_domain_hits": f"{in_domain_hits}/{in_domain_total}",
        "ood_abstention_rate": (
            round(ood_abstains / ood_total, 3) if ood_total else 0.0
        ),
        "ood_abstains": f"{ood_abstains}/{ood_total}",
        "cases": results,
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSummary:")
    print(f"  Cases passed (facts + citations / abstention): {summary['passed']}")
    print(f"  In-domain Retrieval Hit@{settings.top_k}: {summary['in_domain_hits']}")
    print(f"  Out-of-domain Abstention Rate: {summary['ood_abstains']}")
    print(f"  Full report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()

"""RAGAS-inspired Hybrid RAG Evaluation Benchmark for VaultMind AI."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from backend.ocr_engine import chunk_text
from backend.rag_engine import HybridRAGEngine

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"

EVAL_CORPUS = [
    {
        "doc_id": 101,
        "doc_title": "Operating_Systems_Unit3_Notes.pdf",
        "source_type": "pdf",
        "page_num": 1,
        "text": (
            "Deadlock occurs in operating systems when a set of processes are blocked because each process holds "
            "a resource and waits for another resource held by another process. Coffman identified four necessary "
            "conditions for deadlock: Mutual Exclusion, Hold and Wait, No Preemption, and Circular Wait."
        ),
    },
    {
        "doc_id": 101,
        "doc_title": "Operating_Systems_Unit3_Notes.pdf",
        "source_type": "pdf",
        "page_num": 2,
        "text": (
            "Virtual memory separates logical memory seen by users from physical memory using demand paging. "
            "A page fault occurs when a process accesses a page not currently in RAM, causing the OS to load it "
            "from swap space. Thrashing happens when a process spends more time paging than executing instructions."
        ),
    },
    {
        "doc_id": 102,
        "doc_title": "DBMS_Normalization_CheatSheet.pdf",
        "source_type": "pdf",
        "page_num": 1,
        "text": (
            "Database normalization removes update anomalies. First Normal Form (1NF) enforces atomic values. "
            "Second Normal Form (2NF) removes partial dependencies on composite keys. Third Normal Form (3NF) "
            "eliminates transitive dependencies, while Boyce-Codd Normal Form (BCNF) requires every determinant to be a superkey."
        ),
    },
    {
        "doc_id": 103,
        "doc_title": "Laptop_Warranty_Invoice.pdf",
        "source_type": "pdf",
        "page_num": 1,
        "text": (
            "ThinkPad Pro Warranty Policy: Standard hardware warranty covers battery and motherboard defects for 24 months "
            "from invoice date. Liquid spills and accidental physical damage require CarePack Plus coverage."
        ),
    },
]

EVAL_QA = [
    {
        "question": "What are the four Coffman conditions required for deadlock?",
        "expected_doc": "Operating_Systems_Unit3_Notes.pdf",
        "expected_page": 1,
        "expected_terms": ["mutual exclusion", "hold and wait", "no preemption", "circular wait"],
    },
    {
        "question": "When does thrashing happen in virtual memory?",
        "expected_doc": "Operating_Systems_Unit3_Notes.pdf",
        "expected_page": 2,
        "expected_terms": ["paging", "executing", "virtual memory"],
    },
    {
        "question": "How is BCNF different from 3NF in database normalization?",
        "expected_doc": "DBMS_Normalization_CheatSheet.pdf",
        "expected_page": 1,
        "expected_terms": ["determinant", "superkey", "transitive"],
    },
    {
        "question": "How long does the standard laptop hardware warranty last?",
        "expected_doc": "Laptop_Warranty_Invoice.pdf",
        "expected_page": 1,
        "expected_terms": ["24 months", "battery", "motherboard"],
    },
]


def run_rag_evaluation() -> Dict[str, object]:
    chunks = []
    cid = 1
    for item in EVAL_CORPUS:
        for idx, ch in enumerate(chunk_text(item["text"], page_num=item["page_num"])):
            chunks.append(
                {
                    "id": cid,
                    "doc_id": item["doc_id"],
                    "doc_title": item["doc_title"],
                    "source_type": item["source_type"],
                    "page_num": ch["page_num"],
                    "chunk_index": idx,
                    "content": ch["content"],
                    "redacted_content": ch["redacted_content"],
                }
            )
            cid += 1

    rag = HybridRAGEngine()
    rag.build_index(chunks)

    recall_at_1 = []
    recall_at_3 = []
    context_precisions = []
    faithfulness_scores = []
    latencies = []

    for qa in EVAL_QA:
        t0 = time.perf_counter()
        res = rag.search(qa["question"], top_k=3)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        hits = res["results"]

        top1_match = bool(
            hits and hits[0]["doc_title"] == qa["expected_doc"] and hits[0]["page_num"] == qa["expected_page"]
        )
        top3_match = any(
            h["doc_title"] == qa["expected_doc"] and h["page_num"] == qa["expected_page"] for h in hits
        )
        recall_at_1.append(float(top1_match))
        recall_at_3.append(float(top3_match))

        relevant_in_top3 = sum(1 for h in hits if h["doc_title"] == qa["expected_doc"])
        context_precisions.append(relevant_in_top3 / max(len(hits), 1))

        top_text = hits[0]["content"].lower() if hits else ""
        term_hits = sum(1 for t in qa["expected_terms"] if t in top_text)
        faithfulness_scores.append(term_hits / len(qa["expected_terms"]))

    report = {
        "benchmark_queries": len(EVAL_QA),
        "corpus_chunks": len(chunks),
        "recall_at_1": round(float(np.mean(recall_at_1)), 4),
        "recall_at_3": round(float(np.mean(recall_at_3)), 4),
        "context_precision": round(float(np.mean(context_precisions)), 4),
        "grounded_faithfulness": round(float(np.mean(faithfulness_scores)), 4),
        "p50_retrieval_ms": round(float(np.percentile(latencies, 50)), 3),
        "p95_retrieval_ms": round(float(np.percentile(latencies, 95)), 3),
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS_DIR / "rag_eval.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    print(json.dumps(run_rag_evaluation(), indent=2))

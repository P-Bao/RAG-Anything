"""Live integration test for top_k retrieval recall over indexed documents.

Evaluates retrieval recall limited to the 4 PDF documents pinned in
scripts/kg_index_pdfs.py:
  1. 6a8ee761694f1f325e516aa9 - Sổ tay sinh viên 2026
  2. 6a8f144188f0aede5ebc8828 - Quyết định công tác cố vấn học tập 2022
  3. 6a8eec753b7bc85ec8357ed7 - Thông báo xét tuyển bổ sung ThS tích hợp
  4. 6a8eec423b7bc85ec8357ed6 - Quy định xét tuyển bổ sung tài năng

Requires running KG RAG stack (API server on port 8009, LightRAG, embed & rerank).
Automatically skips if API server is unreachable.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx
import pytest

CASES_FILE = Path(__file__).parent / "retrieval_cases.json"
BASE_URL = os.getenv("RAG_BASE_URL", "http://localhost:8009").rstrip("/")
API_KEY = os.getenv("RAG_API_KEY", "")
TIMEOUT = float(os.getenv("RAG_TIMEOUT", "60.0"))

# Mapping between Mongo ObjectIds from scripts/kg_index_pdfs.py (REINDEX_DOC_IDS)
# and LightRAG MD5 hash document IDs across both embedding models:
# - llama-nemotron-embed-vl-1b-v2 (rag-storage)
# - Nemotron-3.5-Embed-1B-BF16 (rag-storage_nemotron35)
DOC_ID_MAP: dict[str, set[str]] = {
    "6a8ee761694f1f325e516aa9": {
        "doc-89b5db34ede9477e23d8cc7bb5ec4c37",
        "doc-42d73d0894c68243c4ebfda4a14e427b",
    },  # Sổ tay sinh viên 2026
    "6a8f144188f0aede5ebc8828": {
        "doc-03b254c2634ac852e24d615dec5b2709",
        "doc-cbc38182424e943a08434d16e2b3fdab",
    },  # QĐ công tác CVHT 2022
    "6a8eec753b7bc85ec8357ed7": {
        "doc-5a98628df48e5f8de5871bd0d856db0e",
        "doc-d2410cb795e7f97bed5d7e9a3c86af3f",
    },  # TB xét tuyển ThS tích hợp
    "6a8eec423b7bc85ec8357ed6": {
        "doc-1eef0682711077428ba51b4705802572",
        "doc-94354857b93e36aef7bd24f503e3c87e",
    },  # QĐ xét tuyển bổ sung tài năng
}


def _load_cases() -> list[dict]:
    with open(CASES_FILE, encoding="utf-8") as f:
        return json.load(f)


def _check_service_ready() -> bool:
    try:
        res = httpx.get(f"{BASE_URL}/readyz", timeout=3.0)
        return res.status_code == 200
    except (httpx.HTTPError, OSError):
        return False


pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not _check_service_ready(),
        reason=f"KG RAG API server is not accessible or not ready at {BASE_URL}",
    ),
]


def _build_params(top_k: int | None = None):
    cases = _load_cases()
    params = []
    for c in cases:
        marks = []
        xfail_at = c.get("xfail_at")
        should_xfail = (
            (top_k in xfail_at)
            if isinstance(xfail_at, list) and top_k is not None
            else bool(c.get("xfail"))
        )
        if should_xfail:
            marks.append(
                pytest.mark.xfail(reason=c.get("xfail_reason") or "Expected low recall")
            )
        params.append(pytest.param(c, id=f"{c['modality']}-{c['id']}", marks=marks))
    return params


def _check_hit(case: dict, documents: list[dict]) -> tuple[bool, int]:
    """Hit khi top-k chứa tài liệu mong đợi (`expected_doc_id`) đúng `modality`.

    Hỗ trợ cả Mongo ObjectId từ scripts/kg_index_pdfs.py và LightRAG doc-* hash ID.
    So khớp thêm `modality` để các case `table`/`image` không báo HIT giả khi
    chỉ truy xuất trúng một chunk `text` bất kỳ cùng thuộc PDF lớn.
    """
    expected_doc_id = case["expected_doc_id"]
    mapped = DOC_ID_MAP.get(expected_doc_id, set()) | {expected_doc_id}
    expected_modality = case.get("modality")

    for rank, doc in enumerate(documents, start=1):
        doc_id = (
            (doc.get("doc") or {}).get("document_id")
            or (doc.get("metadata") or {}).get("doc_id")
        )
        source_path = (
            (doc.get("doc") or {}).get("source_path")
            or (doc.get("metadata") or {}).get("source_path")
            or ""
        )
        asset_key = doc.get("asset_key") or ""
        modality = doc.get("modality")

        doc_matches = (
            doc_id in mapped
            or source_path in mapped
            or any(m in asset_key for m in mapped)
        )
        if not doc_matches:
            continue

        if not expected_modality or expected_modality == "text":
            return True, rank
        if modality == expected_modality:
            return True, rank
        if expected_modality == "table" and (
            modality == "table" or "<table>" in (doc.get("text") or "").lower()
        ):
            return True, rank

    return False, -1


def run_case(case: dict, top_k: int = 5) -> dict:
    """Run one case against the live API and report the outcome."""
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"

    payload = {
        "messages": [{"role": "user", "content": case["query"]}],
        "top_k": top_k,
    }
    started = time.perf_counter()
    with httpx.Client(timeout=TIMEOUT) as client:
        res = client.post(f"{BASE_URL}/v2/rag/", json=payload, headers=headers)
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    if res.status_code != 200:
        return {
            "id": case["id"],
            "modality": case["modality"],
            "status": "error",
            "hit": False,
            "rank": -1,
            "latency_ms": elapsed_ms,
            "detail": res.text[:200],
        }

    body = res.json()
    documents = body.get("documents", [])
    hit, rank = _check_hit(case, documents)
    return {
        "id": case["id"],
        "modality": case["modality"],
        "status": "hit" if hit else "miss",
        "hit": hit,
        "rank": rank,
        "latency_ms": elapsed_ms,
        "server_latency_ms": (body.get("meta") or {}).get("latency_ms"),
        "fusion": (body.get("meta") or {}).get("fusion"),
        "documents": documents,
    }


@pytest.mark.parametrize("case", _build_params(top_k=5))
def test_retrieval_top5_recall(case: dict):
    result = run_case(case, top_k=5)
    documents = result["documents"]
    details = [
        {
            "rank": idx + 1,
            "modality": d.get("modality"),
            "reference_id": d.get("reference_id"),
            "doc_id": (d.get("doc") or {}).get("document_id"),
            "score": round(d.get("score") or 0.0, 4),
        }
        for idx, d in enumerate(documents)
    ]

    expected_target = f"doc_id={case['expected_doc_id']}, modality={case['modality']}"

    assert result["status"] != "error", f"API error: {result['detail']}"
    assert len(documents) <= 50, f"Expected at most candidates returned, got {len(documents)}"

    assert result["hit"], (
        f"Case '{case['id']}' ({case['modality']}) MISS in top 5.\n"
        f"Query: {case['query']}\n"
        f"Expected: {expected_target}\n"
        f"Returned ({len(documents)} docs): {details}"
    )


@pytest.mark.parametrize("case", _build_params(top_k=20))
def test_retrieval_top20_recall(case: dict):
    result = run_case(case, top_k=20)
    expected_target = f"doc_id={case['expected_doc_id']}, modality={case['modality']}"

    assert result["status"] != "error", f"API error: {result['detail']}"
    assert result["hit"], (
        f"Case '{case['id']}' ({case['modality']}) MISS in top 20.\n"
        f"Query: {case['query']}\n"
        f"Expected: {expected_target}"
    )


@pytest.mark.parametrize("case", _build_params(top_k=40))
def test_retrieval_top40_recall(case: dict):
    result = run_case(case, top_k=40)
    expected_target = f"doc_id={case['expected_doc_id']}, modality={case['modality']}"

    assert result["status"] != "error", f"API error: {result['detail']}"
    assert result["hit"], (
        f"Case '{case['id']}' ({case['modality']}) MISS in top 40.\n"
        f"Query: {case['query']}\n"
        f"Expected: {expected_target}"
    )


def test_retrieval_summary_report():
    """Summary test collecting Hit@5, Hit@20, Hit@40 and MRR stats across all modalities."""
    cases = _load_cases()
    ks = [5, 20, 40]
    results = {
        k: {
            "text": {"hit": 0, "total": 0, "rr_sum": 0.0},
            "table": {"hit": 0, "total": 0, "rr_sum": 0.0},
            "image": {"hit": 0, "total": 0, "rr_sum": 0.0},
        }
        for k in ks
    }

    for case in cases:
        modality = case["modality"]
        res = run_case(case, top_k=40)
        rank = res["rank"] if res["hit"] else -1
        for k in ks:
            results[k][modality]["total"] += 1
            if 1 <= rank <= k:
                results[k][modality]["hit"] += 1
                results[k][modality]["rr_sum"] += 1.0 / rank

    print("\n" + "=" * 75)
    print("           RETRIEVAL RECALL (HIT@5, HIT@20, HIT@40) & MRR SUMMARY REPORT")
    print("           (Scope: 4 PDF documents in scripts/kg_index_pdfs.py)")
    print("=" * 75)
    print(
        f"{'K':<5} | {'MODALITY':<8} | {'HIT / TOTAL':<12} | {'HIT RATE':<10} | {'MRR':<8}"
    )
    print("-" * 75)
    for k in ks:
        k_res = results[k]
        total_hits = sum(s["hit"] for s in k_res.values())
        total_cases = sum(s["total"] for s in k_res.values())
        total_rr = sum(s["rr_sum"] for s in k_res.values())
        for modality, stats in k_res.items():
            hit = stats["hit"]
            tot = stats["total"]
            pct = (hit / tot * 100) if tot > 0 else 0.0
            mrr = (stats["rr_sum"] / tot) if tot > 0 else 0.0
            print(
                f"@{k:<4} | {modality.upper():<8} | {hit}/{tot:<10} | {pct:6.1f}%    | {mrr:.4f}"
            )
        overall_pct = (total_hits / total_cases * 100) if total_cases > 0 else 0.0
        overall_mrr = (total_rr / total_cases) if total_cases > 0 else 0.0
        print(
            f"@{k:<4} | {'OVERALL':<8} | {total_hits}/{total_cases:<10} | {overall_pct:6.1f}%    | {overall_mrr:.4f}"
        )
        print("-" * 75)
    print("=" * 75 + "\n")

    # Assertions for Hit@5 baseline across 4 PDFs
    assert (
        results[5]["text"]["hit"] >= 8
    ), f"Text retrieval should hit at least 8/10 at top 5 (got {results[5]['text']['hit']}/10)"
    assert (
        results[5]["table"]["hit"] >= 8
    ), f"Table retrieval should hit at least 8/9 at top 5 (got {results[5]['table']['hit']}/9)"
    assert (
        results[5]["image"]["hit"] >= 7
    ), f"Image retrieval should hit at least 7/9 at top 5 (got {results[5]['image']['hit']}/9)"

    # Assertions for Hit@20 expansion
    assert (
        results[20]["table"]["hit"] >= 9
    ), f"Table retrieval should achieve 9/9 at top 20 (got {results[20]['table']['hit']}/9)"
    assert (
        results[20]["image"]["hit"] >= 9
    ), f"Image retrieval should achieve 9/9 at top 20 (got {results[20]['image']['hit']}/9)"
    assert (
        results[20]["text"]["hit"] >= 9
    ), f"Text retrieval should hit at least 9/10 at top 20 (got {results[20]['text']['hit']}/10)"

    # Assertions for Hit@40 expansion
    assert (
        results[40]["table"]["hit"] == 9
    ), f"Table retrieval should achieve 9/9 at top 40 (got {results[40]['table']['hit']}/9)"
    assert (
        results[40]["image"]["hit"] == 9
    ), f"Image retrieval should achieve 9/9 at top 40 (got {results[40]['image']['hit']}/9)"
    assert (
        results[40]["text"]["hit"] >= 9
    ), f"Text retrieval should achieve at least 9/10 at top 40 (got {results[40]['text']['hit']}/10)"

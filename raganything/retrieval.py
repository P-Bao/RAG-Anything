"""LightRAG-backed chunk retrieval shaped like the old vector API.

Drop-in ``retrieve_chunks`` for the KG branch: embeds the query the way
LightRAG does for queries (``embedding_func([query], context="query")``),
searches the chunk vector store, loads the full chunk records from
``text_chunks``, and optionally reranks with ``rerank_model_func``. Results
keep the OLD field names (``RetrievedDocV2``) so existing clients keep working.

LightRAG call signatures mirrored (lightrag 1.5.7, see ``.venv``):
- query embedding: ``await lg.embedding_func([query], context="query")`` -> ``[vec]``
- vector search:   ``await lg.chunks_vdb.query(query, top_k=n, query_embedding=vec)``
                   -> ``[{"id", "distance", "content", ...}]``
- full records:    ``await lg.text_chunks.get_by_ids(ids)`` -> ``[record | None]``
- rerank:          ``await rerank_func(query=..., documents=[text, ...], top_n=k)``
                   -> ``[{"index", "relevance_score"}, ...]``

Optional retrieval switches (all default to the plain vector+rerank path):
- ``QUERY_REWRITE=1`` / request ``rewrite``: LLM rewrite of the query (see
  ``query_rewrite``); both queries are vector-searched and merged, rerank
  uses the rewritten one. ``QUERY_REWRITE_TIMEOUT_S`` (default 4) bounds it.
- ``RERANK_FUSION=rrf`` (+ ``RERANK_RRF_K``, default 60): order by reciprocal
  rank fusion of vector and rerank ranks; ``score`` stays the rerank score and
  ``fusion_score`` carries the fused value.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from typing import Any

from raganything.caption_utils import clean_image_caption

logger = logging.getLogger(__name__)

# Stored chunk keys echoed back to the client only when the record carries them.
# ``asset_key`` comes from the ingest-time backfill (images/tables); the API
# layer resolves it to a presigned ``artifact_url`` before responding.
_PASSTHROUGH_KEYS = ("page", "modality", "caption", "table_body", "artifact_url", "asset_key")

# Chunks shorter than this are ingest-era junk (fixed-window tail chunks like
# ":" / "sẻ:" that slipped into the DB before the chunker filter). They never
# reach rerank or the client. Chunk text is multilingual, so chars — not
# tokens — are the cheap proxy here.
MIN_CHUNK_CHARS = 20


def _rerank_min_score() -> float:
    """Optional floor on BGE relevance; 0 keeps every ranked result."""
    raw = os.environ.get("RERANK_MIN_SCORE")
    if not raw:
        return 0.0
    try:
        return float(raw)
    except ValueError:
        logger.warning("RERANK_MIN_SCORE=%r is not a float; ignoring", raw)
        return 0.0


def _as_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _normalise_records(ids: list[str], records: Any) -> dict[str, dict]:
    """Normalise ``text_chunks.get_by_ids`` output to a dict keyed by chunk id.

    Handles the shapes the KV backends return: a list of dicts (or ``None``
    for misses), a bare dict, or a list of ``(id, record)`` tuples.
    """
    by_id: dict[str, dict] = {}
    if isinstance(records, dict):
        for key, value in records.items():
            if isinstance(value, dict):
                by_id[key] = value
        return by_id
    for index, value in enumerate(records or []):
        if isinstance(value, dict):
            chunk_id = value.get("_id") or value.get("id")
            if not chunk_id and index < len(ids):
                chunk_id = ids[index]
            if chunk_id:
                by_id[chunk_id] = value
        elif (
            isinstance(value, (list, tuple))
            and len(value) == 2
            and isinstance(value[1], dict)
        ):
            by_id[value[0]] = value[1]
    return by_id


def _rerank_scores(ranked: Any, count: int) -> list[tuple[int, float]]:
    """Validate LightRAG-format rerank output -> ``[(index, score)]`` desc."""
    scored: list[tuple[int, float]] = []
    for item in ranked or []:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            continue
        if not 0 <= index < count:
            continue
        score = _as_float(item.get("relevance_score"))
        if score is None:
            continue
        scored.append((index, score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


def _bounded_env_int(name: str, default: int) -> int:
    """Read a bounded positive integer; bad values stay visible in logs."""
    raw = os.environ.get(name)
    try:
        value = int(raw) if raw else default
    except ValueError:
        logger.warning("%s=%r is not an integer; using %s", name, raw, default)
        value = default
    clamped = min(max(value, 1), 200)
    if value != clamped:
        logger.warning("%s=%s outside 1..200; using %s", name, value, clamped)
    return clamped


# Rerank service accepts at most 100 documents per request.
MAX_MERGED_POOL = 100


def _env_flag(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in {"1", "true", "yes"}


def _rewrite_timeout_s() -> float:
    raw = os.environ.get("QUERY_REWRITE_TIMEOUT_S")
    try:
        value = float(raw) if raw else 4.0
    except ValueError:
        logger.warning("QUERY_REWRITE_TIMEOUT_S=%r is not a float; using 4", raw)
        return 4.0
    return value if value > 0 else 4.0


def _rrf_enabled() -> bool:
    return (os.environ.get("RERANK_FUSION") or "rerank").strip().lower() == "rrf"


def _rrf_k() -> int:
    raw = os.environ.get("RERANK_RRF_K")
    try:
        value = int(raw) if raw else 60
    except ValueError:
        logger.warning("RERANK_RRF_K=%r is not an integer; using 60", raw)
        return 60
    return value if value > 0 else 60


def _candidate_count() -> int:
    """Vector candidates fetched before reranking; rerank owns the final cut."""
    return _bounded_env_int("RETRIEVAL_CANDIDATES", 20)


def _fallback_top_k() -> int:
    """Final count only for no-rerank and rerank-failure paths."""
    return _bounded_env_int("RERANK_TOP_K", 5)


def _rewrite_meta(info: dict | None, queries: int) -> dict:
    used = bool(info and info.get("used") and queries > 1)
    return {
        "rewritten_query": info.get("rewritten") if used else None,
        "rewrite_used": used,
        "rewrite_ms": int(info.get("ms") or 0) if info else 0,
        "rewrite_reason": info.get("reason") if info else None,
        "queries": queries,
    }


async def _vector_search(lg: Any, query: str, candidate_count: int) -> list[dict]:
    query_embedding = None
    embedding_func = getattr(lg, "embedding_func", None)
    if embedding_func is not None:
        embeddings = await embedding_func([query], context="query")
        query_embedding = embeddings[0]
    return await lg.chunks_vdb.query(
        query, top_k=candidate_count, query_embedding=query_embedding
    )


def _merge_results(result_sets: list[list[dict]]) -> list[dict]:
    """Merge per-query hits by chunk id, keeping each chunk's best (smallest)
    vector rank; order by that rank (earlier query wins ties), cap the pool."""
    best: dict[str, tuple[int, int, dict]] = {}
    for query_index, results in enumerate(result_sets):
        for rank, result in enumerate(results or []):
            chunk_id = result.get("id")
            if chunk_id and (chunk_id not in best or rank < best[chunk_id][0]):
                best[chunk_id] = (rank, query_index, result)
    ordered = sorted(best.values(), key=lambda item: (item[0], item[1]))
    return [item[2] for item in ordered[:MAX_MERGED_POOL]]


async def retrieve_chunks(
    rag: Any,
    query: str,
    *,
    top_k: int | None = None,
    candidate_count: int | None = None,
    history: list[dict] | None = None,
    rewrite: bool | None = None,
    rewriter: Any = None,
) -> tuple[list[dict], dict]:
    """Retrieve chunks from ``rag.lightrag`` shaped like ``RetrievedDocV2``.

    Returns ``(documents, meta)``. Raises ``RuntimeError`` on any storage
    failure (the API maps it to 503); successful rerank output is returned
    uncut. Rerank failure or disabled rerank falls back to vector order and
    cuts it with ``RERANK_TOP_K``.

    ``rewrite`` (None -> env ``QUERY_REWRITE``) enables the LLM query rewrite
    using ``history`` (``[{"role", "content"}]``); ``rewriter`` is an async
    ``(query, history, *, timeout_s) -> {"rewritten", "used", "reason", "ms"}``
    (default: ``query_rewrite.default_rewriter``). ``RERANK_FUSION=rrf``
    switches the final order to reciprocal rank fusion.
    """
    start = time.monotonic()

    if candidate_count is None:
        candidate_count = _candidate_count()

    if not query or not query.strip():
        return [], {
            "latency_ms": int((time.monotonic() - start) * 1000),
            "candidate_count": 0,
            "returned": 0,
            "reranked": False,
            "fusion": "vector",
            **_rewrite_meta(None, 1),
        }

    lg = getattr(rag, "lightrag", None)
    if lg is None:
        raise RuntimeError("RAG instance is not initialised (no lightrag)")

    rewrite_info: dict | None = None
    rerank_query = query
    queries = [query]
    if rewrite if rewrite is not None else _env_flag("QUERY_REWRITE"):
        try:
            if rewriter is None:
                from raganything.query_rewrite import default_rewriter as rewriter
            rewrite_info = await rewriter(
                query, history, timeout_s=_rewrite_timeout_s()
            )
        except Exception as exc:  # rewrite must never break retrieval
            logger.warning("query rewrite failed: %s", exc)
            rewrite_info = {
                "rewritten": query,
                "used": False,
                "reason": f"error:{type(exc).__name__}",
                "ms": 0,
            }
        rewritten = (rewrite_info or {}).get("rewritten")
        if rewrite_info.get("used") and rewritten and rewritten != query:
            rerank_query = rewritten
            queries = [query, rewritten]

    def _meta(returned: int, candidate_count: int, fusion: str, reranked: bool) -> dict:
        return {
            "latency_ms": int((time.monotonic() - start) * 1000),
            "returned": returned,
            "candidate_count": candidate_count,
            "reranked": reranked,
            "fusion": fusion,
            **_rewrite_meta(rewrite_info, len(queries)),
        }

    rerank_func = getattr(lg, "rerank_model_func", None)
    try:
        if len(queries) == 1:
            results = await _vector_search(lg, query, candidate_count)
        else:
            result_sets = await asyncio.gather(
                *(_vector_search(lg, q, candidate_count) for q in queries)
            )
            results = _merge_results(list(result_sets))
    except Exception as exc:
        raise RuntimeError(f"chunk retrieval failed: {exc}") from exc

    if not results:
        return [], _meta(0, 0, "vector+rerank" if rerank_func is not None else "vector", False)

    ids = [r["id"] for r in results if r.get("id")]
    sims = {r["id"]: _as_float(r.get("distance")) for r in results if r.get("id")}

    try:
        records = await lg.text_chunks.get_by_ids(ids)
    except Exception as exc:
        raise RuntimeError(f"chunk fetch failed: {exc}") from exc

    by_id = _normalise_records(ids, records)
    pool: list[tuple[str, dict, float | None, float | None]] = []
    for chunk_id in ids:
        record = by_id.get(chunk_id)
        if not record:
            continue
        if record.get("modality") == "image":
            clean_cap = clean_image_caption(
                record.get("caption"), record.get("content")
            )
            if len(clean_cap) < MIN_CHUNK_CHARS:
                if int(record.get("chunk_order_index") or 0) >= 10000:
                    continue
                # Legacy mixed chunk without a valid image caption: treat as
                # plain text only and do not attach image metadata/asset_key.
                sanitized = {
                    k: v
                    for k, v in record.items()
                    if k not in ("modality", "asset_key", "artifact_url", "caption")
                }
                if len(sanitized.get("content") or "") >= MIN_CHUNK_CHARS:
                    pool.append((chunk_id, sanitized, sims.get(chunk_id), None))
                continue
            record = {**record, "content": clean_cap, "caption": clean_cap}
        if len(record.get("content") or "") >= MIN_CHUNK_CHARS:
            pool.append((chunk_id, record, sims.get(chunk_id), None))

    reranked = False
    fused = False
    if rerank_func is not None and pool:
        texts = [entry[1].get("content", "") for entry in pool]
        min_score = _rerank_min_score()
        try:
            ranked = await rerank_func(query=rerank_query, documents=texts, top_n=None)
            reranked = True
            scored = _rerank_scores(ranked, len(pool))
            if min_score:
                scored = [pair for pair in scored if pair[1] >= min_score]
            if scored and _rrf_enabled():
                # vec rank = position in the pool sent to rerank (1-based);
                # ``score`` stays the rerank score, ``fusion_score`` orders.
                k = _rrf_k()
                fused = True
                entries = [
                    (
                        pool[index][0],
                        pool[index][1],
                        score,
                        1.0 / (k + index + 1) + 1.0 / (k + rank),
                    )
                    for rank, (index, score) in enumerate(scored, start=1)
                ]
                pool = sorted(entries, key=lambda entry: entry[3], reverse=True)
            elif scored:
                pool = [
                    (pool[index][0], pool[index][1], score, None)
                    for index, score in scored
                ]
            else:
                pool = []
        except Exception as exc:
            logger.warning("rerank failed, keeping vector order: %s", exc)
            reranked = False
            pool = pool[:_fallback_top_k()]
    else:
        pool = pool[:_fallback_top_k()]

    documents = []
    for chunk_id, record, score, fusion_score in pool:
        source_path = record.get("source_path") or record.get("file_path")
        doc_id = record.get("full_doc_id") or record.get("doc_id")
        document: dict[str, Any] = {
            "text": record.get("content", ""),
            "score": score,
            "metadata": {
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "source_path": source_path,
                "file_path": record.get("file_path"),
            },
            "reference_id": chunk_id,
            "doc": {
                "document_id": doc_id,
                "chunk_id": chunk_id,
                "source_path": source_path,
            },
        }
        if fused:
            document["fusion_score"] = fusion_score
        for key in _PASSTHROUGH_KEYS:
            if key in record:
                document[key] = record[key]
        documents.append(document)

    if top_k is not None:
        documents = documents[: max(1, int(top_k))]

    return documents, _meta(
        len(documents),
        len(ids),
        ("vector+rerank+rrf" if fused else "vector+rerank")
        if rerank_func is not None
        else "vector",
        reranked,
    )

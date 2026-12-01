"""retrieve_chunks: query rewrite (multi-query merge) and RRF fusion."""

from __future__ import annotations

import asyncio

import pytest

from raganything.retrieval import retrieve_chunks


class FakeVDB:
    """Returns a fixed hit list per query string."""

    def __init__(self, by_query):
        self.by_query = by_query
        self.calls = []

    async def query(self, query, top_k, query_embedding=None):
        self.calls.append({"query": query, "top_k": top_k})
        return self.by_query[query]


class FakeKV:
    async def get_by_ids(self, ids):
        return [
            {"content": f"chunk text for {chunk_id} long enough", "full_doc_id": "d"}
            for chunk_id in ids
        ]


class FakeLightRAG:
    def __init__(self, by_query, rerank=None):
        self.chunks_vdb = FakeVDB(by_query)
        self.text_chunks = FakeKV()
        self.rerank_model_func = rerank

        async def embed(texts, context="document", **kwargs):
            return [[0.1] for _ in texts]

        self.embedding_func = embed


class FakeRAG:
    def __init__(self, lightrag):
        self.lightrag = lightrag


def _hits(*ids):
    return [{"id": i, "distance": 1.0 - n * 0.01} for n, i in enumerate(ids)]


def _rerank_by_text_order(order, calls=None):
    """Rerank stub: ``order`` lists chunk ids best-first (by document text)."""

    async def rerank(query, documents, top_n=None, **kwargs):
        if calls is not None:
            calls.append({"query": query, "documents": list(documents)})
        ranked = []
        for position, chunk_id in enumerate(order):
            for index, text in enumerate(documents):
                if f"for {chunk_id} " in text:
                    ranked.append(
                        {"index": index, "relevance_score": 1.0 - position * 0.1}
                    )
        return ranked

    return rerank


def _rewriter(rewritten, used=True, reason="ok", calls=None):
    async def rewriter(query, history, *, timeout_s):
        if calls is not None:
            calls.append({"query": query, "history": history, "timeout_s": timeout_s})
        return {"rewritten": rewritten, "used": used, "reason": reason, "ms": 12}

    return rewriter


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("QUERY_REWRITE", "QUERY_REWRITE_TIMEOUT_S", "RERANK_FUSION", "RERANK_RRF_K"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RETRIEVAL_CANDIDATES", "20")


def _run(lg, query="hoi", **kwargs):
    return asyncio.run(retrieve_chunks(FakeRAG(lg), query, **kwargs))


def test_rewrite_merges_both_queries_best_rank_and_reranks_rewritten():
    lg = FakeLightRAG(
        {
            "hoi": _hits("a", "b", "c"),
            "Hỏi?": _hits("c", "d", "a"),
        },
        rerank=None,
    )
    rerank_calls = []
    lg.rerank_model_func = _rerank_by_text_order(["d", "c", "b", "a"], rerank_calls)
    rw_calls = []
    docs, meta = _run(
        lg,
        history=[{"role": "user", "content": "trước"}],
        rewrite=True,
        rewriter=_rewriter("Hỏi?", calls=rw_calls),
    )

    # best ranks: c=0 (from rewrite), a=0, d=1, b=1 -> a,c,b,d; ties favour the original query
    assert rerank_calls[0]["query"] == "Hỏi?"
    assert [t.split()[3] for t in rerank_calls[0]["documents"]] == ["a", "c", "b", "d"]
    assert [d["reference_id"] for d in docs] == ["d", "c", "b", "a"]
    assert [c["query"] for c in lg.chunks_vdb.calls] == ["hoi", "Hỏi?"]
    assert rw_calls[0]["history"] == [{"role": "user", "content": "trước"}]
    assert rw_calls[0]["timeout_s"] == 4.0
    assert meta["rewritten_query"] == "Hỏi?"
    assert meta["rewrite_used"] is True
    assert meta["rewrite_ms"] == 12
    assert meta["rewrite_reason"] == "ok"
    assert meta["queries"] == 2
    assert meta["candidate_count"] == 4
    assert meta["fusion"] == "vector+rerank"


def test_merged_pool_is_capped_at_100():
    first = _hits(*[f"a{i}" for i in range(80)])
    second = _hits(*[f"b{i}" for i in range(80)])
    lg = FakeLightRAG({"hoi": first, "Hỏi?": second})
    calls = []
    lg.rerank_model_func = _rerank_by_text_order([], calls)
    _, meta = _run(lg, rewrite=True, rewriter=_rewriter("Hỏi?"))

    assert len(calls[0]["documents"]) == 100
    assert meta["candidate_count"] == 100


def test_rewrite_not_used_keeps_single_query_path():
    lg = FakeLightRAG({"hoi": _hits("a", "b")})
    lg.rerank_model_func = _rerank_by_text_order(["b", "a"])
    docs, meta = _run(
        lg, rewrite=True, rewriter=_rewriter("hoi", used=False, reason="timeout")
    )

    assert len(lg.chunks_vdb.calls) == 1
    assert meta["queries"] == 1
    assert meta["rewrite_used"] is False
    assert meta["rewritten_query"] is None
    assert meta["rewrite_reason"] == "timeout"
    assert [d["reference_id"] for d in docs] == ["b", "a"]


def test_rewriter_exception_does_not_break_retrieval():
    async def boom(query, history, *, timeout_s):
        raise RuntimeError("x")

    lg = FakeLightRAG({"hoi": _hits("a")})
    docs, meta = _run(lg, rewrite=True, rewriter=boom)
    assert len(docs) == 1 and meta["rewrite_used"] is False


@pytest.mark.parametrize("flag", [None, False])
def test_rewrite_off_never_calls_rewriter(flag):
    calls = []
    lg = FakeLightRAG({"hoi": _hits("a")})
    _, meta = _run(lg, rewrite=flag, rewriter=_rewriter("Hỏi?", calls=calls))
    assert calls == []
    assert meta["rewrite_used"] is False and meta["rewrite_ms"] == 0
    assert meta["rewritten_query"] is None and meta["queries"] == 1


def test_env_enables_rewrite_and_request_flag_overrides(monkeypatch):
    monkeypatch.setenv("QUERY_REWRITE", "true")
    monkeypatch.setenv("QUERY_REWRITE_TIMEOUT_S", "2.5")
    calls = []
    lg = FakeLightRAG({"hoi": _hits("a")})
    _run(lg, rewriter=_rewriter("hoi", used=False, calls=calls))
    assert len(calls) == 1 and calls[0]["timeout_s"] == 2.5

    calls.clear()
    _run(lg, rewrite=False, rewriter=_rewriter("x", calls=calls))
    assert calls == []


def _rrf_lg():
    # vector order a,b,c ; rerank order c,a,b
    lg = FakeLightRAG({"hoi": _hits("a", "b", "c")})
    lg.rerank_model_func = _rerank_by_text_order(["c", "a", "b"])
    return lg


def test_rrf_orders_by_fused_rank_but_keeps_rerank_score(monkeypatch):
    monkeypatch.setenv("RERANK_FUSION", "rrf")
    docs, meta = _run(_rrf_lg())

    k = 60
    expected = {
        "a": 1 / (k + 1) + 1 / (k + 2),
        "b": 1 / (k + 2) + 1 / (k + 3),
        "c": 1 / (k + 3) + 1 / (k + 1),
    }
    # a (1,2) > c (3,1) > b (2,3)
    assert [d["reference_id"] for d in docs] == ["a", "c", "b"]
    for doc in docs:
        assert doc["fusion_score"] == pytest.approx(expected[doc["reference_id"]])
    assert {d["reference_id"]: d["score"] for d in docs} == pytest.approx(
        {"c": 1.0, "a": 0.9, "b": 0.8}
    )
    assert meta["fusion"] == "vector+rerank+rrf"


def test_rrf_k_env_is_used(monkeypatch):
    monkeypatch.setenv("RERANK_FUSION", "rrf")
    monkeypatch.setenv("RERANK_RRF_K", "1")
    docs, _ = _run(_rrf_lg())
    by_id = {d["reference_id"]: d["fusion_score"] for d in docs}
    assert by_id["a"] == pytest.approx(1 / 2 + 1 / 3)


def test_default_fusion_is_rerank_order_without_fusion_score():
    docs, meta = _run(_rrf_lg())
    assert [d["reference_id"] for d in docs] == ["c", "a", "b"]
    assert all("fusion_score" not in d for d in docs)
    assert meta["fusion"] == "vector+rerank"


def test_rrf_with_failed_rerank_keeps_vector_fallback(monkeypatch):
    monkeypatch.setenv("RERANK_FUSION", "rrf")
    monkeypatch.setenv("RERANK_TOP_K", "2")

    async def broken(query, documents, top_n=None, **kwargs):
        raise RuntimeError("rerank down")

    lg = FakeLightRAG({"hoi": _hits("a", "b", "c")}, rerank=broken)
    docs, meta = _run(lg)
    assert [d["reference_id"] for d in docs] == ["a", "b"]
    assert all("fusion_score" not in d for d in docs)
    assert meta["reranked"] is False and meta["fusion"] == "vector+rerank"

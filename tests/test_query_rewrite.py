"""Tests for raganything.query_rewrite (guardrails, follow-up, provider)."""

import asyncio

import pytest

from raganything import query_rewrite as qr


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    qr.clear_cache()
    monkeypatch.setattr(qr, "_default_llm", None)
    yield
    qr.clear_cache()


def _run(coro):
    return asyncio.run(coro)


def test_followup_uses_original_prompt_and_query():
    seen = {}

    async def llm(prompt, *, system_prompt, **_kw):
        seen["prompt"], seen["system"] = prompt, system_prompt
        return '{"rewritten": "Ngành AI kỳ đầu tiên học những môn gì và tổng cộng bao nhiêu tín chỉ?"}'

    history = [
        {"role": "user", "content": "ngành xe bay không người lái kỳ đầu học môn gì"},
        {"role": "assistant", "content": "Ngành Công nghệ UAV có 158 tín chỉ."},
    ]
    res = _run(qr.rewrite_query(llm, "còn bên AI thì kỳ đầu cũng vậy hả", history, timeout_s=2.0))
    assert res["used"] is True and res["reason"] == "ok"
    assert seen["system"] == qr.SYSTEM_PROMPT
    assert "CÂU HỎI HIỆN TẠI: còn bên AI thì kỳ đầu cũng vậy hả" in seen["prompt"]


def test_timeout_still_returns_original_query():
    async def slow(prompt, **_kw):
        await asyncio.sleep(1)
        return "{}"

    res = _run(qr.rewrite_query(slow, "hoc phi ktx", [], timeout_s=0.05))
    assert res["used"] is False and res["rewritten"] == "hoc phi ktx"


def test_build_rewrite_llm_uses_rewrite_env_when_set(monkeypatch):
    monkeypatch.setenv("REWRITE_LLM_BASE_URL", "https://example.test/v1/")
    monkeypatch.setenv("REWRITE_LLM_MODEL", "gemini-test")
    monkeypatch.setenv("REWRITE_LLM_API_KEY", "k")
    llm = qr.build_rewrite_llm()
    assert callable(llm)
    assert qr.build_rewrite_llm() is llm  # cached

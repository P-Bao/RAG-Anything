"""raganything.query_rewrite: prompt contract, guardrails, fallback, cache."""

from __future__ import annotations

import asyncio
import json

import pytest

from raganything import query_rewrite
from raganything.query_rewrite import rewrite_query


@pytest.fixture(autouse=True)
def _fresh_cache():
    query_rewrite.clear_cache()
    yield
    query_rewrite.clear_cache()


class StubLLM:
    def __init__(self, reply=None, error=None, delay=0.0):
        self.reply = reply
        self.error = error
        self.delay = delay
        self.calls = []

    async def __call__(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.reply


def _json(text):
    return json.dumps({"rewritten": text}, ensure_ascii=False)


def _run(llm, query, history=None, **kwargs):
    kwargs.setdefault("timeout_s", 1.0)
    return asyncio.run(rewrite_query(llm, query, history, **kwargs))


def test_happy_path_uses_history_and_deterministic_call():
    llm = StubLLM(_json("Điều kiện tốt nghiệp của sinh viên ngành CNTT là gì?"))
    history = [
        {"role": "user", "content": "học phí cntt"},
        {"role": "assistant", "content": "x" * 1000},
    ]
    out = _run(llm, "con dieu kien tot nghiep", history)

    assert out["used"] is True
    assert out["reason"] == "ok"
    assert out["rewritten"].startswith("Điều kiện tốt nghiệp")
    assert isinstance(out["ms"], int)
    call = llm.calls[0]
    assert call["temperature"] == 0.0 and call["thinking"] is False
    assert "CVHT=cố vấn học tập" in call["system_prompt"]
    assert "con dieu kien tot nghiep" in call["prompt"]
    assert "x" * 400 in call["prompt"] and "x" * 401 not in call["prompt"]


def test_history_limited_to_max_turns():
    llm = StubLLM(_json("câu hỏi"))
    history = []
    for i in range(5):
        history += [
            {"role": "user", "content": f"hỏi{i}"},
            {"role": "assistant", "content": f"đáp{i}"},
        ]
    _run(llm, "câu hỏi", history, max_turns=2)
    prompt = llm.calls[0]["prompt"]
    assert "hỏi3" in prompt and "hỏi4" in prompt
    assert "hỏi2" not in prompt


def test_lenient_parsing_fenced_and_plain_line():
    fenced = StubLLM("```json\n" + _json("Học phí là bao nhiêu?") + "\n```")
    assert _run(fenced, "hoc phi")["rewritten"] == "Học phí là bao nhiêu?"
    query_rewrite.clear_cache()
    plain = StubLLM("Học phí là bao nhiêu?\nGiải thích thêm")
    assert _run(plain, "hoc phi")["rewritten"] == "Học phí là bao nhiêu?"


@pytest.mark.parametrize(
    "query,reply,reason",
    [
        ("môn INT13146 mấy tín chỉ", "Môn học này mấy tín chỉ?", "dropped_token"),
        ("môn INT13146 mấy tín chỉ", "Môn INT1314 mấy tín chỉ?", "dropped_token"),
        ("liên hệ a.b@ptit.edu.vn", "Liên hệ thầy cô qua email?", "dropped_token"),
        ("gọi 0912 345 678 được ko", "Gọi số điện thoại được không?", "dropped_token"),
        ("học phí 2024", "Học phí năm nay?", "dropped_token"),
        ("học phí 22-23", "Học phí năm nay?", "dropped_token"),
        ("học phí 2024", "Học phí hai nghìn không trăm hai mươi bốn?", "dropped_token"),
        ("môn INT13146 mấy tc", "Môn mười ba nghìn một trăm bốn mươi sáu?", "dropped_token"),
        ("gọi 0912 345 678", "Gọi số không chín một hai?", "dropped_token"),
        ("hoc phi", "x" * 300, "too_long"),
        ("hoc phi", _json(""), "empty_rewrite"),
        ("hoc phi", "", "empty_rewrite"),
    ],
)
def test_guardrails_fall_back_to_original(query, reply, reason):
    raw = _json(reply) if reason == "dropped_token" else reply
    out = _run(StubLLM(raw), query)
    assert out["used"] is False
    assert out["rewritten"] == query
    assert out["reason"] == reason


@pytest.mark.parametrize(
    "query,rewritten",
    [
        ("môn INT13146 mấy tc", "Môn INT13146 có mấy tín chỉ?"),
        ("gọi 0912.345.678", "Gọi số 0912345678 được không?"),
        ("mail A.B@PTIT.edu.vn", "Email a.b@ptit.edu.vn là của ai?"),
        ("ĐKMH HK1", "Đăng ký môn học học kỳ 1 như thế nào?"),
        ("học thường thì 1 kỳ lấy bao nhiêu tc", "Học thường thì một kỳ lấy bao nhiêu tín chỉ?"),
        ("hk2 có thi lại không", "Học kỳ hai có thi lại không?"),
        ("kỳ 2 22-23 thi hôm nào", "Kỳ hai năm học 2022-2023 thi hôm nào?"),
        ("gọi 0912-345-678", "Gọi số 0912345678?"),
    ],
)
def test_guardrails_accept_preserved_tokens(query, rewritten):
    out = _run(StubLLM(_json(rewritten)), query)
    assert out["used"] is True and out["rewritten"] == rewritten


def test_timeout_and_exception_fall_back_without_raising():
    slow = _run(StubLLM(_json("câu hỏi"), delay=0.5), "cau hoi", timeout_s=0.05)
    assert (slow["used"], slow["reason"], slow["rewritten"]) == (False, "timeout", "cau hoi")

    boom = _run(StubLLM(error=RuntimeError("down")), "cau hoi")
    assert boom["used"] is False and boom["reason"].startswith("error:")
    assert boom["rewritten"] == "cau hoi"


def test_errors_are_not_cached_but_successes_are():
    llm = StubLLM(error=RuntimeError("down"))
    _run(llm, "cau hoi")
    _run(llm, "cau hoi")
    assert len(llm.calls) == 2

    ok = StubLLM(_json("Câu hỏi?"))
    first = _run(ok, "cau hoi 2")
    second = _run(ok, "cau hoi 2")
    assert len(ok.calls) == 1
    assert second["rewritten"] == first["rewritten"] and second["ms"] == 0
    # different history -> different key
    _run(ok, "cau hoi 2", [{"role": "user", "content": "trước đó"}])
    assert len(ok.calls) == 2


def test_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(query_rewrite, "CACHE_SIZE", 3)
    llm = StubLLM(_json("câu hỏi"))
    for i in range(5):
        _run(llm, f"q{i}")
    assert len(query_rewrite._cache) == 3


def test_empty_query_never_calls_llm():
    llm = StubLLM(_json("x"))
    out = _run(llm, "  ")
    assert out["used"] is False and llm.calls == []

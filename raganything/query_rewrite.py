"""LLM query rewrite for retrieval (context resolution, diacritics, glossary).

Short, slangy, diacritic-less or follow-up user questions embed badly. This
module asks the Qwen binding for ONE standalone, diacritic-restored question
and falls back to the original query whenever the result is doubtful. It never
raises: every failure comes back as ``used=False`` with a ``reason``.

Usage (see ``raganything.retrieval.retrieve_chunks``)::

    QUERY_REWRITE=1                # env switch; request field ``rewrite`` wins
    QUERY_REWRITE_TIMEOUT_S=4      # per-call budget, then fall back
    # POST /v2/rag/ {"query": "...", "history": [{"role", "content"}], "rewrite": true}

``rewrite_query`` takes any async callable shaped like ``llm_model_func`` so
tests inject a stub; production builds one with :func:`build_rewrite_llm`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from collections import OrderedDict
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

# Answers in history only disambiguate the follow-up; a long one just burns
# prompt tokens (and the 4s budget).
HISTORY_CHARS = 400
CACHE_SIZE = 256
# Rewrites are one sentence; allow some growth for expanded abbreviations.
MAX_GROWTH_FACTOR = 3
MAX_GROWTH_EXTRA = 80
REWRITE_MAX_TOKENS = 200

SYSTEM_PROMPT = """Bạn là bộ viết lại câu hỏi cho hệ thống tra cứu tài liệu của trường đại học.
Nhiệm vụ: viết lại CÂU HỎI HIỆN TẠI thành MỘT câu hỏi tiếng Việt đầy đủ, độc lập, để dùng cho tìm kiếm.

Quy tắc:
1. Nếu câu hỏi phụ thuộc ngữ cảnh ("còn...", "cái đó...", "vậy thì...", "thế còn..."), hãy viết lại thành câu hỏi độc lập, dùng LỊCH SỬ hội thoại để bổ sung chủ đề bị thiếu.
2. Khôi phục dấu tiếng Việt đầy đủ và sửa lỗi chính tả rõ ràng.
3. Mở rộng viết tắt/tiếng lóng CHỈ theo bảng thuật ngữ sau, các từ viết tắt khác không có trong bảng thì GIỮ NGUYÊN, không đoán:
CVHT=cố vấn học tập, HK=học kỳ, TC=tín chỉ, CTĐT=chương trình đào tạo, KTX=ký túc xá, TKB=thời khoá biểu, ĐKMH=đăng ký môn học, QLĐT=quản lý đào tạo, ThS=thạc sĩ, TS=tiến sĩ, SV=sinh viên, GV=giảng viên, BM=bộ môn.
4. KHÔNG trả lời câu hỏi, KHÔNG thêm thông tin/sự kiện mới. Giữ nguyên mọi con số, mã (ví dụ INT13146), email, số điện thoại và tên riêng.
5. Chỉ xuất một câu hỏi duy nhất.

Chỉ trả về JSON đúng dạng: {"rewritten": "<câu hỏi đã viết lại>"} và không viết gì khác."""

LlmFunc = Callable[..., Awaitable[str]]

_cache: OrderedDict[tuple[str, str], dict] = OrderedDict()
_default_llm: LlmFunc | None = None


def _build_openai_rewrite_llm(base_url: str, model: str, api_key: str) -> LlmFunc:
    """OpenAI-compatible rewrite LLM (e.g. Gemini gateway), shaped like ``llm_model_func``."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=base_url or None, api_key=api_key or "EMPTY")

    async def call_llm(
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        thinking: bool = False,
        **_: Any,
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt or SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        try:
            stream = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=REWRITE_MAX_TOKENS,
                stream=True,
                extra_body={"thinking": False},
            )
        except Exception as exc:
            # Some OpenAI-compatible gateways reject extra_body fields.
            if "400" in str(exc) or "thinking" in str(exc).lower() or "extra" in str(exc).lower():
                stream = await client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=REWRITE_MAX_TOKENS,
                    stream=True,
                )
            else:
                raise
        parts: list[str] = []
        async for chunk in stream:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    parts.append(delta.content)
        return "".join(parts).strip()

    return call_llm


def build_rewrite_llm() -> LlmFunc:
    """``llm_model_func`` for rewriting: short output, built once (lazy).

    ``REWRITE_LLM_BASE_URL``/``REWRITE_LLM_MODEL``/``REWRITE_LLM_API_KEY`` select
    a dedicated OpenAI-compatible provider; otherwise Qwen (``QWEN_LLM_*``).
    """
    global _default_llm
    if _default_llm is None:
        base_url = os.getenv("REWRITE_LLM_BASE_URL", "").strip()
        model = os.getenv("REWRITE_LLM_MODEL", "").strip()
        if base_url or model:
            _default_llm = _build_openai_rewrite_llm(
                base_url, model, os.getenv("REWRITE_LLM_API_KEY", "").strip()
            )
        else:
            from raganything.llm_binding import build_llm_model_func

            _default_llm = build_llm_model_func(
                temperature=0.0, max_tokens=REWRITE_MAX_TOKENS
            )
    return _default_llm


def _clip(text: Any) -> str:
    return " ".join(str(text or "").split())[:HISTORY_CHARS]


def _recent_history(history: list[dict] | None, max_turns: int) -> list[tuple[str, str]]:
    """Last ``max_turns`` turns (user+assistant pairs) as ``(role, text)``."""
    items = [
        ("user" if (m.get("role") or "user").lower() == "user" else "assistant", _clip(m.get("content")))
        for m in (history or [])
        if isinstance(m, dict) and (m.get("content") or "").strip()
    ]
    return items[-max(max_turns, 0) * 2 :] if max_turns > 0 else []


def _build_prompt(query: str, turns: list[tuple[str, str]]) -> str:
    if turns:
        lines = [
            f"{'Người dùng' if role == 'user' else 'Trợ lý'}: {text}"
            for role, text in turns
        ]
        history_block = "\n".join(lines)
    else:
        history_block = "(không có)"
    return (
        f"LỊCH SỬ hội thoại:\n{history_block}\n\n"
        f"CÂU HỎI HIỆN TẠI: {query}\n\n"
        'Trả về JSON: {"rewritten": "..."}'
    )


def _parse_rewritten(raw: str) -> str:
    """Lenient parse: JSON (maybe fenced / surrounded by prose), else first line."""
    text = (raw or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    candidates = [text]
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict):
            value = data.get("rewritten")
            return value.strip() if isinstance(value, str) else ""
        if isinstance(data, str):
            return data.strip()
    first = text.splitlines()[0] if text else ""
    return first.strip().strip("\"'`").strip()


_SEP_RE = re.compile(r"[\s.,\-_]")
# "1 kỳ" may legitimately come back as "một kỳ": a short count may be spelled
# out. Codes, phones and years are never accepted this way (see _spelled_out).
_NUMBER_WORDS = {
    "0": "không", "1": "một", "2": "hai", "3": "ba", "4": "bốn", "5": "năm",
    "6": "sáu", "7": "bảy", "8": "tám", "9": "chín", "10": "mười",
}
_SHORT_COUNT_RE = re.compile(r"^(?:[^\W\d_]{1,3})?\d{1,2}$")
_EDGE_PUNCT = ".,;:!?()[]{}\"'“”‘’<>"


def _spelled_out(run: str, token: str, folded_rewrite: str) -> bool:
    """True when a short count in ``token`` appears as a Vietnamese number word."""
    word = _NUMBER_WORDS.get(run)
    if word is None or not _SHORT_COUNT_RE.match(token):
        return False
    return re.search(rf"(?<!\w){word}(?!\w)", folded_rewrite) is not None


def _missing_tokens(original: str, rewritten: str) -> list[str]:
    """Digit/code/email tokens of ``original`` that the rewrite dropped.

    Emails must survive verbatim (case-insensitive). Other digit-bearing
    tokens (numbers, phones, codes like INT13146, abbreviations like HK1) are
    compared by their digit runs after dropping spaces/dots/dashes, so
    ``HK1 -> học kỳ 1`` passes while ``INT13146 -> INT1314`` does not.
    """
    folded = rewritten.casefold()
    squashed = _SEP_RE.sub("", folded)
    missing: list[str] = []
    for raw in original.split():
        token = raw.strip(_EDGE_PUNCT)
        if not token or not any(c.isdigit() or c == "@" for c in token):
            continue
        if "@" in token:
            ok = token.casefold() in folded
        else:
            runs = re.findall(r"\d+", re.sub(r"[\s.,_]", "", token))  # keep "-": "22-23" is two numbers
            ok = all(run in squashed or _spelled_out(run, token, folded) for run in runs)
        if not ok:
            missing.append(token)
    return missing


def _fallback(query: str, reason: str, start: float) -> dict:
    return {
        "rewritten": query,
        "used": False,
        "reason": reason,
        "ms": int((time.monotonic() - start) * 1000),
    }


def _cache_key(query: str, turns: list[tuple[str, str]]) -> tuple[str, str]:
    digest = hashlib.sha1(json.dumps(turns, ensure_ascii=False).encode()).hexdigest()
    return query, digest


def _cache_get(key: tuple[str, str]) -> dict | None:
    hit = _cache.get(key)
    if hit is None:
        return None
    _cache.move_to_end(key)
    return {**hit, "ms": 0}


def _cache_put(key: tuple[str, str], result: dict) -> None:
    _cache[key] = result
    _cache.move_to_end(key)
    while len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)


def clear_cache() -> None:
    _cache.clear()


async def rewrite_query(
    llm: LlmFunc,
    query: str,
    history: list[dict] | None,
    *,
    timeout_s: float,
    max_turns: int = 3,
) -> dict:
    """Rewrite ``query`` into a standalone, diacritic-restored question.

    Returns ``{"rewritten", "used", "reason", "ms"}``. ``used`` is False (and
    ``rewritten`` is the original query) when the rewrite is empty, too long,
    drops a number/code/email, or the LLM errors or times out. Never raises.
    Successful and guardrail-rejected results are cached by
    ``(query, history)``; timeouts/errors are not, so a later call can retry.
    """
    start = time.monotonic()
    try:
        if not query or not query.strip():
            return _fallback(query, "empty_query", start)
        turns = _recent_history(history, max_turns)
        key = _cache_key(query, turns)
        cached = _cache_get(key)
        if cached is not None:
            return cached

        try:
            raw = await asyncio.wait_for(
                llm(
                    _build_prompt(query, turns),
                    system_prompt=SYSTEM_PROMPT,
                    temperature=0.0,
                    thinking=False,
                ),
                timeout=timeout_s,
            )
        except asyncio.TimeoutError:
            return _fallback(query, "timeout", start)
        except Exception as exc:
            logger.warning("query rewrite failed: %s", exc)
            return _fallback(query, f"error:{type(exc).__name__}", start)

        rewritten = " ".join(_parse_rewritten(raw).split())
        if not rewritten:
            result = _fallback(query, "empty_rewrite", start)
        elif len(rewritten) > MAX_GROWTH_FACTOR * len(query) + MAX_GROWTH_EXTRA:
            result = _fallback(query, "too_long", start)
        elif _missing_tokens(query, rewritten):
            result = _fallback(query, "dropped_token", start)
        else:
            result = {
                "rewritten": rewritten,
                "used": True,
                "reason": "ok",
                "ms": int((time.monotonic() - start) * 1000),
            }
        _cache_put(key, result)
        return result
    except Exception as exc:  # defensive: the caller must always get a dict
        logger.warning("query rewrite crashed: %s", exc)
        return _fallback(query, f"error:{type(exc).__name__}", start)


async def default_rewriter(
    query: str, history: list[dict] | None, *, timeout_s: float
) -> dict:
    """Production rewriter: Qwen via :func:`build_rewrite_llm`."""
    start = time.monotonic()
    try:
        llm = build_rewrite_llm()
    except Exception as exc:
        logger.warning("query rewrite LLM unavailable: %s", exc)
        return _fallback(query, f"error:{type(exc).__name__}", start)
    return await rewrite_query(llm, query, history, timeout_s=timeout_s)

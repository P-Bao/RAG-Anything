"""Utilities for sanitizing image captions to keep pure visual descriptions only.

Images in RAG-Anything must be indexed, searched, reranked, and returned using
only their pure visual caption/description — never surrounding document
context (before/after paragraphs, ``Neighbor Text``, ``Section Path``, or
``Context from surrounding content``).
"""

from __future__ import annotations

import re

_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)
_IMAGE_BLOCK_START_RE = re.compile(r"\[Hình ảnh\]")
_NEXT_MARKER_RE = re.compile(r"\n\s*\n|\n(?=\[(?:Hình ảnh|Bảng|Công thức)\])")

# Matches template-wrapped headers/metadata lines produced by image_chunk / format_item.
_WRAPPER_LINE_RE = re.compile(
    r"^\s*(?:"
    r"\[Hình ảnh\]|"
    r"Image Content Analysis\s*:|"
    r"Ảnh\s*:\s*\S+.*|"
    r"Image Path\s*:.*|"
    r"Tóm tắt\s*:|"
    r"-?\s*Section Path\s*:.*|"
    r"-?\s*Neighbor Text\s*:.*|"
    r"Footnotes\s*:\s*None\s*"
    r")\s*$",
    re.IGNORECASE,
)

# Leading "[Page 12] " prefix from ContextExtractor.
_PAGE_PREFIX_RE = re.compile(r"^\s*\[Page\s+\d+\]\s*", re.IGNORECASE)

# Blocks injected by context-aware prompts ("Context from surrounding content: ...").
_CONTEXT_SECTION_RE = re.compile(
    r"(?:^|\n)\s*Context from surrounding content\s*:.*?(?=\n\s*\n|\Z)",
    re.DOTALL | re.IGNORECASE,
)

# Sentences/lines explicitly referencing surrounding document context.
_SURROUNDING_CONTEXT_SENTENCE_RE = re.compile(
    r"(?:^|(?<=[.!?])\s+)(?:"
    r"(?:Trong|Theo|Dựa trên|Liên hệ với|Từ)\s+ngữ cảnh\s+(?:văn bản\s+)?(?:xung quanh|trước|sau)[^.!?]*[.!?]?|"
    r"(?:In relation to|Based on|Connecting to|From)\s+the\s+surrounding\s+(?:context|content)[^.!?]*[.!?]?"
    r")",
    re.IGNORECASE,
)


def _extract_image_block(content: str) -> str:
    """Extract only the ``[Hình ảnh]`` block from a mixed chunk, stopping at ``\\n\\n``."""
    match = _IMAGE_BLOCK_START_RE.search(content)
    if not match:
        return ""
    tail = content[match.start() :]
    end_match = _NEXT_MARKER_RE.search(tail)
    block = tail[: end_match.start()] if end_match else tail
    return block.strip()


def _unwrap_image_chunk_template(text: str) -> str:
    """Unwrap ``PROMPTS['image_chunk']`` if the caption was stored using that template."""
    if "Visual Analysis:" not in text and "Image Content Analysis:" not in text:
        return text

    captions_val = ""
    cap_match = re.search(
        r"^\s*Captions\s*:\s*(.+)$", text, flags=re.MULTILINE | re.IGNORECASE
    )
    if cap_match:
        raw_cap = cap_match.group(1).strip()
        if raw_cap and raw_cap.lower() != "none":
            captions_val = raw_cap

    if "Visual Analysis:" in text:
        body = text.split("Visual Analysis:", 1)[1].strip()
    else:
        lines = [ln for ln in text.splitlines() if not _WRAPPER_LINE_RE.match(ln)]
        body = "\n".join(lines).strip()

    if captions_val and captions_val.casefold() not in body.casefold():
        return f"{body}\n{captions_val}".strip() if body else captions_val
    return body


def clean_image_caption(
    caption: str | None, fallback_content: str | None = None
) -> str:
    """Return a pure image caption stripped of surrounding context and wrappers.

    - Prefers ``caption`` when non-empty.
    - Only when ``caption`` is empty and ``fallback_content`` is provided,
      extracts strictly the ``[Hình ảnh]`` block up to the next blank line
      (never including surrounding before/after document paragraphs).
    - Strips template metadata (``Section Path``, ``Neighbor Text``,
      ``Image Path``, ``Ảnh: <key>``, ``Context from surrounding content``)
      and explicit surrounding-context reference clauses.
    - Returns ``""`` if fewer than 3 alphanumeric characters remain.
    """
    raw = (caption or "").strip()
    if not raw and fallback_content:
        raw = _extract_image_block(fallback_content)
    if not raw:
        return ""

    text = _THINK_RE.sub("", raw).strip()
    text = _CONTEXT_SECTION_RE.sub("", text).strip()
    text = _unwrap_image_chunk_template(text)

    cleaned_lines: list[str] = []
    for line in text.splitlines():
        line = _PAGE_PREFIX_RE.sub("", line).strip()
        if not line:
            cleaned_lines.append("")
            continue
        if _WRAPPER_LINE_RE.match(line):
            continue
        if line.lower().startswith("captions:") and line.split(":", 1)[1].strip().lower() == "none":
            continue
        if line.lower().startswith("tóm tắt:"):
            line = line.split(":", 1)[1].strip()
            if not line:
                continue
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    text = _SURROUNDING_CONTEXT_SENTENCE_RE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()

    if sum(1 for ch in text if ch.isalnum()) < 3:
        return ""
    return text

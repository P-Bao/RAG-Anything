"""Tests for raganything.caption_utils."""

from raganything.caption_utils import clean_image_caption


def test_clean_image_caption_keeps_pure_caption():
    cap = "Sơ đồ cơ cấu tổ chức Học viện gồm 4 khối và Ban Giám đốc."
    assert clean_image_caption(cap) == cap


def test_clean_image_caption_unwraps_image_chunk_template():
    polluted = (
        "Image Content Analysis:\n"
        "- Section Path: Chương 1 > Học phí\n"
        "- Neighbor Text: Quy định thu nộp học phí học kỳ 1 năm học 2025-2026.\n"
        "Image Path: /tmp/img1.jpg\n"
        "Captions: Sơ đồ quy trình nộp học phí\n"
        "Footnotes: None\n\n"
        "Visual Analysis: Biểu đồ gồm 3 bước nộp học phí trực tuyến."
    )
    cleaned = clean_image_caption(polluted)
    assert "Neighbor Text" not in cleaned
    assert "Section Path" not in cleaned
    assert "Quy định thu nộp học phí học kỳ 1" not in cleaned
    assert "Biểu đồ gồm 3 bước nộp học phí trực tuyến." in cleaned
    assert "Sơ đồ quy trình nộp học phí" in cleaned


def test_clean_image_caption_strips_context_section_and_wrappers():
    polluted = (
        "[Hình ảnh]\n"
        "Ảnh: rag-assets/doc1/abc.jpg\n"
        "Context from surrounding content:\n"
        "[Page 2] Đoạn văn trước ảnh nói về học bổng.\n\n"
        "Hình ảnh minh họa một con dấu tròn màu đỏ của cơ quan.\n"
        "Trong ngữ cảnh văn bản xung quanh, tài liệu đề cập đến quy chế."
    )
    cleaned = clean_image_caption(polluted)
    assert cleaned == "Hình ảnh minh họa một con dấu tròn màu đỏ của cơ quan."


def test_clean_image_caption_fallback_extracts_only_image_block():
    mixed_chunk = (
        "Đoạn văn bản TRƯỚC ảnh về quy định học phí năm 2026.\n\n"
        "[Hình ảnh]\n"
        "Ảnh: rag-assets/doc1/icon.jpg\n"
        "Biểu tượng kính lúp màu trắng trên nền xanh.\n\n"
        "Đoạn văn bản SAU ảnh về quy chế công tác sinh viên."
    )
    cleaned = clean_image_caption(None, mixed_chunk)
    assert cleaned == "Biểu tượng kính lúp màu trắng trên nền xanh."
    assert "TRƯỚC" not in cleaned
    assert "SAU" not in cleaned


def test_clean_image_caption_returns_empty_when_no_image_block_or_too_short():
    assert clean_image_caption(None, "Chỉ có văn bản bình thường.") == ""
    assert clean_image_caption("[Hình ảnh]\nẢnh: rag-assets/d1/x.png") == ""

"""Script chuẩn hóa text tiếng Việt cho content_list.json của các tài liệu PDF

Đặc tính quan trọng:
1. KHÔNG gọi bất kỳ LLM API nào (0đ API).
2. Bảo lưu 100% số lượng, thứ tự và thuộc tính của các item không phải text (ảnh, bảng, công thức).
3. Giữ nguyên toàn bộ asset_key để descriptions.json khớp 100%.
4. Thay thế text lỗi font MinerU bằng text chuẩn UTF-8 từ structured_content / content trong MongoDB.
"""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from difflib import SequenceMatcher

import bson
from pymongo import MongoClient

from ami_rag.core.factory import get_asset_store
from ami_rag.core.vector_pipeline import ArtifactPaths

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def ratio(a: str, b: str) -> float:
    na, nb = norm(a)[:15], norm(b)[:15]
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def patch_doc_6a8ee(store, doc: dict) -> list[dict]:
    """Chuẩn hóa doc 6a8ee761694f1f325e516aa9 (Sổ tay sinh viên 2026 - 266 trang)."""
    doc_id = str(doc["_id"])
    cl = store.load_content_list(doc_id)
    if not cl:
        raise ValueError(f"Không tìm thấy content_list cho {doc_id}")

    sc = doc.get("structured_content") or []
    sc_by_page: dict[int, list[dict]] = {}
    for b in sc:
        p = b.get("page")
        if p is not None:
            sc_by_page.setdefault(int(p), []).append(b)

    patched_count = 0
    total_text = 0

    for p_idx in range(266):
        p_num = p_idx + 1
        sc_p = [
            b
            for b in sc_by_page.get(p_num, [])
            if not re.match(r"^[-–—\s]*\d+[-–—\s]*$", b.get("content", ""))
        ]
        page_items = [
            (idx, it)
            for idx, it in enumerate(cl)
            if it.get("page_idx") == p_idx and it.get("type") == "text"
        ]
        total_text += len(page_items)
        if not page_items or not sc_p:
            continue

        sc_idx = 0
        starts = []
        for _, it in page_items:
            best_k = sc_idx
            best_r = -1
            for k in range(sc_idx, min(len(sc_p), sc_idx + 15)):
                r = ratio(it.get("text", ""), sc_p[k].get("content", ""))
                if r > best_r:
                    best_r = r
                    best_k = k
            if best_r < 0.4:
                best_k = sc_idx
            starts.append(best_k)
            sc_idx = best_k + 1
        starts.append(len(sc_p))

        for i, (orig_idx, it) in enumerate(page_items):
            k_s = max(0, min(starts[i], len(sc_p)))
            k_e = max(0, min(starts[i + 1], len(sc_p)))
            if k_s < k_e:
                clean_seg = " ".join(sc_p[k]["content"] for k in range(k_s, k_e)).strip()
                if clean_seg:
                    cl[orig_idx]["text"] = clean_seg
                    patched_count += 1
            elif k_s < len(sc_p):
                clean_seg = sc_p[k_s]["content"].strip()
                if clean_seg and ratio(it.get("text", ""), clean_seg) > 0.4:
                    cl[orig_idx]["text"] = clean_seg
                    patched_count += 1

    # Second pass: Sử dụng PyMuPDF trực tiếp cho các item còn sót ký tự lỗi
    import tempfile
    from pathlib import Path

    import fitz

    file_path = doc.get("file_path")
    if file_path:
        with tempfile.TemporaryDirectory() as tmp:
            local_pdf = store.fetch(file_path, Path(tmp))
            doc_fitz = fitz.open(local_pdf)
            fitz_pass_count = 0
            for idx, it in enumerate(cl):
                if it.get("type") == "text":
                    t = it.get("text", "")
                    if any(w in t for w in ["Hc vin", "đưc", "hot đng", "hc tp", "Quy đnh", "đi k", "bng", "nhng"]):
                        p = it.get("page_idx", 0)
                        if p < len(doc_fitz):
                            lines = [l.strip() for l in doc_fitz[p].get_text().splitlines() if l.strip()]
                            best_l = None
                            best_r = -1
                            for l in lines:
                                r = ratio(t, l)
                                if r > best_r:
                                    best_r = r
                                    best_l = l
                            if best_r > 0.45 and best_l:
                                cl[idx]["text"] = best_l
                                fitz_pass_count += 1
            logger.info("Doc %s: PyMuPDF pass bổ sung đã vá thêm %d items", doc_id, fitz_pass_count)

    logger.info("Doc %s: tổng cộng đã vá %d / %d text items", doc_id, patched_count, total_text)
    return cl


def patch_doc_6a8f1(store, doc: dict) -> list[dict]:
    """Chuẩn hóa doc 6a8f144188f0aede5ebc8828 (Quyết định công tác CVHT)."""
    doc_id = str(doc["_id"])
    cl = store.load_content_list(doc_id)
    if not cl:
        raise ValueError(f"Không tìm thấy content_list cho {doc_id}")

    content_lines = [l.strip() for l in doc.get("content", "").splitlines() if l.strip()]
    text_items = [(idx, it) for idx, it in enumerate(cl) if it.get("type") == "text"]

    line_idx = 0
    starts = []
    for _, it in text_items:
        best_k = line_idx
        best_r = -1
        # Mở rộng window tìm kiếm lên 50 dòng để bao quát các mục con / bullet
        for k in range(line_idx, min(len(content_lines), line_idx + 50)):
            r = ratio(it.get("text", ""), content_lines[k])
            if r > best_r:
                best_r = r
                best_k = k
        if best_r < 0.4:
            # Tìm kiếm toàn cục nếu trong window không thấy
            for k in range(len(content_lines)):
                r = ratio(it.get("text", ""), content_lines[k])
                if r > best_r:
                    best_r = r
                    best_k = k
        if best_r < 0.35:
            best_k = line_idx
        starts.append(best_k)
        line_idx = max(line_idx, best_k + 1)
    starts.append(len(content_lines))

    patched_count = 0
    for i, (orig_idx, it) in enumerate(text_items):
        k_s = max(0, min(starts[i], len(content_lines)))
        k_e = max(0, min(starts[i + 1], len(content_lines)))
        if k_s < k_e:
            clean_seg = " ".join(content_lines[k_s:k_e]).strip()
            if clean_seg:
                cl[orig_idx]["text"] = clean_seg
                patched_count += 1
        elif k_s < len(content_lines):
            clean_seg = content_lines[k_s].strip()
            if clean_seg and ratio(it.get("text", ""), clean_seg) > 0.35:
                cl[orig_idx]["text"] = clean_seg
                patched_count += 1

    logger.info("Doc %s: đã vá %d / %d text items", doc_id, patched_count, len(text_items))
    return cl


def validate_and_save(store, doc_id: str, old_cl: list[dict], new_cl: list[dict]) -> None:
    """Xác minh tính nguyên vẹn của mảng trước khi ghi MinIO."""
    if len(old_cl) != len(new_cl):
        raise ValueError(
            f"Doc {doc_id}: Lệch số lượng item ({len(old_cl)} vs {len(new_cl)}) - Huỷ bỏ!"
        )

    for i in range(len(old_cl)):
        old_t, new_t = old_cl[i].get("type"), new_cl[i].get("type")
        if old_t != new_t:
            raise ValueError(f"Doc {doc_id} item {i}: Lệch type ({old_t} vs {new_t}) - Huỷ bỏ!")
        if old_t != "text" and old_cl[i].get("asset_key") != new_cl[i].get("asset_key"):
            raise ValueError(f"Doc {doc_id} item {i}: Lệch asset_key! - Huỷ bỏ!")

    # Kiểm tra descriptions.json
    desc = store.load_json(ArtifactPaths.descriptions_key(store, doc_id))
    if desc:
        for d in desc:
            idx = d.get("index")
            if idx is not None and idx < len(new_cl) and d.get("type") != new_cl[idx].get("type"):
                raise ValueError(
                    f"Doc {doc_id} description index {idx}: Lệch type! - Huỷ bỏ!"
                )

    # Lưu bản backup trước khi ghi đè
    backup_key = f"{store.doc_prefix(doc_id)}content_list.backup.json"
    store.save_json(backup_key, old_cl)
    logger.info("Doc %s: Đã lưu backup tại %s", doc_id, backup_key)

    # Lưu content_list mới
    store.save_content_list(doc_id, new_cl)
    logger.info("Doc %s: Đã ghi đè content_list.json chuẩn UTF-8 thành công!", doc_id)


def main() -> None:
    mongo_uri = os.environ.get("MONGO_URI", "mongodb://admin:admin123@mongodb:27017")
    client = MongoClient(mongo_uri)
    db = client["organization_db"]
    store = get_asset_store()

    target_docs = ["6a8ee761694f1f325e516aa9", "6a8f144188f0aede5ebc8828"]

    for doc_id in target_docs:
        doc = db["documents"].find_one({"_id": bson.ObjectId(doc_id)})
        if not doc:
            logger.error("Không tìm thấy document %s trong MongoDB", doc_id)
            continue

        logger.info("Đang xử lý doc %s: %s", doc_id, doc.get("title", ""))
        old_cl = store.load_content_list(doc_id)
        if not old_cl:
            logger.error("Không tìm thấy content_list trong MinIO cho doc %s", doc_id)
            continue

        if doc_id == "6a8ee761694f1f325e516aa9":
            new_cl = patch_doc_6a8ee(store, doc)
        else:
            new_cl = patch_doc_6a8f1(store, doc)

        validate_and_save(store, doc_id, old_cl, new_cl)

    logger.info("Hoàn tất chuẩn hóa text cho tất cả các tài liệu chỉ định!")


if __name__ == "__main__":
    main()

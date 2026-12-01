"""Migrate existing KG storage so image chunks contain pure captions only.

What this script does on ``KG_WORKING_DIR`` (without touching ``table`` chunks
or requiring a full multi-hour KG entity/relation re-extraction):
1. Creates one-time backups ``kv_store_text_chunks.json.bak_pre_imgcap`` and
   ``vdb_chunks.json.bak_pre_imgcap`` if they do not exist yet.
2. Cleans legacy mixed sliding-window chunks (``chunk_order_index < 10000``)
   that had ``modality == "image"``: strips ``modality``, ``asset_key``,
   ``caption``, ``page`` so they behave as pure text chunks, and removes any
   embedded ``[Hình ảnh]\\nẢnh: ...`` header lines.
3. Reads ``content_list.json`` + ``descriptions.json`` from MinIO for every doc
   in ``kv_store_full_docs.json``, extracts all image items via
   ``extract_image_items`` (pure caption, no surrounding context), and upserts
   standalone image caption chunks into ``text_chunks`` and ``chunks_vdb``.
4. Leaves all ``table`` chunks completely intact.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from raganything.caption_reuse import CaptionReuseStore, extract_descriptions
from raganything.ingest import extract_image_items, upsert_image_caption_chunks
from raganything.kg_factory import build_kg_raganything

logger = logging.getLogger(__name__)

_ASSET_DOC_RE = re.compile(r"Ảnh:\s*rag-assets/([^/\s]+)/")
_IMG_HEADER_RE = re.compile(r"\[Hình ảnh\]\n(?:Ảnh:\s*\S+\n)?")


def _clean_legacy_text(content: str) -> str:
    cleaned = _IMG_HEADER_RE.sub("", content or "")
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _resolve_minio_doc_id(full_doc_id: str, doc_row: dict[str, Any]) -> str | None:
    file_path = str(doc_row.get("file_path") or "").strip()
    if file_path and "/" not in file_path and "." not in file_path:
        return file_path
    match = _ASSET_DOC_RE.search(str(doc_row.get("content") or ""))
    if match:
        return match.group(1)
    return file_path or full_doc_id


async def migrate(working_dir: str) -> dict[str, int]:
    root = Path(working_dir)
    kv_path = root / "kv_store_text_chunks.json"
    vdb_path = root / "vdb_chunks.json"
    full_docs_path = root / "kv_store_full_docs.json"

    for src in (kv_path, vdb_path):
        bak = src.with_name(src.name + ".bak_pre_imgcap")
        if src.exists() and not bak.exists():
            bak.write_bytes(src.read_bytes())
            logger.info("Created backup %s", bak)

    raw_chunks: dict[str, dict[str, Any]] = json.loads(
        kv_path.read_text(encoding="utf-8")
    )
    raw_full_docs: dict[str, dict[str, Any]] = (
        json.loads(full_docs_path.read_text(encoding="utf-8"))
        if full_docs_path.exists()
        else {}
    )

    rag = build_kg_raganything(lightrag_kwargs={"working_dir": str(root)})
    init = await rag._ensure_lightrag_initialized()
    if not init.get("success"):
        raise RuntimeError(f"LightRAG init failed: {init.get('error')}")

    lg = rag.lightrag
    legacy_cleaned = 0
    table_preserved = 0
    kv_updates: dict[str, dict[str, Any]] = {}
    vdb_updates: dict[str, dict[str, Any]] = {}

    for chunk_id, record in raw_chunks.items():
        if not isinstance(record, dict):
            continue
        modality = record.get("modality")
        if modality == "table":
            table_preserved += 1
            continue
        order_idx = int(record.get("chunk_order_index") or 0)
        if modality == "image" and order_idx < 10000:
            cleaned_content = _clean_legacy_text(record.get("content") or "")
            new_rec = {
                k: v
                for k, v in record.items()
                if k not in ("modality", "asset_key", "caption", "page")
            }
            if len(cleaned_content) >= 20:
                new_rec["content"] = cleaned_content
            kv_updates[chunk_id] = new_rec
            vdb_updates[chunk_id] = {
                "content": new_rec.get("content", ""),
                "full_doc_id": new_rec.get("full_doc_id", ""),
                "tokens": new_rec.get("tokens", max(1, len(new_rec.get("content", "")) // 4)),
                "chunk_order_index": order_idx,
                "file_path": new_rec.get("file_path", ""),
            }
            legacy_cleaned += 1

    if kv_updates:
        await lg.text_chunks.upsert(kv_updates)
        await lg.text_chunks.index_done_callback()
    if vdb_updates:
        await lg.chunks_vdb.upsert(vdb_updates)
        await lg.chunks_vdb.index_done_callback()

    store = CaptionReuseStore()
    standalone_upserted = 0
    for full_doc_id, doc_row in raw_full_docs.items():
        minio_doc_id = _resolve_minio_doc_id(full_doc_id, doc_row or {})
        if not minio_doc_id:
            continue
        content_list = store.load_content_list(minio_doc_id)
        if content_list is None:
            logger.warning("No content_list for %s (doc=%s)", minio_doc_id, full_doc_id)
            continue
        descriptions = store.get_descriptions(minio_doc_id)
        if not descriptions:
            raw_desc = store.load_descriptions(minio_doc_id)
            descriptions = extract_descriptions(raw_desc or [])
        image_items = extract_image_items(content_list, descriptions)
        source_path = str((doc_row or {}).get("file_path") or minio_doc_id)
        standalone_upserted += await upsert_image_caption_chunks(
            lg,
            minio_doc_id,
            source_path,
            image_items,
            full_doc_id=full_doc_id,
        )

    await rag.finalize_storages()
    return {
        "legacy_mixed_cleaned": legacy_cleaned,
        "standalone_image_chunks_upserted": standalone_upserted,
        "table_chunks_preserved": table_preserved,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    working_dir = os.environ.get("KG_WORKING_DIR", "./rag_storage")
    summary = asyncio.run(migrate(working_dir))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Tests for raganything.ingest progress reporting (fakes only).

The worker shows ``progress`` to the operator, so a long insert must announce
itself before it runs — an empty list while a doc takes minutes looks hung.
"""

import asyncio

from raganything.ingest import backfill_chunk_metadata, index_artifacts


class _Store:
    """Duck-typed CaptionReuseStore (only what artifact_text uses)."""

    def __init__(self, docs: dict):
        self._docs = docs

    def load_content_list(self, doc_id):
        return self._docs.get(doc_id, (None, {}))[0]

    def get_descriptions(self, doc_id):
        return self._docs.get(doc_id, (None, {}))[1]


class _DocStatus:
    """Rows keyed by track id, like the real storage's get_docs_by_track_id."""

    def __init__(self):
        self.rows: dict[str, dict] = {}

    async def get_docs_by_track_id(self, track_id):
        return self.rows.get(track_id, {})


class _FullDocs:
    """Key-insensitive: real ids come from compute_mdhash_id(text)."""

    def __init__(self, docs=None):
        self.docs = dict(docs or {})

    async def get_by_id(self, key):
        return next(iter(self.docs.values()), None)


class _TextChunks:
    """In-memory text_chunks KV: get_by_ids/upsert like the JSON backend."""

    def __init__(self, records: dict | None = None):
        self.records = dict(records or {})
        self.upserts: list[dict] = []

    async def get_by_ids(self, ids):
        return [self.records.get(i) for i in ids]

    async def upsert(self, data):
        self.records.update(data)
        self.upserts.append(data)


_PROCESSED = {"doc-k": {"status": "processed", "error_msg": None}}


class _LightRAG:
    def __init__(self, doc_row=_PROCESSED, full_docs=None, chunks_list=None):
        self.inserted: list[str] = []
        self.entities_vdb = []
        self.relationships_vdb = []
        self.chunks_vdb = []
        self.doc_status = _DocStatus()
        self.full_docs = _FullDocs(full_docs)
        self.text_chunks = _TextChunks()
        self.insert_kwargs: list[dict] = []
        if chunks_list:
            self.doc_status.rows["track-1"] = {
                "doc-k": {**_PROCESSED["doc-k"], "chunks_list": chunks_list}
            }
        elif doc_row:
            self.doc_status.rows["track-1"] = doc_row

    async def ainsert(self, text, **kwargs):
        self.inserted.append(text)
        self.insert_kwargs.append(kwargs)
        return f"track-{len(self.inserted)}"


class _Rag:
    def __init__(self, doc_row=_PROCESSED, full_docs=None):
        self.lightrag = _LightRAG(doc_row, full_docs)


def _events():
    events: list[tuple[str, str]] = []
    return events, lambda event, doc_id, info: events.append((event, doc_id))


def test_index_announces_the_doc_before_inserting():
    rag = _Rag()
    events, on_doc = _events()

    summary = asyncio.run(
        index_artifacts(
            rag,
            _Store({"d1": ([{"type": "text", "text": "hola"}], {})}),
            ["d1"],
            on_doc=on_doc,
        )
    )

    assert [event for event, _ in events] == ["indexing", "indexed"]
    assert rag.lightrag.inserted == ["hola"]
    assert summary["indexed"] == 1
    assert summary["totals"] == {"entities": 0, "relations": 0, "chunks": 0}


def test_index_sends_document_id_as_citation():
    rag = _Rag()

    asyncio.run(
        index_artifacts(
            rag,
            _Store({"d1": ([{"type": "text", "text": "hola"}], {})}),
            ["d1"],
        )
    )

    assert rag.lightrag.insert_kwargs == [{"file_paths": "d1"}]


def test_index_prefers_mapped_citation():
    rag = _Rag()

    asyncio.run(
        index_artifacts(
            rag,
            _Store({"d1": ([{"type": "text", "text": "hola"}], {})}),
            ["d1"],
            file_paths={"d1": "uploads/report.pdf"},
        )
    )

    assert rag.lightrag.insert_kwargs == [{"file_paths": "uploads/report.pdf"}]


def test_dry_run_lists_without_inserting():
    rag = _Rag()
    events, on_doc = _events()

    summary = asyncio.run(
        index_artifacts(
            rag,
            _Store({"d1": ([{"type": "text", "text": "hola"}], {})}),
            ["d1"],
            dry_run=True,
            on_doc=on_doc,
        )
    )

    assert [event for event, _ in events] == ["dry-run"]
    assert rag.lightrag.inserted == []
    assert summary["indexed"] == 0 and summary["skipped"] == 1


def test_missing_artifact_is_skipped_with_a_reason():
    rag = _Rag()
    events, on_doc = _events()

    summary = asyncio.run(index_artifacts(rag, _Store({}), ["missing"], on_doc=on_doc))

    assert [event for event, _ in events] == ["skip"]
    assert summary["errors"] == [
        {"document_id": "missing", "error": "no content_list artifact", "skipped": True}
    ]
    assert rag.lightrag.inserted == []


def test_failed_document_is_counted_as_failed_with_reason():
    """LightRAG marks a document failed inside doc_status without raising."""
    rag = _Rag(
        doc_row={
            "doc-k": {
                "status": "failed",
                "error_msg": "NanoVectorDBStorage[entities] flush failed",
            }
        }
    )
    events, on_doc = _events()

    summary = asyncio.run(
        index_artifacts(rag, _Store({"d1": ([{"type": "text", "text": "hola"}], {})}), ["d1"], on_doc=on_doc)
    )

    assert [event for event, _ in events] == ["indexing", "failed"]
    assert summary["indexed"] == 0 and summary["failed"] == 1
    assert summary["errors"] == [
        {"document_id": "d1", "error": "NanoVectorDBStorage[entities] flush failed"}
    ]


def test_processed_document_is_counted_as_indexed():
    rag = _Rag()
    events, on_doc = _events()
    summary = asyncio.run(
        index_artifacts(rag, _Store({"d1": ([{"type": "text", "text": "hola"}], {})}), ["d1"], on_doc=on_doc)
    )
    assert [event for event, _ in events] == ["indexing", "indexed"]
    assert summary["indexed"] == 1 and summary["failed"] == 0


def test_missing_doc_status_row_counts_as_failed():
    """No rows at all and nothing stored -> the insert silently did nothing."""
    rag = _Rag(doc_row={})
    events, on_doc = _events()
    summary = asyncio.run(
        index_artifacts(rag, _Store({"d1": ([{"type": "text", "text": "hola"}], {})}), ["d1"], on_doc=on_doc)
    )
    assert [event for event, _ in events] == ["indexing", "failed"]
    assert summary["failed"] == 1
    assert summary["errors"] == [
        {"document_id": "d1", "error": "no doc_status row after insert"}
    ]


def test_duplicate_document_is_skipped_with_reason():
    """A duplicate leaves only a dup-* record; the doc- row stays stale from
    an older run, so the outcome must come from this run's track rows."""
    rag = _Rag(
        doc_row={
            "dup-k": {
                "status": "failed",
                "error_msg": (
                    "File name already exists. Original doc_id: doc-x, "
                    "Status: processing"
                ),
            }
        }
    )
    events, on_doc = _events()

    summary = asyncio.run(
        index_artifacts(rag, _Store({"d1": ([{"type": "text", "text": "hola"}], {})}), ["d1"], on_doc=on_doc)
    )

    assert [event for event, _ in events] == ["indexing", "skip"]
    assert summary["indexed"] == 0 and summary["failed"] == 0 and summary["skipped"] == 1
    assert summary["errors"] == [
        {
            "document_id": "d1",
            "error": (
                "File name already exists. Original doc_id: doc-x, "
                "Status: processing"
            ),
            "skipped": True,
        }
    ]


def test_stored_content_without_doc_status_row_is_skipped():
    """Content already in full_docs (status file wiped, race re-enqueue):
    not a failure."""
    rag = _Rag(doc_row={}, full_docs={"doc-k": {"content": "hola"}})
    events, on_doc = _events()

    summary = asyncio.run(
        index_artifacts(rag, _Store({"d1": ([{"type": "text", "text": "hola"}], {})}), ["d1"], on_doc=on_doc)
    )

    assert [event for event, _ in events] == ["indexing", "skip"]
    assert summary["skipped"] == 1 and summary["failed"] == 0
    assert summary["errors"] == [
        {"document_id": "d1", "error": "already stored (no doc_status row)", "skipped": True}
    ]


def test_index_separates_image_captions_and_keeps_table_markers():
    """Images are stored as standalone caption-only chunks; tables keep markers."""
    rag = _Rag()
    content_list = [
        {"type": "text", "text": "surrounding paragraph before image"},
        {
            "type": "image",
            "asset_key": "rag-assets/d1/abc123.png",
            "page_idx": 3,
            "image_caption": "cap",
        },
        {
            "type": "table",
            "asset_key": "rag-assets/d1/tbl1.png",
            "page_idx": 4,
            "table_caption": "Bang diem",
            "table_body": "A | 9",
        },
    ]
    asyncio.run(
        index_artifacts(rag, _Store({"d1": (content_list, {1: "photo of gate"})}), ["d1"])
    )

    text = rag.lightrag.inserted[0]
    assert "surrounding paragraph before image" in text
    assert "[Hình ảnh]" not in text
    assert "photo of gate" not in text
    assert "[Bảng]\nẢnh: rag-assets/d1/tbl1.png" in text

    assert len(rag.lightrag.text_chunks.records) == 1
    img_record = next(iter(rag.lightrag.text_chunks.records.values()))
    assert img_record["modality"] == "image"
    assert img_record["asset_key"] == "rag-assets/d1/abc123.png"
    assert img_record["content"] == "photo of gate"
    assert img_record["caption"] == "photo of gate"
    assert "surrounding paragraph" not in img_record["content"]


def test_backfill_merges_asset_metadata_into_chunk_records():
    """Marker in chunk content -> flat metadata keys merged into the record."""
    lg = _LightRAG(chunks_list=["chunk-1", "chunk-2"])
    lg.text_chunks.records = {
        "chunk-1": {
            "content": "para\n\n[Hình ảnh]\nẢnh: rag-assets/d1/abc123.png\ndesc",
            "full_doc_id": "doc-k",
            "tokens": 30,
        },
        "chunk-2": {"content": "no image here", "full_doc_id": "doc-k", "tokens": 5},
    }
    asyncio.run(
        backfill_chunk_metadata(
            lg,
            "track-1",
            "d1",
            [
                {
                    "modality": "image",
                    "asset_key": "rag-assets/d1/abc123.png",
                    "page": 3,
                    "caption": "photo of gate",
                    "marker": "Ảnh: rag-assets/d1/abc123.png",
                }
            ],
        )
    )

    upserted = lg.text_chunks.upserts[0]
    assert set(upserted) == {"chunk-1"}
    merged = upserted["chunk-1"]
    assert merged["modality"] == "image"
    assert merged["asset_key"] == "rag-assets/d1/abc123.png"
    assert merged["page"] == 3
    assert merged["caption"] == "photo of gate"
    assert merged["full_doc_id"] == "doc-k"  # original fields preserved
    assert "marker" not in merged
    assert lg.text_chunks.records["chunk-2"] == {
        "content": "no image here",
        "full_doc_id": "doc-k",
        "tokens": 5,
    }


def test_backfill_survives_storage_errors():
    """A broken KV must not fail an otherwise indexed document."""
    lg = _LightRAG(chunks_list=["chunk-1"])

    async def boom(ids):
        raise RuntimeError("kv down")

    lg.text_chunks.get_by_ids = boom
    asyncio.run(
        backfill_chunk_metadata(
            lg, "track-1", "d1", [{"modality": "image", "asset_key": "k", "marker": "Ảnh: k"}]
        )
    )
    assert lg.text_chunks.upserts == []


def test_backfill_without_chunks_list_is_a_noop():
    lg = _LightRAG()  # doc row without chunks_list
    asyncio.run(
        backfill_chunk_metadata(
            lg, "track-1", "d1", [{"modality": "image", "asset_key": "k", "marker": "Ảnh: k"}]
        )
    )
    assert lg.text_chunks.upserts == []


def test_ingest_mongo_document_ids_dry_run(monkeypatch):
    """Explicit document_ids are looked up one by one (missing ids dropped)."""
    import raganything.caption_binding as caption_binding
    import raganything.ingest as ingest
    import raganything.mongo_registry as mongo_registry

    docs = {
        "a" * 24: {"_id": "a" * 24, "content": "Tin tuyển sinh", "original_file_name": ""},
        "b" * 24: {"_id": "b" * 24, "content": "Học bổng", "original_file_name": ""},
    }

    class _Repo:
        def find_by_id(self, doc_id):
            return docs.get(doc_id)

        def close(self):
            pass

    monkeypatch.setattr(mongo_registry, "MongoDocumentRepo", _Repo)
    monkeypatch.setattr(ingest, "CaptionReuseStore", lambda: None)
    monkeypatch.setattr(ingest, "ParseArtifactStore", lambda: None)
    monkeypatch.setattr(caption_binding, "build_caption_func", lambda: None)

    events = []
    summary = asyncio.run(
        ingest.ingest_mongo(
            None,
            document_ids=["a" * 24, "c" * 24, "b" * 24],
            dry_run=True,
            on_doc=lambda event, doc_id, info: events.append((event, doc_id)),
        )
    )

    assert summary["total"] == 2
    assert events == [("dry-run", "a" * 24), ("dry-run", "b" * 24)]


def test_ingest_mongo_uploads_only_excludes_text_docs(monkeypatch):
    """uploads_only keeps minio_parse docs and counts the filtered mongo_text."""
    import raganything.caption_binding as caption_binding
    import raganything.ingest as ingest
    import raganything.mongo_registry as mongo_registry

    docs = [
        {"_id": "a" * 24, "content": "Tin", "original_file_name": ""},
        {"_id": "b" * 24, "file_path": "x/b.pdf", "original_file_name": "b.pdf"},
        {"_id": "c" * 24, "content": "Seed", "original_file_name": "c.txt"},
    ]

    class _Repo:
        def list_active(self):
            return docs

        def close(self):
            pass

    monkeypatch.setattr(mongo_registry, "MongoDocumentRepo", _Repo)
    monkeypatch.setattr(ingest, "CaptionReuseStore", lambda: None)
    monkeypatch.setattr(ingest, "ParseArtifactStore", lambda: None)
    monkeypatch.setattr(ingest, "artifact_text", lambda store, doc_id: None)
    monkeypatch.setattr(caption_binding, "build_caption_func", lambda: None)

    events = []
    summary = asyncio.run(
        ingest.ingest_mongo(
            None,
            dry_run=True,
            uploads_only=True,
            on_doc=lambda event, doc_id, info: events.append((event, doc_id, info)),
        )
    )

    assert summary["total"] == 1
    assert summary["excluded_text"] == 2
    assert [(e, d) for e, d, _ in events] == [("dry-run", "b" * 24)]
    assert events[0][2]["source"] == "minio_parse"


def test_ingest_mongo_doc_dry_run_cached_artifact_skips_without_rag(monkeypatch):
    """Cached artifact + dry_run must not reach rag.lightrag (rag is None)."""
    import raganything.ingest as ingest

    monkeypatch.setattr(
        ingest, "artifact_text", lambda store, doc_id: ("text", {"text": 1}, 0, [])
    )
    doc = {"_id": "b" * 24, "file_path": "x/b.pdf", "document_type": "pdf"}
    events = []
    outcome = asyncio.run(
        ingest._ingest_mongo_doc(
            None,
            None,
            None,
            None,
            doc,
            "b" * 24,
            "minio_parse",
            dry_run=True,
            state=None,
            on_doc=lambda event, doc_id, info: events.append((event, info)),
        )
    )

    assert outcome == "skipped"
    assert events[0][0] == "dry-run"
    assert events[0][1]["cached"] is True
    assert events[0][1]["parse"] is False
    assert events[0][1]["source"] == "minio_parse"
    assert events[0][1]["document_type"] == "pdf"

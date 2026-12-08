"""Read-only audit: MinIO bucket objects vs Mongo document registry.

Sections:
  a. orphan      - in bucket, no Mongo doc references it (by file_path)
  b. not_active  - in bucket, Mongo doc exists but status != active
  c. mongo_text  - in bucket, Mongo active but select_source == mongo_text
  d. missing     - Mongo active minio_parse but object missing / file_path empty
  e. ok          - active + minio_parse + object exists

Usage: python scripts/kg_audit_sources.py [--prefix documents/] [--json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from raganything.mongo_registry import (  # noqa: E402
    SOURCE_MINIO_PARSE,
    MongoDocumentRepo,
    select_source,
)

SECTIONS = ("orphan", "not_active", "mongo_text", "missing", "ok")
TITLES = {
    "orphan": "a. In bucket, no Mongo doc references it",
    "not_active": "b. In bucket, Mongo doc status != active",
    "mongo_text": "c. In bucket, Mongo active but source == mongo_text (uploads-only skips)",
    "missing": "d. Mongo active minio_parse but object missing / file_path empty",
    "ok": "e. OK (active + minio_parse + object exists)",
}


def _row(key: str, doc: dict | None) -> dict:
    doc = doc or {}
    return {
        "key": key,
        "mongo_id": str(doc["_id"]) if "_id" in doc else "",
        "status": doc.get("status") or "",
        "document_type": doc.get("document_type") or "",
        "source": select_source(doc) if doc else "",
        "original_file_name": doc.get("original_file_name") or "",
    }


def classify(keys, docs, prefix: str = "") -> dict[str, list[dict]]:
    """Pure classification of bucket keys vs Mongo docs (no I/O)."""
    keyset = set(keys)
    by_path: dict[str, list[dict]] = {}
    for d in docs:
        fp = (d.get("file_path") or "").strip()
        if fp:
            by_path.setdefault(fp, []).append(d)

    out: dict[str, list[dict]] = {s: [] for s in SECTIONS}
    for key in sorted(keyset):
        matches = by_path.get(key)
        if not matches:
            out["orphan"].append(_row(key, None))
            continue
        for d in matches:
            if d.get("status") != "active":
                out["not_active"].append(_row(key, d))
            elif select_source(d) != SOURCE_MINIO_PARSE:
                out["mongo_text"].append(_row(key, d))
            else:
                out["ok"].append(_row(key, d))

    for d in docs:
        if d.get("status") != "active" or select_source(d) != SOURCE_MINIO_PARSE:
            continue
        fp = (d.get("file_path") or "").strip()
        if not fp:
            out["missing"].append(_row("", d))
        elif fp not in keyset and fp.startswith(prefix):
            out["missing"].append(_row(fp, d))
    return out


def _print_text(result: dict, ext_tally: Counter, total: int) -> None:
    print(f"bucket objects: {total}")
    print("by extension: " + ", ".join(f"{e or '(none)'}={n}" for e, n in sorted(ext_tally.items())))
    for sec in SECTIONS:
        rows = result[sec]
        print(f"\n== {TITLES[sec]}: {len(rows)}")
        for r in rows:
            line = (
                f"{r['key']} | {r['mongo_id']} | {r['status']} | "
                f"{r['document_type']} | {r['source']}"
            )
            if sec == "mongo_text":
                line += f" | original_file_name={r['original_file_name']}"
            print(line)


def main() -> int:
    from raganything.parse_pipeline import ParseArtifactStore

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prefix", default="documents/")
    ap.add_argument("--json", action="store_true", help="dump result as JSON")
    args = ap.parse_args()

    store = ParseArtifactStore()
    artifact_prefix = store.prefix.strip("/") + "/"
    keys = []
    for obj in store._client.list_objects(store.bucket, prefix=args.prefix, recursive=True):
        name = obj.object_name
        if name.endswith("/") or name.startswith(artifact_prefix):
            continue
        keys.append(name)

    repo = MongoDocumentRepo()
    try:
        docs = list(
            repo._col.find(
                {},
                {"status": 1, "file_path": 1, "original_file_name": 1, "document_type": 1},
            )
        )
    finally:
        repo.close()

    ext_tally = Counter(os.path.splitext(k)[1].lower() for k in keys)
    result = classify(keys, docs, args.prefix)

    if args.json:
        print(
            json.dumps(
                {
                    "bucket": store.bucket,
                    "prefix": args.prefix,
                    "total_objects": len(keys),
                    "extensions": dict(ext_tally),
                    "mongo_docs": len(docs),
                    "sections": {
                        s: {"count": len(result[s]), "items": result[s]} for s in SECTIONS
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"mongo docs: {len(docs)} | bucket: {store.bucket} | prefix: {args.prefix}")
        _print_text(result, ext_tally, len(keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

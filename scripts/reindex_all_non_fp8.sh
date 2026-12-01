#!/usr/bin/env bash
# ==============================================================================
# Script Reindex toàn diện cho AMI Multimodal RAG
# - Mục đích:
#     1. Xóa cache SQLite embedding cũ (do đổi sang Nemotron non-FP8).
#     2. Reindex bài crawl (mongo_text) từ stage 'parse': bóc tách section 'Hình ảnh',
#        tải ảnh về MinIO, gọi caption Gemini, cắt chunk & embed lại.
#     3. Reindex tài liệu PDF/DOCX (minio_parse) từ stage 'describe': tận dụng MinerU
#        sẵn có, gọi caption Gemini cho ảnh, cắt chunk & embed lại (tránh parse lại MinerU).
#     4. Tự động scan tài liệu mới chưa có bản ghi (pending).
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

COMPOSE_FILE="docker-compose.ami.yml"
WORKER_SERVICE="ami-rag-worker"
LOG_FILE="${ROOT_DIR}/reindex_non_fp8.log"
PID_FILE="${ROOT_DIR}/reindex_non_fp8.pid"
# Nhãn gắn vào argv của tiến trình python trong container để --stop/--status tìm đúng
PROC_TAG="ami_reindex_non_fp8_runner"

# Kiểm tra container đang chạy
check_container() {
    if ! docker compose -f "${COMPOSE_FILE}" ps --status running --format '{{.Service}}' | grep -q "^${WORKER_SERVICE}$"; then
        echo "❌ Lỗi: Container '${WORKER_SERVICE}' chưa chạy!"
        echo "   Vui lòng khởi động container trước: make start_docker (hoặc docker compose -f ${COMPOSE_FILE} up -d)"
        exit 1
    fi
}

show_help() {
    cat << EOF
Sử dụng: $0 [TUỲ CHỌN]

Tuỳ chọn:
  --bg             Chạy ngầm (background) và xuất log ra ${LOG_FILE}
  --dry-run        Chỉ kiểm tra và đếm số lượng tài liệu từng nhóm, không sửa đổi dữ liệu
  --doc <id>       Chỉ reindex cho một hoặc nhiều document ID cụ thể (ví dụ: --doc 6a4d1fca... 6a8ee...)
  --all-parse      Ép parse lại cả tài liệu PDF/DOCX bằng MinerU (mặc định chỉ chạy từ 'describe')
  --status         Xem trạng thái tiến trình reindex đang chạy ngầm
  --stop           Dừng tiến trình reindex đang chạy ngầm
  --clean          Dọn dẹp file log và pid sau khi chạy xong
  --help           Hiển thị trợ giúp này

Ví dụ:
  $0 --dry-run                     # Xem trước số lượng doc crawl và PDF
  $0                               # Chạy trực tiếp trên terminal
  $0 --bg                          # Chạy ngầm trong background
  tail -f reindex_non_fp8.log      # Theo dõi log tiến trình chạy ngầm
EOF
}

# Xử lý các cờ điều khiển nhanh
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    show_help
    exit 0
fi

if [[ "${1:-}" == "--status" ]]; then
    if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}" 2>/dev/null)" 2>/dev/null; then
        echo "🟢 Tiến trình reindex đang chạy với PID: $(cat "${PID_FILE}")"
        echo "   Xem log: tail -n 50 -f ${LOG_FILE}"
    else
        echo "⚪ Không có tiến trình reindex ngầm nào đang chạy."
    fi
    exit 0
fi

if [[ "${1:-}" == "--stop" ]]; then
    if [[ -f "${PID_FILE}" ]]; then
        PID="$(cat "${PID_FILE}")"
        echo "🛑 Đang dừng tiến trình reindex..."
        # Dừng cả process group phía host (script + docker exec client)
        kill -- "-${PID}" 2>/dev/null || kill "${PID}" 2>/dev/null || true
        rm -f "${PID_FILE}"
    fi
    # Kill tiến trình python thật bên trong container (kill phía host không đủ)
    docker compose -f "${COMPOSE_FILE}" exec -T "${WORKER_SERVICE}" pkill -f "${PROC_TAG}" 2>/dev/null \
        && echo "   Đã dừng tiến trình trong container." \
        || echo "   Không có tiến trình reindex nào đang chạy trong container."
    # Lockfile do tiến trình bị kill để lại -> xoá để lần sau chạy được
    docker compose -f "${COMPOSE_FILE}" exec -T "${WORKER_SERVICE}" rm -f ./.ami_rag_cli.lock 2>/dev/null || true
    exit 0
fi

if [[ "${1:-}" == "--clean" ]]; then
    echo "🧹 Dọn dẹp file tạm..."
    rm -f "${PID_FILE}" "${LOG_FILE}"
    echo "   Đã xóa ${PID_FILE} và ${LOG_FILE}."
    exit 0
fi

check_container

# Chạy ngầm nếu có cờ --bg
if [[ "${1:-}" == "--bg" ]]; then
    shift
    if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}" 2>/dev/null)" 2>/dev/null; then
        echo "⚠️  Tiến trình reindex ngầm đã đang chạy (PID: $(cat "${PID_FILE}"))."
        echo "   Theo dõi log: tail -f ${LOG_FILE}"
        exit 1
    fi

    echo "🚀 Bắt đầu reindex ở chế độ chạy ngầm (background)..."
    echo "   Log file: ${LOG_FILE}"
    setsid nohup "$0" "$@" > "${LOG_FILE}" 2>&1 &
    NEW_PID=$!
    echo "${NEW_PID}" > "${PID_FILE}"
    echo "   Đã khởi chạy với PID: ${NEW_PID}"
    echo ""
    echo "📌 CÁC LỆNH HỮU ÍCH:"
    echo "   - Theo dõi log:   tail -f ${LOG_FILE}"
    echo "   - Xem trạng thái: $0 --status"
    echo "   - Dừng tiến trình: $0 --stop"
    exit 0
fi

# Chạy logic Python trực tiếp trong container qua stdin (không tạo file phụ trong container)
docker compose -f "${COMPOSE_FILE}" exec -T "${WORKER_SERVICE}" python3 - "$@" --tag "${PROC_TAG}" << 'PY_EOF'
import asyncio
import datetime
import os
import sys
import argparse
from pathlib import Path

from ami_rag.settings import get_settings
from ami_rag.storage.doc_status import DocStatusStore, STAGE_PARSE, STAGE_DESCRIBE
from ami_rag.storage.mongo_docs import MongoDocumentRepo
from ami_rag.core.scan import scan_pending
from ami_rag.core.pipeline import create_runner
from ami_rag.cli import LOCK_PATH
from ami_rag.core.lockfile import Lockfile, LockHeld
from ami_rag.core.embedding_cache import EmbeddingCache
from ami_rag.sources import select_source

parser = argparse.ArgumentParser(description="Reindex Runner non-FP8")
parser.add_argument("--dry-run", action="store_true", help="Chỉ kiểm tra, không chạy thật")
parser.add_argument("--all-parse", action="store_true", help="Ép parse lại cả tài liệu PDF/DOCX")
parser.add_argument("--doc", nargs="*", default=[], help="Doc ID cụ thể")
parser.add_argument("--tag", default="", help="Nhãn tiến trình (để --stop tìm thấy)")
args = parser.parse_args(sys.argv[1:])

async def main():
    settings = get_settings()
    store = DocStatusStore(settings.MONGO_URI, settings.RAG_DB, settings.RAG_DOCUMENTS_COLLECTION)
    docs_repo = MongoDocumentRepo(settings.MONGO_URI, settings.ORG_DB, settings.DOC_COLLECTION)
    runner = create_runner(settings)

    print("=" * 60)
    print("AMI RAG: REINDEX TOÀN BỘ (NEMOTRON NON-FP8 + CRAWL IMAGES + CAPTION)")
    print(f"Thời gian:     {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Workspace:     {settings.WORKSPACE}")
    print(f"Embed server:  {settings.EMBED_SERVER_URL}")
    print(f"Embed model:   {settings.EMBED_MODEL} (dim={settings.EMBED_DIM})")
    print(f"Collection:    {runner.collection}")
    print(f"Chế độ caption ảnh: {settings.IMAGE_DESCRIBE_MODE} (Gemini key: {'CÓ' if bool(settings.CAPTION_LLM_API_KEY) else 'KHÔNG'})")
    print("=" * 60)

    # 1. Preflight embed server
    print("\n[1/5] Kiểm tra kết nối Embed Server...")
    try:
        await runner.preflight_embed()
        print("  -> OK: Embed server sẵn sàng, handshake model/dim thành công.")
    except Exception as exc:
        print(f"  -> THẤT BẠI: Embed server không sẵn sàng: {exc}")
        print("  -> Vui lòng kiểm tra server máy B trước khi reindex.")
        sys.exit(2)

    # 2. Xóa Cache SQLite embedding cũ
    print("\n[2/5] Dọn dẹp cache embedding SQLite cũ (loại bỏ vector FP8)...")
    if not args.dry_run:
        cache_path = getattr(settings, "EMBED_CACHE_PATH", "./embed_cache.db")
        if os.path.exists(cache_path):
            try:
                cache = EmbeddingCache(cache_path)
                deleted = cache.delete_by_prefix(f"{settings.EMBED_MODEL}|")
                cache.close()
                print(f"  -> Đã xóa {deleted} vector cũ của model '{settings.EMBED_MODEL}' trong cache SQLite.")
            except Exception as exc:
                print(f"  -> Lỗi khi purge SQLite cache, tiến hành xóa file {cache_path}: {exc}")
                try:
                    os.remove(cache_path)
                    print(f"  -> Đã xóa file cache {cache_path} thành công.")
                except Exception as e2:
                    print(f"  -> Cảnh báo: không thể xóa cache: {e2}")
        else:
            print("  -> File cache không tồn tại (sạch sẽ).")
    else:
        print("  -> [DRY-RUN] Bỏ qua xóa cache.")

    # 3. Quét tài liệu mới chưa có bản ghi (scan pending)
    print("\n[3/5] Quét tài liệu mới trong MongoDB (scan pending)...")
    if not args.dry_run:
        summary = await scan_pending(store, docs_repo)
        print(f"  -> Tạo mới {summary['created']} pending, {summary['existing']} đã có bản ghi.")
    else:
        print("  -> [DRY-RUN] Bỏ qua scan pending.")

    # 4. Phân loại tài liệu
    print("\n[4/5] Phân loại tài liệu cần reindex...")
    rows = await asyncio.to_thread(store.all_rows)
    target_ids = set(args.doc) if args.doc else None
    known_ids = {r["_id"] for r in rows}

    if target_ids is not None:
        for missing_id in sorted(target_ids - known_ids):
            print(f"  -> CẢNH BÁO: {missing_id} chưa có bản ghi trạng thái (dry-run không scan pending), bỏ qua.")

    crawl_docs = []
    file_docs = []
    skipped = []

    for r in rows:
        doc_id = r["_id"]
        if target_ids is not None and doc_id not in target_ids:
            continue

        # Luôn tra bản gốc: bỏ qua doc đã bị xoá/không còn active (parse sẽ lỗi ValueError)
        doc_raw = await asyncio.to_thread(docs_repo.find_by_id, doc_id)
        if not doc_raw or doc_raw.get("status") != "active":
            skipped.append(doc_id)
            continue

        # select_source trả về str (mongo_text | minio_parse), KHÔNG phải object
        src = r.get("source") or select_source(doc_raw)

        if src == "mongo_text":
            crawl_docs.append(doc_id)
        else:
            file_docs.append(doc_id)

    if skipped:
        print(f"  -> Bỏ qua {len(skipped)} doc không còn active/không có trong documents: {', '.join(skipped[:5])}{' ...' if len(skipped) > 5 else ''}")

    total = len(crawl_docs) + len(file_docs)
    print(f"  -> Tổng số tài liệu: {total}")
    print(f"  -> Bài crawl/text (mongo_text): {len(crawl_docs)} doc (chạy từ stage 'parse' để tải ảnh)")
    print(f"  -> Tài liệu PDF/DOCX (minio_parse): {len(file_docs)} doc (chạy từ stage 'describe' để giữ parse MinerU)")
    if args.all_parse:
        print("  -> LƯU Ý: Đã bật --all-parse, PDF/DOCX sẽ parse lại toàn bộ bằng MinerU.")

    if total == 0:
        print("\nKhông có tài liệu nào cần xử lý. Kết thúc.")
        return

    if args.dry_run:
        print("\n[DRY-RUN] Hoàn tất kiểm tra thông tin. Không có thay đổi nào được ghi.")
        return

    # 5. Lock và Thực thi Reindex
    print("\n[5/5] Bắt đầu Reindex...")
    lock = Lockfile(LOCK_PATH)
    try:
        lock.acquire()
    except LockHeld as exc:
        print(f"  -> DỪNG: Lockfile đang bị giữ bởi tiến trình khác: {exc}")
        sys.exit(2)

    ok_n = 0
    fail_n = 0
    start_time = datetime.datetime.now()

    try:
        # Phase 1: Xử lý bài crawl từ stage 'parse'
        if crawl_docs:
            print(f"\n--- [Phase 1/2] Xử lý {len(crawl_docs)} bài crawl từ stage 'parse' (tải ảnh -> caption -> chunk -> embed) ---")
            for i, doc_id in enumerate(crawl_docs, 1):
                t0 = datetime.datetime.now()
                try:
                    outcome = await runner.run(doc_id, from_stage="parse")
                except Exception as exc:
                    fail_n += 1
                    print(f"[{i}/{total}] LỖI {doc_id}: {str(exc)[:150]}")
                    continue
                dur = (datetime.datetime.now() - t0).total_seconds()
                if outcome.ok:
                    ok_n += 1
                    print(f"[{i}/{total}] OK {doc_id} (parse->embed) chunks={outcome.chunk_count} ({dur:.1f}s)")
                else:
                    fail_n += 1
                    print(f"[{i}/{total}] THẤT BẠI {doc_id} (stage={outcome.stage}): {outcome.error[:150]} ({dur:.1f}s)")

        # Phase 2: Xử lý PDF/DOCX từ stage 'describe'
        if file_docs:
            offset = len(crawl_docs)
            print(f"\n--- [Phase 2/2] Xử lý {len(file_docs)} tài liệu PDF/DOCX từ stage 'describe' (giữ parse -> caption -> chunk -> embed) ---")
            for j, doc_id in enumerate(file_docs, 1):
                idx = offset + j
                t0 = datetime.datetime.now()
                try:
                    if args.all_parse:
                        st = "parse"
                    else:
                        cl = runner.asset_store.load_content_list(doc_id)
                        st = "describe" if cl is not None else "parse"
                    outcome = await runner.run(doc_id, from_stage=st)
                except Exception as exc:
                    fail_n += 1
                    print(f"[{idx}/{total}] LỖI {doc_id}: {str(exc)[:150]}")
                    continue
                dur = (datetime.datetime.now() - t0).total_seconds()
                if outcome.ok:
                    ok_n += 1
                    print(f"[{idx}/{total}] OK {doc_id} ({st}->embed) chunks={outcome.chunk_count} ({dur:.1f}s)")
                else:
                    fail_n += 1
                    print(f"[{idx}/{total}] THẤT BẠI {doc_id} (stage={outcome.stage}): {outcome.error[:150]} ({dur:.1f}s)")

    finally:
        lock.release()

    total_dur = (datetime.datetime.now() - start_time).total_seconds()
    print("\n" + "=" * 60)
    print("HOÀN TẤT REINDEX")
    print(f"Tổng thời gian: {total_dur/60:.2f} phút")
    print(f"Thành công:     {ok_n} doc")
    print(f"Thất bại:       {fail_n} doc")
    print("=" * 60)

asyncio.run(main())
PY_EOF

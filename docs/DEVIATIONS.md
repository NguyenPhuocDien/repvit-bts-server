# Sai khác so với công thức gốc (Kaggle 2×T4)

Payload (code/config/list) giữ **byte-y-hệt** bản release; mỗi lần chạy `src/run_local.py` kiểm từng file với `MANIFEST.json`
và kiểm `MANIFEST`/`AUTHORIZATION`/`config` với `RELEASE_CARD.json`. Các sai khác chỉ nằm ở cách khởi chạy và được ghi vào
`ACCEPTANCE_<job>_1GPU.json`:

- **J-DEV-01** 1 GPU: chạy 2 rank DDP thành 2 tiến trình trên cùng một GPU, backend `gloo` (gốc: `nccl`, 2×T4). Giữ nguyên:
  batch toàn cục 16 = 8/rank, BatchNorm thống kê trên 8 mẫu/rank (không SyncBN), `DistributedSampler(seed)` chia shard như cũ,
  seed theo rank, DDP lấy trung bình gradient, buffer BN broadcast từ rank 0. Không dùng gradient accumulation vì BN(16) ≠ 2×BN(8)
  (`tests/test_cpu.py` in ra chênh lệch gradient).
- **J-DEV-02** file args: bỏ `--multiprocessing_distributed`, `--batch_size 16→8` (theo rank; trên Kaggle trainer tự chia 2),
  thêm `--dist_backend gloo`; tuỳ chọn `--resume-freq`.
- **J-DEV-03** `is_primary()` được vá lúc chạy thành `rank == 0` (bản gốc `rank % device_count` khiến cả 2 rank cùng ghi checkpoint khi chỉ có 1 GPU).
- **J-DEV-04** GPU/môi trường khác (A4000/L4). Pin phát hành: torch 2.11.0+cu130, timm 1.0.30; lệch chỉ cảnh báo (WARN) và được ghi lại.
- **J-DEV-05** không có giới hạn phiên 12 h / dataset bàn giao của Kaggle; resume từ `model-latest` cục bộ (cùng logic trainer).
- RNG của worker DataLoader/augment không bit-exact với Kaggle (giống như giữa hai phiên Kaggle).

Đánh giá chính thức: `eval/formal_eval_nyu.py` là bản port của evaluator khoá `formal_eval_c27_31.py` (sha256 `3323be0f…`):
`compute_errors`, tiền xử lý, flip-TTA, PNG round trip uint16, cắt Eigen, mean theo ảnh giữ nguyên logic
(kiểm bằng so sánh AST trong `tests/test_eval_aggregate.py` khi có file gốc). Thay đổi: đường dẫn thành tham số, chỉ giữ arm C0,
chấp nhận receipt `ACCEPTANCE_*_1GPU.json`, lưu thêm giá trị theo ảnh (`*.perimage.npz`).
- **J-DEV-06** dữ liệu train lấy từ `sync.zip` công khai của tác giả BTS thay cho dataset Kaggle. Kiểm 2026-12-04: zip chứa đủ 48.462 file mà danh sách train cần; 1.500 file lấy mẫu trùng kích thước và CRC32 với bản dữ liệu cục bộ của nhóm.

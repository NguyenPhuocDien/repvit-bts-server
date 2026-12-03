# RepViT-BTS: tái lập nhiều seed trên NYU Depth V2

Mã chạy lại mô hình **RepViT-BTS** (encoder RepViT-M1.5 + decoder BTS/LPG) trên một GPU, đánh giá trên tập test chính thức
NYU Depth V2 (654 ảnh) theo đúng giao thức của bài báo, và tổng hợp **trung bình ± độ lệch chuẩn** trên tất cả các seed đã chạy xong.

**Lý do:** phản biện yêu cầu *"Tăng lên tối thiểu 3–5 seed, báo cáo trung bình ± độ lệch chuẩn"*. Bài báo hiện có 2 seed
(20261121, 20261122, huấn luyện trên Kaggle 2×T4). Repository này cho phép chạy thêm 3 seed full-50 epoch
(**20261123, 20261124, 20261125**) trên một server Linux 1 GPU (ví dụ RTX A4000) hoặc Colab L4 → tổng 5 seed.

**Chạy trên server:** xem hướng dẫn từng bước ở [docs/HUONG_DAN_SERVER.md](docs/HUONG_DAN_SERVER.md).

## Cấu trúc

```
configs/jobs.json          danh sách job (seed, run_id, pin SHA của MANIFEST, nhóm main/supplementary)
payloads/<job>/            bản release đóng băng: code, config, list, MANIFEST, RELEASE_CARD (byte-y-hệt, không sửa)
src/run_local.py           runner 1 GPU: kiểm MANIFEST, train (auto-resume), FINAL dev eval, ACCEPTANCE
src/ddp1gpu_launch.py      chạy trainer gốc thành 2 rank DDP (gloo) trên cùng 1 GPU
eval/formal_eval_nyu.py    evaluator chính thức NYU 654 (bản port của evaluator khoá, xem docs/DEVIATIONS.md)
eval/nyu_official/         danh sách test chính thức, splits.mat và script trích xuất của BTS gốc
tools/                     tải trọng số (kiểm SHA), tải dữ liệu NYU train/test, tổng hợp seed
scripts/                   run_seeds.sh (chính), eval_official.sh, run_supplementary.sh
results/official/          kết quả chính thức đã có của seed 20261121/22 (+ theo ảnh của seed 21)
results/reference/         BTS DenseNet-161 chấm lại bằng cùng giao thức (trung bình + theo ảnh)
notebooks/colab_train.ipynb  chạy trên Colab
docs/                      quy tắc báo cáo seed, các sai khác so với công thức gốc
tests/                     kiểm tra trên CPU
```

## Yêu cầu

- Linux, 1 GPU NVIDIA, Python ≥ 3.10. Pin của bản phát hành: `torch 2.11.0+cu130`, `timm 1.0.30` (khác phiên bản chỉ cảnh báo và được ghi lại).
- **VRAM:** mỗi rank batch 8 ở 416×544 cộng 2 CUDA context trên cùng một GPU. **Chưa đo trên GPU** — chạy smoke test trước
  (`SMOKE_RESULT.json` ghi peak VRAM, steps/s, ETA). Nếu OOM thì **không giảm batch** (đổi giao thức), hãy dùng GPU ≥ 16 GB.
- Không có thời gian huấn luyện ước tính sẵn: smoke test sẽ đo trên máy của bạn.
- Dung lượng: dữ liệu NYU train (`sync.zip` 6,35 GB), file `nyu_depth_v2_labeled.mat` (~2.8 GB) cho tập test, checkpoint mỗi run.

## 1. Clone (repo private, deploy key)

```bash
ssh-keygen -t ed25519 -f ~/.ssh/repvit_bts_deploy -N ""      # thêm file .pub vào GitHub: Settings > Deploy keys (read-only)
GIT_SSH_COMMAND="ssh -i ~/.ssh/repvit_bts_deploy" git clone git@github.com:NguyenPhuocDien/repvit-bts-server.git
cd repvit-bts-server
```

## 2. Môi trường, trọng số, dữ liệu

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu130   # driver cũ: .../whl/cu128
pip install -r requirements.txt
python tools/fetch_weights.py                    # timm ImageNet weights từ Hugging Face, kiểm SHA-256
# dữ liệu train: sync.zip công khai của tác giả BTS (6,35 GB), không cần tài khoản
bash tools/fetch_nyu.sh ~/nyu_data               # -> ~/nyu_data/sync/sync/...
bash tools/fetch_nyu_test.sh ~/nyu_test          # -> ~/nyu_test/official_splits/test (654 ảnh, quy trình BTS gốc)
```

## 3. Kiểm tra trên CPU (không cần GPU/dữ liệu)

```bash
python tests/test_cpu.py            # MANIFEST/RELEASE_CARD của 7 payload, ghi lại args 1-GPU, launcher 2 rank gloo
python tests/test_eval_aggregate.py # evaluator + tổng hợp tái lập số liệu của bài báo
```

## 4. Huấn luyện các seed thêm

```bash
DATA=~/nyu_data OUT=~/runs nohup bash scripts/run_seeds.sh > run_seeds.log 2>&1 &
tail -f run_seeds.log
```

Mặc định chạy `C0_s20261124 C0_s20261125 C0_s20261123` lần lượt, mỗi job có smoke test (~3 phút) trước.
Một job riêng: `python src/run_local.py --job C0_s20261124 --data ~/nyu_data --out ~/runs [--smoke]`.

**Resume:** chạy lại đúng lệnh cũ; runner nạp `<OUT>/<run_id>/<run_id>/model-latest` (ghi mỗi 1000 step, đổi bằng `--resume-freq N`),
kiểm seed/step/tính hữu hạn rồi tiếp tục; liên tục LR và log được kiểm và ghi vào `LOCAL_SESSIONS.jsonl`.

Đầu ra mỗi run (`<OUT>/<run_id>/`): `SMOKE_RESULT.json` (run `_SMOKE` riêng), `DATA_INTEGRITY.json`, `train_session*.log`,
`<run_id>/model-final-step75750` và `model-final-step75750-ema`, `FINAL_DEV_EVAL.json` (dev, **không** phải số của bài báo),
`ACCEPTANCE_<job>_1GPU.json` (`ACCEPTED_1GPU` hoặc `HOLD`).

## 5. Đánh giá chính thức và tổng hợp

```bash
OUT=~/runs TEST=~/nyu_test/official_splits/test bash scripts/eval_official.sh
```

Với mỗi run đã `ACCEPTED_1GPU`, `eval/formal_eval_nyu.py` chấm FINAL step 75,750 trên 654 ảnh test, các hàng giống Bảng III của bài báo:
`final`, `final_tta`, `ema`, `ema_tta` (**headline NYU của bài báo = `ema_tta`**), ghi `results/official/OFFICIAL_C0_s<seed>.json`
và `.perimage.npz`. Mỗi run chỉ được chấm **một lần** (script từ chối ghi đè).
Sau đó `tools/aggregate_seeds.py` gom **tất cả** seed đã có (không chọn seed), in mean ± SD mẫu (ddof=1) và bootstrap
ghép cặp theo ảnh (10,000 lần, 95% CI, Wilcoxon) so với BTS DenseNet-161 → `results/SEED_AGGREGATE.json`.

Với dữ liệu sẵn có (2 seed), lệnh `python tools/aggregate_seeds.py` cho đúng số trong bài báo:

| Hàng (n = 2) | AbsRel | RMSE | log10 | δ<1.25 |
|---|---|---|---|---|
| final | 0.1097 ± 0.0018 | 0.3847 ± 0.0022 | 0.0466 ± 0.0004 | 0.8868 ± 0.0039 |
| ema_tta (headline) | 0.1089 ± 0.0017 | 0.3834 ± 0.0024 | 0.0464 ± 0.0004 | 0.8881 ± 0.0038 |
| BTS DenseNet-161, plain | 0.1095 | 0.3918 | 0.0469 | 0.8855 |
| BTS DenseNet-161, flip-TTA | 0.1094 | 0.3901 | 0.0467 | 0.8863 |

Quy tắc báo cáo seed (viết trước khi có kết quả seed mới): `docs/SEED_REPORTING_RULE.md`.

## Thí nghiệm bổ sung (không thuộc bảng seed)

- `MBV3_s20261121/22`: đối chứng MobileNetV3-Large-BTS, d15 (19,140 update).
- `ABL2L85_s20261121/22`: ablation bỏ LPG (λ 0.85), d15.

```bash
JOBS="MBV3_s20261121 MBV3_s20261122" DATA=~/nyu_data OUT=~/runs bash scripts/run_supplementary.sh
```

Các job này chỉ có FINAL dev eval (`FINAL_DEV_EVAL.json`), không có bước đánh giá test chính thức trong repo.
Colab: `notebooks/colab_train.ipynb` (mặc định chạy đối chứng MobileNetV3 d15; đổi `JOBS`, secret `GH_TOKEN`; output lưu Google Drive, Run all lại = resume).

## Sai khác so với công thức 2×T4

Tóm tắt (chi tiết: `docs/DEVIATIONS.md`): 2 rank DDP trên 1 GPU với `gloo` thay `nccl` (giữ batch 8/rank, BN trên 8, shard sampler,
seed theo rank); args bỏ `--multiprocessing_distributed`, batch 16→8 theo rank; `is_primary()` = rank 0; GPU/môi trường khác;
không giới hạn phiên 12 h. RNG worker dữ liệu không bit-exact với Kaggle.

## Hạn chế đã biết

- Toàn bộ đường chạy GPU (train 1 GPU, VRAM, tốc độ, evaluator port trên GPU) **chưa được chạy thử trên A4000/L4**; chỉ kiểm trên CPU.
- Seed chạy trên server khác nền tảng với seed 20261121/22 (Kaggle 2×T4); theo `docs/SEED_REPORTING_RULE.md` phải ghi rõ J-DEV-01..05.
- Giá trị theo ảnh chỉ có cho seed 20261121 (hàng `ema`, `ema_tta`); seed 20261122 chưa có nên kiểm định ghép cặp chỉ chạy cho các seed có file `.perimage.npz`.
- `tools/fetch_nyu_test.sh` dùng quy trình trích xuất của BTS gốc; chưa chạy lại trong repo này.
- Các payload chứa tên tài khoản Kaggle trong `AUTHORIZATION.json`/`RELEASE_CARD.json`; giữ nguyên để không phá pin SHA.

## Giấy phép

GPL-3.0 (`LICENSE`), ghi công BTS (Lee et al.) và RepViT (Wang et al.) trong `NOTICE.md`.

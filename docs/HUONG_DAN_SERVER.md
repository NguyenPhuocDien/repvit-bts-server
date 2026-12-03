# Hướng dẫn chạy trên server (Linux, 1 GPU NVIDIA)

## Mục tiêu

Yêu cầu phản biện (1): *"Tăng lên tối thiểu 3–5 seed, báo cáo trung bình ± độ lệch chuẩn"* (NYU Depth V2).

| Seed | Nơi chạy | Ghi chú |
|---|---|---|
| 20261121, 20261122 | Kaggle 2×T4 | đã xong, kết quả ở `results/official/` |
| 20261123 | Kaggle 2×T4 | chạy ở Kaggle |
| 20261124 | Colab L4 (`notebooks/colab_train.ipynb`) | song song với server |
| **20261125** | **server này** | đủ 50 epoch, 75.750 step |

> Logic của repo đã kiểm trên CPU. **Chưa chạy thử trên GPU thật hay trên server Linux.**
> Bước smoke (mục 5) là phép kiểm đầu tiên; nếu có lỗi, gửi lại `~/run_seeds.log`.

## 0. Dữ liệu cần có: chỉ NYU theo bố cục BTS gốc

| Tập | Có phải tải thêm? | Nằm ở đâu |
|---|---|---|
| Train (24.231 cặp ảnh) | Không | thư mục `sync/` |
| Dev (3.820 cặp ảnh, 41 cảnh) | **Không** | **nằm sẵn trong `sync/`**; danh sách ảnh đã có trong repo |
| Test chính thức (654 ảnh) | Không | thư mục `official_splits/test/` |
| KITTI | Không dùng | yêu cầu này chỉ trên NYU |

```
nyu_depth_v2/
├── sync/                      <- NYU_TRAIN
│   ├── basement_0001a/
│   │   ├── rgb_00000.jpg
│   │   └── sync_depth_00000.png
│   ├── kitchen_0028b/
│   └── ...
└── official_splits/
    └── test/                  <- NYU_TEST
        ├── bathroom/
        │   ├── rgb_00045.jpg
        │   └── sync_depth_00045.png
        └── ...
```

Về tập dev: với các seed đủ 50 epoch, dev là một phần của danh sách train, chỉ để theo dõi sau khi train,
**không phải số báo cáo**. Số báo cáo là trên 654 ảnh test (mục 8).

## 1. Chuẩn bị server

```bash
nvidia-smi               # tên GPU, VRAM, phiên bản driver
df -h ~                  # nên còn khoảng 20 GB trống (ước tính: môi trường + checkpoint)
python3 --version        # >= 3.10
```

Cài công cụ nếu thiếu (Ubuntu/Debian):

```bash
sudo apt update && sudo apt install -y git tmux python3-venv
```

Server cần ra được Internet (cài PyTorch, tải trọng số ImageNet từ Hugging Face). Không cần tài khoản hay API key.

## 2. Tải mã nguồn

```bash
cd ~
git clone https://github.com/NguyenPhuocDien/repvit-bts-server.git
cd repvit-bts-server
```

Cập nhật khi repo thay đổi: `git pull`.

## 3. Tìm và kiểm tra dataset

```bash
find / -type d -name "kitchen_0028b" -path "*sync*" 2>/dev/null     # NYU_TRAIN là thư mục cha
find / -type d -path "*official_splits/test" 2>/dev/null            # NYU_TEST
```

Đặt đường dẫn (sửa theo server của bạn):

```bash
export NYU_TRAIN=/duong/dan/nyu_depth_v2/sync
export NYU_TEST=/duong/dan/nyu_depth_v2/official_splits/test
python3 tools/check_data.py --train "$NYU_TRAIN" --test "$NYU_TEST"
```

Phải thấy đúng ba dòng:

```
train: 24231 rows, 48462 files, 0 missing
dev: 3820 rows, 7640 files, 0 missing
test: 654 rows, 1308 files, 0 missing
```

Nếu `missing` khác 0: sai đường dẫn hoặc dataset chưa đủ. Chưa chạy tiếp.

## 4. Chạy seed 20261125

Chạy trong `tmux` để đóng SSH không làm dừng:

```bash
tmux new -s repvit
cd ~/repvit-bts-server
NYU_TRAIN=/duong/dan/nyu_depth_v2/sync OUT=~/runs JOBS="C0_s20261125" \
  bash scripts/run_seeds.sh 2>&1 | tee -a ~/run_seeds.log
```

- Thoát khỏi tmux mà vẫn chạy: `Ctrl+B` rồi `D`. Quay lại: `tmux attach -t repvit`.
- `NYU_TRAIN` phải ghi trong lệnh (biến `export` ở mục 3 không tự có trong phiên tmux đã mở từ trước).

Script tự làm lần lượt:

1. Kiểm dataset, tạo liên kết `~/nyu_data/sync/sync` tới dataset của bạn (không chép, không sửa dữ liệu).
2. Tạo `.venv`, cài PyTorch 2.11.0 và thư viện.
3. Tải trọng số ImageNet của RepViT-M1.5, kiểm SHA-256.
4. Smoke ~3 phút, rồi train đủ 75.750 step và đánh giá dev.

Nếu không chạy Colab, đặt `JOBS="C0_s20261125 C0_s20261124"` để server chạy lần lượt cả hai.

## 5. Xem kết quả smoke (làm ngay sau khi bắt đầu)

```bash
cat ~/runs/*_SMOKE/SMOKE_RESULT.json
```

| Trường | Ý nghĩa |
|---|---|
| `peak_vram_mib` / `gpu_total_mib` | VRAM đã dùng / tổng |
| `steps_per_s` | tốc độ train |
| `eta_hours_full_run` | số giờ dự kiến cho một seed |

## 6. Theo dõi khi đang chạy

```bash
tail -n 20 ~/run_seeds.log
watch -n 10 nvidia-smi
ls ~/runs/RVREF_C27_C0_S20261125_*/
```

Seed xong khi có `ACCEPTANCE_<job>_1GPU.json` ghi `ACCEPTED_1GPU`.

## 7. Dừng và chạy tiếp

Checkpoint `model-latest` được ghi mỗi 1000 step. Sau khi mất điện hoặc dừng tay,
**gõ lại đúng lệnh ở mục 4** là chạy tiếp từ checkpoint.

Dừng tay:

```bash
pkill -f run_seeds.sh; pkill -f run_local.py; pkill -f RVREF_C27
nvidia-smi        # không còn tiến trình python của bạn
```

## 8. Chấm test chính thức và tính trung bình ± độ lệch chuẩn

Sau khi seed đã `ACCEPTED_1GPU`:

```bash
cd ~/repvit-bts-server && . .venv/bin/activate
OUT=~/runs TEST=/duong/dan/nyu_depth_v2/official_splits/test bash scripts/eval_official.sh
```

| File | Nội dung |
|---|---|
| `results/official/OFFICIAL_C0_s<seed>.json` | 9 chỉ số trên 654 ảnh, các hàng `final`, `final_tta`, `ema`, `ema_tta` |
| `results/SEED_AGGREGATE.json` | **mean ± SD** trên mọi seed đã có, kiểm định ghép cặp theo ảnh so với BTS |

- Mỗi run chỉ chấm **một lần**. Headline NYU của bài báo là hàng `ema_tta`.
- Báo cáo **mọi** seed đã chạy xong, không chọn seed theo điểm.
- Nếu một seed chạy cả trên Kaggle lẫn server, theo `docs/SEED_REPORTING_RULE.md`: bản Kaggle là số chính.

Lấy kết quả về máy cá nhân (gõ trên máy cá nhân):

```bash
scp -r user@host:~/repvit-bts-server/results ./server_results
```

Giữ lại thư mục `~/runs` (checkpoint) cho đến khi bài báo hoàn tất.

## 9. Xử lý lỗi

| Hiện tượng | Cách xử lý |
|---|---|
| `check_data.py` báo thiếu | Thư mục train phải chứa **trực tiếp** các thư mục cảnh |
| `... already exists; set DATA to another folder` | Thêm `DATA=~/nyu_link` vào lệnh ở mục 4 |
| `ensurepip is not available` | `sudo apt install -y python3-venv`, xóa `.venv` dở dang rồi chạy lại |
| `CUDA GPU required` | Driver cũ hơn bản cu130: `.venv/bin/pip install --force-reinstall torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128` |
| `CUDA out of memory` | **Không giảm batch** (đổi batch là đổi quy trình). Cần GPU nhiều VRAM hơn |
| `No space left on device` | `df -h`; đổi `OUT` sang ổ còn trống |
| Tải trọng số lỗi | Kiểm kết nối tới huggingface.co rồi chạy lại cùng lệnh |

## 10. Khác biệt so với bản chạy Kaggle

Server dùng 1 GPU thay cho 2×T4: trainer chạy 2 tiến trình DDP trên cùng GPU, giữ batch 16 và BatchNorm trên 8 ảnh.
Chi tiết ở `docs/DEVIATIONS.md`; khi báo cáo seed chạy trên server phải ghi rõ các khác biệt này.

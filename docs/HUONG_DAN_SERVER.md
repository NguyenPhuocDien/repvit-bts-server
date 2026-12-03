# Hướng dẫn chạy trên server (Linux, 1 GPU NVIDIA)

**Yêu cầu phản biện (1):** *"Tăng lên tối thiểu 3–5 seed, báo cáo trung bình ± độ lệch chuẩn"* (NYU).
Bài báo đã có seed 20261121 và 20261122. Server chạy thêm **seed 20261124 và 20261125**, đủ 50 epoch.
Dataset đã có sẵn trên server nên không tải dữ liệu, không cần tài khoản hay API key.

> Logic đã kiểm trên CPU; **chưa chạy thử trên GPU thật**. Bước smoke (~3 phút) là phép kiểm đầu tiên.

## 1. Cấp quyền đọc repository (repo private)

```bash
ssh-keygen -t ed25519 -f ~/.ssh/repvit_bts_deploy -N ""
cat ~/.ssh/repvit_bts_deploy.pub
```

Mở <https://github.com/NguyenPhuocDien/repvit-bts-server/settings/keys> → **Add deploy key** → dán dòng vừa in →
**không** tick *Allow write access* → **Add key**.

## 2. Tải mã nguồn

```bash
cd ~
GIT_SSH_COMMAND="ssh -i ~/.ssh/repvit_bts_deploy" git clone git@github.com:NguyenPhuocDien/repvit-bts-server.git
cd repvit-bts-server
git config core.sshCommand "ssh -i ~/.ssh/repvit_bts_deploy"
```

## 3. Trỏ tới dataset có sẵn

Tìm hai thư mục trên server:

- **train**: thư mục chứa trực tiếp các thư mục cảnh (`basement_0001a/`, `kitchen_0028b/`, …) với `rgb_*.jpg`, `sync_depth_*.png`.
- **test**: thư mục `official_splits/test` (654 ảnh test chính thức).

```bash
find / -type d -name "kitchen_0028b" 2>/dev/null        # thư mục cha của kết quả này là thư mục train
find / -type d -path "*official_splits/test" 2>/dev/null
```

Đặt đường dẫn (sửa cho đúng server của bạn) và kiểm tra đủ file:

```bash
export NYU_TRAIN=/duong/dan/nyu_depth_v2/sync
export NYU_TEST=/duong/dan/nyu_depth_v2/official_splits/test
python3 tools/check_data.py --train "$NYU_TRAIN" --test "$NYU_TEST"
```

Kết quả đúng: `train: 24231 rows ... 0 missing` và `test: 654 rows ... 0 missing`.

## 4. Chạy 2 seed

```bash
nvidia-smi && df -h ~
tmux new -s repvit
NYU_TRAIN=/duong/dan/nyu_depth_v2/sync OUT=~/runs JOBS="C0_s20261124 C0_s20261125" \
  bash scripts/run_seeds.sh 2>&1 | tee -a ~/run_seeds.log
```

Thoát tmux mà vẫn chạy: `Ctrl+B` rồi `D`. Quay lại: `tmux attach -t repvit`.

Script tự tạo `.venv`, cài PyTorch và thư viện, tải trọng số ImageNet của RepViT (kiểm SHA-256),
tạo liên kết tới dataset của bạn (không chép, không sửa dữ liệu), chạy smoke rồi train lần lượt hai seed.

Thiếu công cụ (Ubuntu/Debian): `sudo apt update && sudo apt install -y git tmux python3-venv`.

## 5. Theo dõi

```bash
cat ~/runs/*_SMOKE/SMOKE_RESULT.json     # peak_vram_mib, gpu_total_mib, eta_hours_full_run
tail -n 20 ~/run_seeds.log
watch -n 10 nvidia-smi
```

Mỗi seed xong ở step 75.750 và ghi `ACCEPTANCE_<job>_1GPU.json` (`ACCEPTED_1GPU` là đạt).

## 6. Dừng và chạy tiếp

Checkpoint `model-latest` được ghi mỗi 1000 step. **Gõ lại đúng lệnh ở mục 4** là chạy tiếp.

Dừng tay: `pkill -f run_seeds.sh; pkill -f run_local.py; pkill -f RVREF_C27`

## 7. Chấm test chính thức và tính trung bình ± độ lệch chuẩn

```bash
cd ~/repvit-bts-server && . .venv/bin/activate
OUT=~/runs TEST=/duong/dan/nyu_depth_v2/official_splits/test bash scripts/eval_official.sh
```

- `results/official/OFFICIAL_C0_s<seed>.json`: chín chỉ số trên 654 ảnh test.
- `results/SEED_AGGREGATE.json`: **mean ± SD trên mọi seed đã xong** và kiểm định ghép cặp theo ảnh so với BTS.

Mỗi run chỉ chấm **một lần**. Báo cáo mọi seed đã chạy xong, không chọn seed (`docs/SEED_REPORTING_RULE.md`).

Lấy kết quả về (gõ trên máy cá nhân): `scp -r user@host:~/repvit-bts-server/results ./server_results`

## 8. Xử lý lỗi

| Hiện tượng | Cách xử lý |
|---|---|
| `Permission denied (publickey)` | Kiểm deploy key đã thêm đúng repo; lệnh clone phải có `GIT_SSH_COMMAND` |
| `check_data.py` báo thiếu | Sai thư mục, hoặc dataset chưa đủ; thư mục train phải chứa trực tiếp các thư mục cảnh |
| `CUDA GPU required` | `.venv/bin/pip install --force-reinstall torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128` |
| `CUDA out of memory` | **Không giảm batch** (đổi batch là đổi quy trình). Cần GPU nhiều VRAM hơn |
| `No space left on device` | `df -h`; đổi `OUT` sang ổ còn trống |

## Nếu server chưa có dữ liệu

Bỏ `NYU_TRAIN` ở mục 4: script tự tải `sync.zip` (6,35 GB, bản công khai của tác giả BTS).
Tập test: `bash tools/fetch_nyu_test.sh ~/nyu_test`.

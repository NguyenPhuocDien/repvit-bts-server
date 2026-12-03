# NOTICE

Repository này được phân phối theo **GNU GPL v3.0** (xem `LICENSE`) vì chứa mã dẫn xuất từ BTS.

## Mã và dữ liệu bên thứ ba

| Thành phần | Nguồn | Giấy phép |
|---|---|---|
| Kiến trúc BTS, trainer/dataloader gốc (đã sửa) trong `payloads/*/code/`, `eval/nyu_official/extract_official_train_test_set_from_mat.py`, `eval/nyu_official/splits.mat`, danh sách test `nyudepthv2_test_files_with_gt.txt` | J. H. Lee, M.-K. Han, D. W. Ko, I. H. Suh, *From Big to Small: Multi-Scale Local Planar Guidance for Monocular Depth Estimation*, arXiv:1907.10326; https://github.com/cleinc/bts | GPL-3.0 (Copyright (C) 2019 Jin Han Lee) |
| Encoder RepViT-M1.5 (`timm/repvit_m1_5.dist_450e_in1k`) | A. Wang et al., *RepViT: Revisiting Mobile CNN From ViT Perspective*, CVPR 2024; https://github.com/THU-MIG/RepViT; trọng số qua `timm` / Hugging Face | Apache-2.0 |
| MobileNetV3-Large (`timm/mobilenetv3_large_100.ra_in1k`, chỉ thí nghiệm bổ sung) | `timm` (R. Wightman) | Apache-2.0 |
| Checkpoint BTS DenseNet-161 (chỉ dùng để chấm lại; kết quả trong `results/reference/`) | cleinc/bts | GPL-3.0 |
| NYU Depth V2 | N. Silberman et al., ECCV 2012 | theo điều khoản của bộ dữ liệu; không phân phối lại ở đây |

Trọng số, checkpoint và dữ liệu **không** có trong repository; các script tải về và kiểm SHA-256.

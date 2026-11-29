# Ghi chú 2026-11-29: CODA — chạy lại Bảng 1 (NTU Xsub, ZSL + GZSL) trên máy local

Mô hình: **CODA** = `gf_arb` trong [run_cr.py](../concept_map/run_cr.py) (Centered CLIP + 6 axis heads + Concept-Grounded VAE + Uncertainty-Gated Differential Top-K Arbitration, α = 0.05, K = 5, τ = 0.15, γ_GZSL = 0.25). Chạy trên **RTX 5090** (env `reason`), seed 1, giao thức của Flora: Phase 1 1000 iter, Phase 2 1001–1200, đánh giá mỗi 10 iter (20 lần). ZSL = `best` trên unseen; GZSL = checkpoint có H cao nhất ở `calibration_factor` cố định của config Flora (sweep cal/γ trong log là chọn trên test, không báo cáo). So với số Flora/PRIZM đã công bố, không chạy lại Flora.

Lệnh: `python zeroshot/concept_map/run_table1.py [--settings ZSL|GZSL] [--splits ...] [--jobs 2] [--resume]` → `concept_map/runs/table1.md`, `table1.tex`. Log từng run: `concept_map/runs/_jobs/`.

## 1. ZSL (seed 1, best, %)

| Split | Flora | PRIZM | **CODA** | Δ Flora | Δ PRIZM | Flora† | PRIZM† | **CODA†** | Δ Flora† | Δ PRIZM† |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 55/5 | 85.8 | 85.1 | 85.82 | 0.0 | +0.7 | 86.3 | 85.3 | 85.25 | −1.1 | 0.0 |
| 48/12 | 61.5 | 63.8 | **65.79** | +4.3 | +2.0 | 65.3 | 64.7 | 63.49 | −1.8 | −1.2 |
| 110/10 | 80.7 | 80.6 | 80.56 | −0.1 | 0.0 | 79.6 | 81.4 | **81.84** | +2.2 | +0.4 |
| 96/24 | 64.1 | 67.0 | **69.98** | +5.9 | +3.0 | 66.4 | 66.8 | 67.63 | +1.2 | +0.8 |
| TB | 73.0 | 74.1 | **75.5** | +2.5 | +1.4 | 74.4 | 74.5 | 74.6 | +0.2 | +0.1 |

- Với STAR, phần tăng nằm ở 48/12 và 96/24 (split nhiều lớp unseen); 55/5 và 110/10 ngang Flora.
- Với SynSE, trung bình chỉ ngang Flora† / PRIZM†: thắng 110/10 và 96/24, thua 55/5 và 48/12.
- **Quy ước so sánh:** mọi bảng so với số Flora **trên paper**, không dùng Flora chạy lại (theo yêu cầu 29/11). Để tham khảo nội bộ, 4 run Flora gốc đã lỡ chạy trên máy này (`runs/star/flora/`, STAR ZSL): 84.65 / 61.53 / 78.23 / 66.45 — 96/24 cao hơn paper (64.1), nên phần tăng +5.9 của CODA ở 96/24 chỉ còn +3.5 nếu so cùng máy. Không đưa vào bài.

## 2. GZSL (seed 1, S / U / H tại checkpoint H cao nhất, %)

| Split | Flora | PRIZM | **CODA** | Flora† | PRIZM† | **CODA†** |
|---|---|---|---|---|---|---|
| 55/5 | 77.7 / 75.6 / 76.6 | 78.0 / 74.4 / 76.2 | 76.37 / 75.80 / 76.09 | 75.9 / 78.8 / 77.4 | 78.3 / 74.0 / 76.1 | 75.47 / 74.93 / 75.20 |
| 48/12 | 66.9 / 49.0 / 56.6 | 70.8 / 49.7 / 58.4 | 70.70 / 52.11 / **60.00** | 63.7 / 57.5 / 60.5 | 68.4 / 52.3 / 59.3 | 70.87 / 51.93 / 59.94 |
| 110/10 | 59.8 / 70.5 / 64.7 | 59.6 / 72.4 / 65.4 | 56.77 / 74.58 / 64.47 | 66.2 / 66.0 / 66.1 | 62.9 / 72.9 / 67.5 | đang chạy |
| 96/24 | 53.7 / 52.2 / 52.9 | 50.5 / 61.6 / 55.5 | 49.46 / 62.66 / **55.28** | 55.9 / 50.7 / 53.2 | 53.1 / 53.8 / 53.4 | đang chạy |

- 48/12: H +3.4 so với Flora (STAR), chủ yếu nhờ U (52.1 vs 49.0); CODA† có S cao nhất bảng (70.9) nhưng H vẫn dưới Flora† 0.6.
- 55/5: CODA **thua** cả Flora và PRIZM về H (STAR −0.5 so với Flora; SynSE −2.2 so với Flora†).
- NTU-120 STAR (xong 12:27, 145 phút/run khi 2 run song song): U cao nhất bảng ở cả hai split (74.6 / 62.7); 96/24 H 55.3 cao nhất bảng (+2.4 so với Flora, −0.2 so với PRIZM); 110/10 H 64.5, dưới Flora 0.2 và PRIZM 0.9 vì S chỉ 56.8. H tốt nhất đạt từ lần đánh giá 8–9 (iter 1080/1090) rồi không tăng. Đánh đổi S lấy U giống PRIZM nhưng mạnh hơn.
- SynSE NTU-120 bắt đầu 12:27, dự kiến xong ≈ 14:55.

## 2b. ZSL các bảng khác (cập nhật 13:20, chỉ run đã xong; đã đưa vào main.tex)

Ablation thành phần (STAR, ZSL best, seed 1):

| Biến thể | 55/5 | 48/12 | 110/10 | 96/24 | TB |
|---|---:|---:|---:|---:|---:|
| Flora (paper) | 85.8 | 61.5 | 80.7 | 64.1 | 73.0 |
| Không centering, không axis heads (`gf_uncentered`) | 85.16 | **66.45** | 79.78 | 69.65 | 75.26 |
| − axis group heads (`gf_no_group`) | 85.53 | 65.66 | 80.35 | **70.02** | 75.39 |
| − Concept-Grounded VAE (`gf_novae`) | 85.53 | 62.99 | 80.09 | 69.03 | 74.41 |
| − uncertainty gate (`gf_nogate`) | 85.82 | 66.06 | 80.28 | **70.41** | **75.64** |
| − VAE và − arbitration (`gf_novae`, a = 0) ≈ Flora | 85.16 | 61.29 | 78.61 | 66.91 | 72.99 |
| CODA không arbitration (a = 0, cùng run gf_arb) | **85.89** | 64.42 | 79.43 | 68.21 | 74.49 |
| **CODA đầy đủ** | 85.82 | 65.79 | **80.56** | 69.98 | **75.54** |

- Arbitration: +1.1 đến +1.8 trên 48/12, 110/10, 96/24; ngang trên 55/5.
- Concept-Grounded VAE đóng góp rõ nhất trên 48/12 (−2.8 khi bỏ), −1.1 TB.
- `gf_novae` với a = 0 = Flora (Phase 1 giống Flora, nhánh concept chạy RNG riêng): 72.99 TB, khớp Flora paper 73.0 và 4 run Flora chạy lại (lệch 0.2–0.5) → dùng làm mốc cùng máy mà không cần chạy Flora.
- **Uncertainty gate không giúp**: bỏ gate TB 75.64 > đầy đủ 75.54.
- **Centering và axis heads gần như không giúp**: bỏ cả hai chỉ kém 0.28 điểm TB, và trên 48/12 bản không centering còn cao hơn (66.45 vs 65.79). Chênh lệch nằm trong mức nhiễu một seed (≈ 0.15–0.5), cần thêm seed trước khi viết thành đóng góp.

Low-shot (SynSE, ZSL, seed 1; Flora/PRIZM theo PRIZMFlora_RESULTS.md):

| Tỉ lệ | Flora | PRIZM | **CODA** (55/5 / 48/12 / 110/10 / 96/24) |
|---|---:|---:|---|
| 1% | 66.2 | 69.0 | **71.0** (81.0 / 59.5 / 80.5 / 63.1) |
| 5% | 71.2 | 74.1 | 74.0 (85.1 / 62.9 / 81.3 / 66.8) |
| 10% | 71.4 | 74.4 | **75.1** (84.3 / 64.3 / 82.7 / 69.3) |
| 50% | 71.2 | 74.3 | **75.2** (85.4 / 64.8 / 82.2 / 68.5) |

CODA vượt rõ ở 1 % (+4.8 so với Flora, +2.0 so với PRIZM; mạnh nhất ở 48/12 và 96/24); 5 % ngang PRIZM; 10 % và 50 % hơn PRIZM 0.7–0.9. Thua Flora ở mọi tỉ lệ trên 55/5 (−0.2 đến −1.8).

GZSL — ablation γ (cùng run, H tốt nhất khi tắt concept margin, calibration cố định): STAR 77.3 / 58.2 / 65.4 / 55.5, SynSE 76.5 / 57.8 (55/5, 48/12, 110/10, 96/24). Concept margin γ = 0.25 chỉ giúp 48/12, **làm giảm H ở 4/6 split** (55/5 −1.2, 110/10 −0.9, 96/24 −0.2, SynSE 55/5 −1.3) → cần xem lại thành phần này.

`collect_results.py` / `run_cr.py` sửa lúc 13:02: chỉ đọc run đã xong (trước đó bảng lấy cả số dở dang của run đang chạy).

**main.tex (13:20)**: thêm Section Low-Shot Training (Bảng `tab:lowshot`, các phương pháp khác lấy từ Flora, không có PRIZM), Ablation Studies (Bảng `tab:ablation` và `tab:gamma`). Phần chữ nói rõ centering / axis adapters / gate đóng góp ≤ 0.3 điểm và concept margin giảm H ở 4/6 split. Ghi chú TODO trong main.tex: danh sách đóng góp ở Introduction vẫn coi các thành phần này là chính, cần xem lại sau khi có nhiều seed.

## 2c. Các giao thức khác (ZSL xong 13:50; đã đưa vào main.tex — Section "Other Protocols")

Theo yêu cầu 29/11: CODA dùng đúng các **bảng so sánh** của bài PRIZA (PRIZM đổi tên thành PRIZA): `tab:cross`, `tab:pku-basic`, `tab:random`, `tab:hard` (+ `tab:ntu-comparison`, `tab:lowshot`). Dòng baseline chép từ bài PRIZA, bỏ dòng PRIZA, best/second tính lại có CODA. SMIE–STAR không có trong bài PRIZA nên **tắt** (không có kết quả CODA).

| Giao thức | Split | Flora | **CODA** | Δ |
|---|---|---:|---:|---:|
| NTU-60 Xview | 55/5 | 85.2 | 85.54 | +0.3 |
| NTU-60 Xview | 48/12 | 64.9 | **68.39** | +3.5 |
| NTU-120 Xset | 110/10 | 76.0 | **79.92** | +3.9 |
| NTU-120 Xset | 96/24 | 63.7 | **66.66** | +3.0 |
| PKU Xsub | 46/5 | 79.1 | 76.31 | −2.8 |
| PKU Xsub | 39/12 | 55.4 | 52.28 | −3.1 |
| PKU Xview | 46/5 | 76.3 | 73.70 | −2.6 |
| PKU Xview | 39/12 | 58.7 | **61.29** | +2.6 |
| PURLS | 40/20 | 31.1 | **35.46** | +4.4 |
| PURLS | 30/30 | 35.7 | 34.80 | −0.9 |
| PURLS | 80/40 | 40.1 | **42.50** | +2.4 |
| PURLS | 60/60 | 29.0 | 29.05 | +0.05 |
| SA-DVAE (TB 3 split) | NTU-60 55/5 | 88.6 | 86.86 (83.52 / 94.39 / 82.67) | −1.7 |
| SA-DVAE | NTU-120 110/10 | 71.2 | **71.66** (71.26 / 71.41 / 72.31) | +0.5 |
| SA-DVAE | PKU 46/5 | 71.6 | 68.39 (52.74 / 72.05 / 80.39) | −3.2 |

- Xview/Xset: CODA hơn Flora cả 4 split, best ZSL trên 48/12, 110/10, 96/24.
- **PKU yếu**: thua Flora 3/4 split basic và SA-DVAE PKU. Concept PKU chép từ NTU-120 — có thể là nguyên nhân (cần xem lại annotation PKU).
- GZSL Xview/Xset, PKU, SA-DVAE và SynSE Xsub NTU-120: hàng đợi 19 run (`run_jobs.py`, 2 song song, nhanh trước), bắt đầu 13:54 sau khi đủ 61/61 run ZSL.

GZSL đã xong (S / U / H, đã đưa vào main.tex):

| Giao thức | Split | Flora | **CODA** | Δ H |
|---|---|---|---|---:|
| NTU-60 Xview | 55/5 | 82.7 / 76.5 / 79.5 | **83.10 / 77.17 / 80.03** | +0.5 |
| NTU-60 Xview | 48/12 | 75.4 / 50.0 / 60.1 | **75.99** / 54.21 / **63.28** | +3.2 |
| PKU Xsub | 46/5 | 76.0 / 65.9 / 70.6 | 76.29 / 71.08 / **73.60** | +3.0 |
| PKU Xsub | 39/12 | 74.5 / 52.3 / 61.5 | 71.93 / 49.82 / 58.87 | −2.6 |
| PKU Xview | 46/5 | 76.0 / 71.4 / 73.7 | **83.16 / 72.32 / 77.37** | +3.7 |
| PKU Xview | 39/12 | 77.2 / 55.6 / 64.6 | **78.47 / 56.89 / 65.96** | +1.4 |

| SA-DVAE (TB 3 split) | NTU-60 55/5 | H 80.2 | H **80.41** (74.57 / 85.20 / 81.45) | +0.2 |
| SA-DVAE (TB 3 split) | PKU 46/5 | H 59.5 | H 58.98 (49.51 / 58.61 / 68.83) | −0.5 |

- PKU: ZSL yếu nhưng GZSL tốt — best H 3/4 split. Chỉ Xsub 39/12 thua cả ZSL lẫn GZSL.
- 14:56: xong toàn bộ GZSL không phải NTU-120 (12/19). Còn 7 run NTU-120 (Xset 110/96, SA-DVAE 110 ×3, SynSE Xsub 110/96), ≈ 8.5 giờ.
- Còn lại (14:22): SA-DVAE 55/5 ×3, 46/5 ×3 (≈ 35 phút), rồi 7 run NTU-120 (Xset 110/96, SA-DVAE 110 ×3, SynSE Xsub 110/96; ≈ 8.5 giờ với 2 song song).
- Tiếp tục sau khi tắt máy (trong `zeroshot/concept_map`, env `reason`; run xong tự bỏ qua, run dở chạy lại từ đầu):
  `python run_jobs.py --setting GZSL --jobs 2 xview:110 xview:96 sadave:110s1 sadave:110s2 sadave:110s3 synse:110 synse:96`
- Khi xong: điền GZSL Xset 110/96 vào `tab:cross`, H NTU-120 (TB 3 split) vào `tab:random`, GZSL SynSE 110/96 vào `tab:ntu-comparison` (best/second tính lại), rồi `python collect_results.py` để cập nhật `runs/CODA_RESULTS.md`.

## 2d. Trạng thái main.tex (15:00)

| Bảng | Trạng thái |
|---|---|
| `tab:ntu-comparison` | ZSL đủ; GZSL STAR đủ; SynSE 55/5, 48/12 đủ; **thiếu SynSE 110/10, 96/24** |
| `tab:lowshot` | đủ |
| `tab:cross` | ZSL đủ; GZSL Xview đủ; **thiếu Xset 110/10, 96/24** |
| `tab:pku-basic` | đủ |
| `tab:random` | ZSL đủ; H NTU-60, PKU đủ; **thiếu H NTU-120** |
| `tab:hard` | đủ |
| `tab:ablation`, `tab:gamma` | đủ (seed 1) |

Việc mở: Introduction vẫn coi centering / axis adapters / gate / concept margin là đóng góp chính dù ablation cho thấy ≤ 0.3 điểm (có TODO trong main.tex); annotation concept PKU (2 lớp túi quần) cần duyệt; Section concept-inference và Conclusion chưa viết.

## 3. So với số cũ trong manuscript (Colab L4, trước 29/11)

Bảng 1 của [main.tex](../concept_map/manuscript/main.tex) trước đây dùng số chạy trên Colab: ZSL 85.6 / 65.5 / 80.6 / 69.9 (STAR), 85.2 / 64.3 / 82.0 / 68.0 (SynSE); GZSL STAR 55/5 79.6 / 75.7 / **77.6** (ghi chú "evaluated at iteration 1040") và 48/12 71.0 / 50.8 / 59.2 (iteration 1190). Đã thay bằng số của lần chạy này. Thay đổi đáng kể nhất: **55/5 GZSL H 77.6 → 76.1**, từ "cao nhất bảng" thành thấp hơn Flora; câu "consistent gains" trong abstract và đoạn kết quả đã được sửa lại, nêu rõ các split CODA thua (55/5 GZSL, SynSE 48/12 và 55/5 ZSL). Chênh ZSL giữa hai máy ≤ 0.8 điểm.

## 4. Độ lặp lại và thời gian chạy

- Cùng seed, cùng máy: STAR 48/12 ZSL lần chạy thử 65.94 vs chính thức 65.79 → nhiễu ≈ 0.15 điểm ngay cả khi chạy một mình. Chạy song song 2–4 tiến trình lệch ≤ 0.07 so với chạy tuần tự (bản đo nằm ở `zeroshot/Flora/runs_bench/`, có thể xoá).
- ZSL, 8 run: 1 tiến trình 13.1 phút; 2 tiến trình 10.7 phút (×1.2); 4 tiến trình mỗi run chậm 2–3 lần, gần như không lợi thêm. Một run đã dùng gần hết GPU.
- GZSL NTU-60: 13–18 phút/run (2 song song). GZSL NTU-120: ≈ 7.2 phút/lần đánh giá khi 2 run song song (≈ 3.6 phút hiệu dụng, bằng PRIZM chạy một mình) → ≈ 2.4 giờ cho mỗi cặp run. `--eval-class-chunk` 8 hay 16 không đổi tốc độ (nút cổ chai là tính MSE flow cho mọi mẫu × mọi lớp). Không giảm `eval_iter` vì lệch giao thức Flora.

## 5. Thay đổi code hôm nay

- `run_cr.py`: mọi giao thức của PRIZM (`star synse sadave hard xview pku starsmie`), `--low-shot`, variant `flora` (Flora gốc cùng GPU), `--eval-class-chunk`, summary CSV; một run lỗi không dừng cả lưới.
- `trainer_cr.py`: cache CLIP concept ghi nguyên tử (file tạm + rename) để chạy song song an toàn; giá trị không đổi.
- `run_table1.py` + `table1.py`: chạy/dựng Bảng 1, song song `--jobs`. `collect_results.py` + `run_coda_all.ps1` + `CODA_prizm_protocol.ipynb`: toàn bộ các bảng theo kiểu PRIZM.
- `concepts/pku51_concept_annotations.json` (từ `build_pku51_concepts.py`): concept 51 lớp PKU chép từ lớp NTU-120 cùng hành động. Riêng hai lớp túi quần (cùng NTU 25) được Claude thêm concept để tách (put: `inter.object_release_launch`; take out: `dyn.lift_raise_up`; cả hai: `zone.front_workspace`, `inter.single_object_hold`) — **cần duyệt**.

## 6. Việc tiếp theo

1. Chờ GZSL SynSE NTU-120 (≈ 14:55), rồi cập nhật Bảng 1 và đoạn kết quả trong main.tex (STAR NTU-120 đã cập nhật).
2. ZSL các bảng khác (ablation, low-shot, Xview/Xset, PKU, PURLS, SA-DVAE, SMIE–STAR) đang chạy từ 12:30 (2 lane, chỉ `gf_arb` + các biến thể ablation). GZSL SynSE NTU-120 tạm dừng, chạy lại sau.
3. Ablation thành phần (Mục 2 của `run_coda_all.ps1`) và bảng concept AUC cho Section 4.3–4.4 đang để TODO.

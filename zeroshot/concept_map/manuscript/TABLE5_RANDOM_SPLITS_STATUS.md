# Bảng 5 — Random splits SA-DVAE: trạng thái và cách chạy lại

Cập nhật: **05/12/2026** (Asia/Bangkok). Bảng 5 cũ có nhãn LaTeX `tab:random`, dùng ST-GCN features, `--feat sadave`, mô hình `gf_arb`, seed 1. Bảng và đoạn phân tích đã được gỡ khỏi `main.tex` theo yêu cầu; kết quả và log vẫn được giữ.

## 1. Trạng thái khi dừng

- Đã dừng tiến trình GZSL `110s1` (PID 8588) và 6 worker. Đã hủy hàng đợi Bash chờ chạy `110s2`, `110s3` với `--test-batch-size 32`; hàng đợi không tự chạy tiếp.
- `110s1` đã đánh giá đến **iteration 1120**; log cuối bắt đầu train iteration 1130. Chưa có dòng `Best GZSL`, nên chưa được tính là run hoàn tất.
- Lần đánh giá cuối (1120): calibration 0.70, S/U/H = **77.47 / 62.06 / 68.91**; sweep tại cùng iteration chọn calibration 0.60, S/U/H = **73.54 / 73.92 / 73.73**. Đây là số tạm thời, không dùng làm kết quả cuối hoặc trung bình 3 split.
- `110s2`, `110s3` GZSL chưa có run log. Cả 9 run ZSL và 6 run GZSL của NTU-60/PKU đã hoàn tất.
- Cấu hình hiện tại không còn uncertainty gate và concept domain margin; `gf_arb` dùng centered CLIP, 6 axis heads, VAE concept grounding 0.15, alpha 0.05, Top-K 5. Không lấy số từ `OLD_RESULTS_BACKUP.md` để điền cho cấu hình hiện tại.

## 2. Kết quả đã hoàn tất (%)

`H Flora-cal` dùng calibration cố định trong config. `H selected-cal` là số theo `fill_tables.py --cal select` hiện tại, lấy summary calibration sweep (chọn trên test). Giữ rõ hai cách tính này khi báo cáo.

| Task | ZSL best | GZSL H Flora-cal | GZSL H selected-cal | Selected calibration | Trạng thái GZSL |
|---|---:|---:|---:|---:|---|
| 55s1 | 83.66 | 73.51 | 73.51 | 0.50 | Hoàn tất |
| 55s2 | 94.53 | 84.83 | 84.83 | 0.50 | Hoàn tất |
| 55s3 | 82.81 | 82.71 | 82.71 | 0.50 | Hoàn tất |
| 110s1 | 71.65 | — | — | — | Đã dừng, chưa hoàn tất |
| 110s2 | 72.29 | — | — | — | Chưa chạy |
| 110s3 | 72.60 | — | — | — | Chưa chạy |
| 46s1 | 52.74 | 47.25 | 47.25 | 0.45 | Hoàn tất |
| 46s2 | 71.54 | 58.63 | 58.87 | 0.60 | Hoàn tất |
| 46s3 | 80.87 | 68.66 | 68.66 | 0.60 | Hoàn tất |

Dòng CODA trong bảng ngay trước khi gỡ: **87.0 / 80.4 / 72.2 / — / 68.4 / 58.3**, theo thứ tự ZSL/H của NTU-60, NTU-120 và PKU-MMD I. Trung bình H phải lấy từ **3 run hoàn tất** theo cùng cách chọn calibration, không tính H từ S/U đã trung bình. Ba split là ba cách chia lớp, đều dùng seed 1, không phải ba seed huấn luyện.

## 3. Chạy lại phần còn thiếu khi cần

Các lệnh dưới đây chỉ để lưu, chưa được thực thi. Trong PowerShell tại máy local:

```powershell
Set-Location D:\KLTN_Huy\thesis\zeroshot\concept_map
conda activate reason
python run_cr.py --feat sadave --tasks 110s1 110s2 110s3 --seeds 1 --setting GZSL --variants gf_arb --test-batch-size 32 --out-root runs
```

Runner bỏ qua run đã có `Best GZSL` nếu không dùng `--force`. Với run đang dở, `run_cr.py` **xóa thư mục run đó rồi chạy lại từ đầu**; không hỗ trợ resume tại iteration 1130. `110s1` hiện chỉ có `run.log`, không có checkpoint huấn luyện để tiếp tục. Batch size 32 là lựa chọn đã chuẩn bị cho hàng đợi tiếp theo; run bị dừng dùng batch size mặc định của config. Nếu cần giữ nguyên mọi chi tiết cấu hình của run cũ, bỏ `--test-batch-size 32`.

Trước khi chạy lại, có thể giữ bản sao log bị ngắt (dùng đích mới nếu đã tồn tại):

```powershell
Copy-Item -LiteralPath runs\sadave\gf_arb\ntu120_xsub_seen110_unseen10_sadave_split1_GZSL_seed1\run.log -Destination manuscript\TABLE5_110s1_INTERRUPTED_2026-12-05.log
```

Nếu chạy trên Colab L4, dùng môi trường và dữ liệu đã setup trong `CODA_prizm_protocol.ipynb`, rồi chạy:

```python
!python zeroshot/concept_map/run_cr.py --feat sadave --tasks 110s1 110s2 110s3 --seeds 1 --setting GZSL --variants gf_arb --test-batch-size 32 --eval-class-chunk 16 --out-root /content/drive/MyDrive/BaoHuy/zeroshot/concept_map_step1
```

`--out-root` phải trỏ đúng nơi lưu kết quả trên môi trường đang dùng. Khi tổng hợp trên local, cần chép các run Colab về `runs/sadave/gf_arb/` hoặc chỉ định `--out-root` tương ứng cho công cụ tổng hợp.

## 4. Vị trí log và cách đưa bảng trở lại

- Log chính: `runs/sadave/gf_arb/<task>_<ZSL|GZSL>_seed1/run.log`.
- `<task>` gồm `ntu60_xsub_seen55_unseen5_sadave_split1..3`, `ntu120_xsub_seen110_unseen10_sadave_split1..3`, `pku51_xsub_seen46_unseen5_sadave_split1..3`.
- Console log của run bị dừng: `runs/_jobs/gf_arb_sadave_GZSL_110s1.log`.
- `fill_tables.py` đã được chỉnh để bỏ qua bảng vắng cả hai marker; việc cập nhật các bảng còn lại vẫn chạy được và không tự tạo lại Bảng 5.

Khi muốn đưa bảng trở lại:

1. Hoàn tất GZSL `110s1`, `110s2`, `110s3`; kiểm tra có summary `Best GZSL` cho cả ba.
2. Chép khối LaTeX bên dưới vào `main.tex`, sau `% </auto-table tab:pku-basic>` và trước đoạn `Challenging splits`, giữ cả hai marker `auto-table`. LaTeX sẽ tự đánh lại số bảng.
3. Từ thư mục `concept_map`, chạy `python fill_tables.py --dry-run --cal select` để xem số mới, rồi `python fill_tables.py --cal select` để ghi. Công cụ này cập nhật tất cả các bảng còn trong bản thảo. Dùng `--cal flora` nếu chủ đích báo cáo calibration cố định; không trộn hai cách tính.
4. Cập nhật đoạn phân tích được lưu bên dưới theo kết quả cuối; bỏ câu NTU-120 GZSL đang chờ khi đã đủ số. Khôi phục mô tả random splits trong abstract và phần Benchmarks nếu đưa thí nghiệm trở lại bài.

## 5. Bản lưu nguyên văn trước khi gỡ

Khối này lưu bảng cùng các baseline và đoạn phân tích đúng lúc tạm dừng. Các số và câu nói về run đang chờ là trạng thái ngày 05/12/2026, cần cập nhật trước khi đưa lại vào bài.

```latex
\paragraph{Random splits}
Table~\ref{tab:random} averages ZSL accuracy over the three random seen/unseen splits of SA-DVAE~\cite{savae24} with ST-GCN features. CODA gives the best NTU-120 110/10 accuracy (72.2\% vs.\ 71.2\% for Flora), with 71.7\%, 72.3\%, and 72.6\% on the three splits, but is below Flora on NTU-60 55/5 (87.0\% vs.\ 88.6\%) and PKU-MMD I 46/5 (68.4\% vs.\ 71.6\%). The splits differ widely in difficulty: CODA reaches 83.7\%, 94.5\%, and 82.8\% on the NTU-60 splits and 52.7\%, 71.5\%, and 80.9\% on the PKU-MMD I splits. In GZSL, CODA obtains the best average harmonic mean on NTU-60 55/5 (80.4\% vs.\ 80.2\% for Flora) and is 1.2 points below Flora on PKU-MMD I 46/5 (58.3\% vs.\ 59.5\%), with 47.3\%, 58.9\%, and 68.7\% on its three splits. NTU-120 110/10 GZSL results are being completed and are marked with $-$.

% <auto-table tab:random>
\begin{table}[t]
\centering
\caption{Average performance over the three random seen/unseen splits of SA-DVAE~\cite{savae24} with ST-GCN features (ZSL accuracy and GZSL harmonic mean $\mathcal{H}$, \%). Results of the other methods are taken from Flora~\cite{flora26}; CODA uses \texttt{seed=1}. The best and second-best results in each column are marked in \textcolor{red}{red} and \textcolor{blue}{blue}, respectively. Pending runs are marked with $-$.}
\label{tab:random}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{l|cc|cc|cc}
\hline
\multirow{2}{*}{Method} & \multicolumn{2}{c|}{NTU-60 55/5} & \multicolumn{2}{c|}{NTU-120 110/10} & \multicolumn{2}{c}{PKU-MMD I 46/5} \\
& ZSL & GZSL & ZSL & GZSL & ZSL & GZSL \\
\hline
ReViSE~\cite{reVISE17} & 60.9 & 60.3 & 44.9 & 40.3 & 59.3 & 49.8 \\
JPoSE~\cite{jpose19} & 59.4 & 60.1 & 46.7 & 43.7 & 57.2 & 51.6 \\
CADA-VAE~\cite{cadavae19} & 61.8 & 66.4 & 45.2 & 45.6 & 60.7 & 45.8 \\
SynSE~\cite{synse21} & 64.2 & 67.5 & 47.3 & 43.5 & 60.8 & 49.5 \\
SMIE~\cite{smie23} & 65.1 & $-$ & 46.4 & $-$ & 60.8 & $-$ \\
SA-DVAE~\cite{savae24} & 84.2 & 75.3 & 50.7 & 47.5 & 66.5 & 54.7 \\
SCoPLe~\cite{scople25} & 83.7 & 77.7 & 53.3 & \second{54.1} & \second{71.4} & 54.9 \\
TDSM~\cite{tdsm25} & \best{88.9} & $-$ & 69.5 & $-$ & 70.8 & $-$ \\
FS-VAE~\cite{fsvae25} & $-$ & $-$ & $-$ & $-$ & 71.2 & \second{59.0} \\
\textbf{Flora}~\cite{flora26} & \second{88.6} & \second{80.2} & \second{71.2} & \best{63.0} & \best{71.6} & \best{59.5} \\
\hline
\textbf{CODA (Ours)} & 87.0 & \best{80.4} & \best{72.2} & $-$ & 68.4 & 58.3 \\
\hline
\end{tabular}
\end{table}
% </auto-table tab:random>
```

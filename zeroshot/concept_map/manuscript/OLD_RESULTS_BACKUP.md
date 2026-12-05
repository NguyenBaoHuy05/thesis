# CODA Old Results Backup (Pre-Gate-Removal, `tau=0.15`, `gamma=0.25`)

Tài liệu này lưu trữ toàn bộ kết quả thực nghiệm cũ của **CODA** trong `main.tex` trước khi gỡ bỏ **Uncertainty Gate** (`arb_gate_tau=0.15`) và **GZSL Domain Gate** (`gzsl_gamma=0.25`) nhằm dự phòng đối chiếu khi cần.

> **Lưu ý**: Trong các lần chạy cũ trước khi dọn gate:
> - Đa số các bảng dưới đây dùng cấu hình cũ còn Uncertainty Gate (`tau=0.15`) và/hoặc GZSL Domain Gate (`gamma=0.25` hoặc `gamma=0` trong cùng mô hình có `tau=0.15`).
> - Riêng dòng `CODA (Ours)` STAR ZSL trong Bảng 1 trước đây (`85.8 / 66.1 / 80.3 / 70.4`, mean `75.6`) là từ run `gf_nogate`, còn run `gf_arb` gốc có `tau=0.15` đạt `85.8 / 65.8 / 80.6 / 70.0` (mean `75.5`).

---

## Table 1 (`tab:ntu-comparison` — NTU RGB+D 60 & 120 Cross-Subject)

| Method | 55/5 ZSL | 55/5 S | 55/5 U | 55/5 H | 48/12 ZSL | 48/12 S | 48/12 U | 48/12 H | 110/10 ZSL | 110/10 S | 110/10 U | 110/10 H | 96/24 ZSL | 96/24 S | 96/24 U | 96/24 H | Mean ZSL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flora (paper) | 85.8 | 77.7 | 75.6 | 76.6 | 61.5 | 66.9 | 49.0 | 56.6 | 80.7 | 59.8 | 70.5 | 64.7 | 64.1 | 53.7 | 52.2 | 52.9 | 73.0 |
| Flora† (paper) | 86.3 | 75.9 | 78.8 | 77.4 | 65.3 | 63.7 | 57.5 | 60.5 | 79.6 | 66.2 | 66.0 | 66.1 | 66.4 | 55.9 | 50.7 | 53.2 | 74.4 |
| **CODA (Ours)** *(Table 1 cũ)* | 85.8 | 79.2 | 75.6 | 77.3 | 66.1 | 70.8 | 49.5 | 58.2 | 80.3 | 58.8 | 73.7 | 65.4 | 70.4 | 50.8 | 61.0 | 55.5 | 75.6 |
| **CODA (Ours)** *(gf_arb `tau=0.15`)* | 85.8 | — | — | — | 65.8 | — | — | — | 80.6 | — | — | — | 70.0 | — | — | — | 75.5 |
| **CODA (Ours)†** | 85.2 | 77.0 | 76.1 | 76.5 | 63.5 | 71.3 | 48.6 | 57.8 | 81.8 | — | — | — | 67.6 | — | — | — | 74.5 |

---

## Table 2 (`tab:lowshot` — Low-Shot ZSL, SynSE 4s-Shift-GCN)

| Method | 55/5 (1%) | 55/5 (5%) | 55/5 (10%) | 55/5 (50%) | 48/12 (1%) | 48/12 (5%) | 48/12 (10%) | 48/12 (50%) | 110/10 (1%) | 110/10 (5%) | 110/10 (10%) | 110/10 (50%) | 96/24 (1%) | 96/24 (5%) | 96/24 (10%) | 96/24 (50%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flora† | 82.8 | 86.5 | 85.6 | 85.6 | 46.5 | 54.3 | 56.1 | 55.4 | 77.4 | 78.9 | 78.1 | 78.1 | 58.0 | 65.1 | 65.9 | 65.8 |
| **CODA (Ours)†** | 81.0 | 85.1 | 84.3 | 85.4 | 59.5 | 62.9 | 64.3 | 64.8 | 80.5 | 81.3 | 82.7 | 82.2 | 63.1 | 66.8 | 69.3 | 68.5 |

---

## Table 3 (`tab:cross` — NTU-60 Xview & NTU-120 Xset, STAR)

| Method | Xview 55/5 ZSL | Xview 55/5 S | Xview 55/5 U | Xview 55/5 H | Xview 48/12 ZSL | Xview 48/12 S | Xview 48/12 U | Xview 48/12 H | Xset 110/10 ZSL | Xset 110/10 S | Xset 110/10 U | Xset 110/10 H | Xset 96/24 ZSL | Xset 96/24 S | Xset 96/24 U | Xset 96/24 H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flora | 85.2 | 82.7 | 76.5 | 79.5 | 64.9 | 75.4 | 50.0 | 60.1 | 76.0 | 62.8 | 65.1 | 63.9 | 63.7 | 55.4 | 56.3 | 55.9 |
| **CODA (Ours)** | 85.5 | 83.1 | 77.2 | 80.0 | 68.4 | 76.0 | 54.2 | 63.3 | 79.9 | — | — | — | 66.7 | — | — | — |

---

## Table 4 (`tab:pku-basic` — PKU-MMD I Basic Xsub & Xview, STAR)

| Method | Xsub 46/5 ZSL | Xsub 46/5 S | Xsub 46/5 U | Xsub 46/5 H | Xsub 39/12 ZSL | Xsub 39/12 S | Xsub 39/12 U | Xsub 39/12 H | Xview 46/5 ZSL | Xview 46/5 S | Xview 46/5 U | Xview 46/5 H | Xview 39/12 ZSL | Xview 39/12 S | Xview 39/12 U | Xview 39/12 H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flora | 79.1 | 76.0 | 65.9 | 70.6 | 55.4 | 74.5 | 52.3 | 61.5 | 76.3 | 76.0 | 71.4 | 73.7 | 58.7 | 77.2 | 55.6 | 64.6 |
| **CODA (Ours)** | 76.3 | 76.3 | 71.1 | 73.6 | 52.3 | 71.9 | 49.8 | 58.9 | 73.7 | 83.2 | 72.3 | 77.4 | 61.3 | 78.5 | 56.9 | 66.0 |

---

## Table 5 (`tab:random` — Random Splits SA-DVAE, ST-GCN)

| Method | NTU-60 55/5 ZSL | NTU-60 55/5 GZSL (H) | NTU-120 110/10 ZSL | NTU-120 110/10 GZSL (H) | PKU-MMD I 46/5 ZSL | PKU-MMD I 46/5 GZSL (H) |
|---|---:|---:|---:|---:|---:|---:|
| Flora | 88.6 | 80.2 | 71.2 | 63.0 | 71.6 | 59.5 |
| **CODA (Ours)** | 86.9 | 80.4 | 71.7 | — | 68.4 | 59.0 |

---

## Table 6 (`tab:hard` — Challenging PURLS Splits, ZSL)

| Method | NTU-60 40/20 | NTU-60 30/30 | NTU-120 80/40 | NTU-120 60/60 |
|---|---:|---:|---:|---:|
| Flora | 31.1 | 35.7 | 40.1 | 29.0 |
| **CODA (Ours)** | 35.5 | 34.8 | 42.5 | 29.1 |

---

## Table 7 (`tab:ablation` — Component Ablation, STAR ZSL, `seed=1`)

| Variant | 55/5 | 48/12 | 110/10 | 96/24 | Mean |
|---|---:|---:|---:|---:|---:|
| Flora (paper) | 85.8 | 61.5 | 80.7 | 64.1 | 73.0 |
| w/o VAE grounding & arbitration | 85.2 | 61.3 | 78.6 | 66.9 | 73.0 |
| w/o arbitration (alpha = 0) | 85.9 | 64.4 | 79.4 | 68.2 | 74.5 |
| w/o Concept-Grounded VAE | 85.5 | 63.0 | 80.1 | 69.0 | 74.4 |
| w/o uncertainty gate | 85.8 | 66.1 | 80.3 | 70.4 | 75.6 |
| w/o axis adapters (`tau=0.15`) | 85.5 | 65.7 | 80.4 | 70.0 | 75.4 |
| w/o centering & axis adapters (`tau=0.15`) | 85.2 | 66.5 | 79.8 | 69.7 | 75.3 |
| **CODA (full, `tau=0.15`)** | **85.8** | **65.8** | **80.6** | **70.0** | **75.5** |

---

## Table 8 (`tab:gamma` — GZSL Concept Domain Margin, `gamma = 0` vs `gamma = 0.25`)

| Features | Split | `gamma = 0` (S / U / H) | `gamma = 0.25` (S / U / H) |
|---|---|---:|---:|
| STAR | 55/5 | 79.2 / 75.6 / **77.3** | 76.4 / 75.8 / 76.1 |
| STAR | 48/12 | 70.8 / 49.5 / 58.2 | 70.7 / 52.1 / **60.0** |
| STAR | 110/10 | 58.8 / 73.7 / **65.4** | 56.8 / 74.6 / 64.5 |
| STAR | 96/24 | 50.8 / 61.0 / **55.5** | 49.5 / 62.7 / 55.3 |
| SynSE | 55/5 | 77.0 / 76.1 / **76.5** | 75.5 / 74.9 / 75.2 |
| SynSE | 48/12 | 71.3 / 48.6 / 57.8 | 70.9 / 51.9 / **59.9** |

---

## Raw LaTeX CODA Rows (Archived)

```latex
% Table 1 (tab:ntu-comparison)
\textbf{CODA (Ours)} & This work & 85.8 & \best{79.2} & 75.6 & \second{77.3} & \best{66.1} & \second{70.8} & 49.5 & 58.2 & 80.3 & 58.8 & \best{73.7} & \second{65.4} & \best{70.4} & 50.8 & \best{61.0} & \best{55.5} \\
\textbf{CODA (Ours)}$^{\dagger}$ & This work & 85.2 & 77.0 & \second{76.1} & 76.5 & 63.5 & \best{71.3} & 48.6 & 57.8 & \best{81.8} & $-$ & $-$ & $-$ & \second{67.6} & $-$ & $-$ & $-$ \\

% Table 2 (tab:lowshot)
\textbf{CODA (Ours)}$^{\dagger}$ & \second{81.0} & \second{85.1} & \second{84.3} & \second{85.4} & \best{59.5} & \best{62.9} & \best{64.3} & \best{64.8} & \best{80.5} & \best{81.3} & \best{82.7} & \best{82.2} & \best{63.1} & \best{66.8} & \best{69.3} & \best{68.5} \\

% Table 3 (tab:cross)
\textbf{CODA (Ours)} & \second{85.5} & \best{83.1} & \best{77.2} & \best{80.0} & \best{68.4} & \best{76.0} & \second{54.2} & \best{63.3} & \best{79.9} & $-$ & $-$ & $-$ & \best{66.7} & $-$ & $-$ & $-$ \\

% Table 4 (tab:pku-basic)
\textbf{CODA (Ours)} & 76.3 & \second{76.3} & 71.1 & \best{73.6} & \second{52.3} & 71.9 & \second{49.8} & 58.9 & 73.7 & \best{83.2} & \best{72.3} & \best{77.4} & \best{61.3} & \best{78.5} & \best{56.9} & \best{66.0} \\

% Table 5 (tab:random)
\textbf{CODA (Ours)} & 86.9 & \best{80.4} & \best{71.7} & $-$ & 68.4 & \second{59.0} \\

% Table 6 (tab:hard)
\textbf{CODA (Ours)} & \second{35.5} & \second{34.8} & \best{42.5} & \best{29.1} \\

% Table 7 (tab:ablation)
Flora (paper)~\cite{flora26} & 85.8 & 61.5 & 80.7 & 64.1 & 73.0 \\
w/o VAE grounding \& arbitration & 85.2 & 61.3 & 78.6 & 66.9 & 73.0 \\
w/o arbitration ($\alpha = 0$) & 85.9 & 64.4 & 79.4 & 68.2 & 74.5 \\
w/o Concept-Grounded VAE & 85.5 & 63.0 & 80.1 & 69.0 & 74.4 \\
w/o uncertainty gate & 85.8 & 66.1 & 80.3 & 70.4 & 75.6 \\
w/o axis adapters & 85.5 & 65.7 & 80.4 & 70.0 & 75.4 \\
w/o centering \& axis adapters & 85.2 & 66.5 & 79.8 & 69.7 & 75.3 \\
\textbf{CODA (full)} & \textbf{85.8} & \textbf{65.8} & \textbf{80.6} & \textbf{70.0} & \textbf{75.5} \\

% Table 8 (tab:gamma)
\begin{table}[t]
\centering
\caption{Effect of the GZSL concept domain margin (S / U / H, \%, \texttt{seed=1}). $\gamma = 0$ recovers Flora's domain rule inside the same CODA run.}
\label{tab:gamma}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llcc}
\toprule
Features & Split & $\gamma = 0$ & $\gamma = 0.25$ (CODA) \\
\midrule
STAR & 55/5 & 79.2 / 75.6 / \textbf{77.3} & 76.4 / 75.8 / 76.1 \\
STAR & 48/12 & 70.8 / 49.5 / 58.2 & 70.7 / 52.1 / \textbf{60.0} \\
STAR & 110/10 & 58.8 / 73.7 / \textbf{65.4} & 56.8 / 74.6 / 64.5 \\
STAR & 96/24 & 50.8 / 61.0 / \textbf{55.5} & 49.5 / 62.7 / 55.3 \\
SynSE & 55/5 & 77.0 / 76.1 / \textbf{76.5} & 75.5 / 74.9 / 75.2 \\
SynSE & 48/12 & 71.3 / 48.6 / 57.8 & 70.9 / 51.9 / \textbf{59.9} \\
\bottomrule
\end{tabular}
\end{table}
```

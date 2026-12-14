# CS2311 · Kết quả gộp cuối (21/11/2026)

Chạy notebook gộp **TK1 · G v3** (`TK1_G_gop_ket_qua_v3.ipynb`) trên bản giả lập Kaggle, đọc 8 output:

| Thư mục output | Model / lần chạy được giữ sau khi gộp |
|---|---|
| TK03 (C2) | llama3.1-8b × 4 |
| Tk3_c4 (C4) | gemma3-4b × 4, gemma3-12b × 4 (random thiếu 1 bài) |
| TK02 (C1) | qwen2.5-coder-1.5b × 4, qwen2.5-coder-7b × 4 |
| TK02_c3 (C3) | ministral-3-8b × 4, rnj-1-8b × 4 |
| TK05_GPU (E2) | qwen2.5-coder-1.5b-adpo-grpo × 2 (bỏ -adpo-hf vì trùng -hf) |
| Tk5_final (F, thay cho bản F cũ) | gpt-oss-20b × 2, gpt-oss-120b × 2 |
| Tk4_v3 (D v3) | gemma3-4b KB ctrl / KB p̂, qwen2.5-coder-7b KB ctrl / KB p̂ |
| TK01 (E) | qwen2.5-coder-1.5b-hf × 2, qwen2.5-coder-1.5b-grpo × 2 |

Quy tắc gộp: mỗi (model, lần chạy) giữ bản nhiều bài nhất; hoà thì lấy output có nhiều lần chạy đã chấm của model đó. Ô sửa lỗi đã bỏ dòng «python» đầu lời giải và chấm lại 6 lần chạy của qwen2.5-coder-7b (4 của C1, 2 của D v3).

Ngoài notebook, đã chấm thêm hai lần chạy:
- gemma3-12b random (377/378 bài, `--allow_incomplete`): 86.24 / 73.02. Bài thiếu là Mbpp/237 (Ollama báo lặp token), tính là sai.
- qwen2.5-coder-7b baseline của phiên D v3, sau khi bỏ dòng «python»: 82.80 / 71.43. Đây là baseline cùng phiên cho RQ4.

## Ma trận đợt 2 (KB 391 mục, n = 2), MBPP+ Plus

Các cột random, fixed và retrieved là Δ so với baseline, tính bằng điểm %. Trong ngoặc là p của McNemar exact. Dấu * nghĩa là p_Holm < 0,05.

| Model | Baseline base / plus | retrieved | random | fixed | retrieved − random |
|---|---|---|---|---|---|
| qwen2.5-coder 1.5B | 68.5 / 58.2 | +1.3 (0.62) | +1.9 (0.44) | +1.9 (0.34) | −0.5 (0.89) |
| ministral-3:8b | 73.3 / 60.3 | −1.6 (0.51) | −1.1 (0.71) | +5.8 (0.004)* | −0.5 (0.90) |
| llama3.1:8b | 73.8 / 64.0 | −6.6 (0.002)* | −6.9 (<0.001)* | −4.2 (0.017) | +0.3 (1.00) |
| rnj-1:8b | 74.6 / 65.3 | −2.1 (0.35) | −1.1 (0.67) | +1.3 (0.58) | −1.1 (0.68) |
| gemma3:4b | 76.5 / 66.9 | −0.8 (0.77) | +1.1 (0.61) | −0.3 (1.00) | −1.9 (0.36) |
| gpt-oss:20b | 86.5 / 70.1 | +4.8 (0.008), p_Holm 0.087 | — | — | — |
| qwen2.5-coder 7B | 82.5 / 71.2 | −0.8 (0.77) | −0.8 (0.74) | −2.1 (0.26) | 0.0 (1.00) |
| gemma3:12b | 84.4 / 71.4 | +1.9 (0.25) | +1.6 (0.33)† | +1.1 (0.50) | +0.3 (1.00)† |
| gpt-oss:120b | 88.1 / 72.0 | +2.6 (0.16) | — | — | — |

† Lần chạy có 377/378 bài.

- **Tương quan với độ mạnh của model.** Spearman giữa Plus của baseline và Δ retrieved là ρ = +0,57, p hoán vị = 0,12 (n = 9). Δ trung bình ở 4 model mạnh nhất là +2,1 điểm, ở 5 model còn lại là −2,0 điểm.
- **Ví dụ cố định với ministral.** fixed → retrieved của ministral-3:8b là −7,4 điểm, p_Holm = 0,006.

## RQ4: KB theo p̂ so với KB đối chứng (phiên D v3, baseline cùng phiên)

KB được dựng như sau:
1. qwen2.5-coder:7b tự sinh 332 đề.
2. Bỏ 90 đề có test bị sửa.
3. Đo p̂ (4 mẫu/đề) trên 242 đề còn lại. Phân bố p̂: 0 → 33 đề, 0,25 → 13, 0,5 → 8, 0,75 → 19, 1 → 169.
4. KB p̂ gồm 40 đề có 0,25 ≤ p̂ ≤ 0,75. KB ctrl gồm 40 đề lấy ngẫu nhiên trong 242 đề (seed 0), trùng 4 đề với KB p̂.

| Model | baseline | KB ctrl | KB p̂ | ctrl → p̂ |
|---|---|---|---|---|
| gemma3:4b | 75.7 / 66.4 | 75.1 / 65.1 (−1.3; p 0.54) | 76.2 / 64.8 (−1.6; p 0.45) | −0.3 (p 1.00) |
| qwen2.5-coder 7B (model đo p̂) | 82.8 / 71.4 | 82.3 / 69.3 (−2.1; p 0.28) | 84.4 / 72.5 (+1.1; p 0.63) | +3.2 (23 lên / 11 xuống; p 0.058; p_Holm 0.115) |

## RQ5 (không đổi)

```
model gốc   baseline 60.6   retrieved 58.7
sau GRPO    baseline 63.5   retrieved 60.0
GRPO+ADPO   baseline 63.5   retrieved 59.5
Δ_RL = 63.5 − 60.6 = +2.9 (19 lên / 8 xuống; p = 0.052)
Δ_KB = 58.7 − 60.6 = −1.9 (p = 0.41)
tương tác = Δ(GRPO, retrieved) − Δ_RL − Δ_KB = (60.0 − 60.6) − 2.9 − (−1.9) = −1.6
```

## RQ3: rò rỉ

Tính trên 12 model có retrieved. Ở 22 bài có ví dụ gần trùng đề (cosine ≥ 0,9), Δ retrieved trung bình là −7,95 điểm và chỉ 1/12 model tăng. Không thấy dấu hiệu rò rỉ có lợi.

## Độ ổn định khi chạy lại cùng cấu hình (baseline, khác phiên Kaggle)

| Cặp lần chạy | Lời giải khác câu chữ | Bài đổi đúng/sai (Plus) |
|---|---|---|
| gemma3-4b C2 ↔ C4 | 115/378 | 2 |
| gemma3-4b C4 ↔ D | 82/378 | 2 |
| gemma3-4b C2 ↔ D | 104/378 | 0 |
| qwen2.5-coder-7b C1 ↔ D | 55/378 | 3 |

Chạy lại cùng cấu hình lệch tối đa 3 bài, tức ≤ 0,8 điểm.

## File trong thư mục này

- `cs2311_results.zip`: output của notebook gộp (results/ + summary/). Đã thêm các file chấm của gemma3-12b random.
- `bo_sung.zip`: baseline 7B phiên D đã chấm lại, cùng script và số liệu phân tích độc lập (`final_analysis.py`, `final_analysis.json`). Script tự cài lại McNemar và Holm, ra cùng Δ, số bài lật và p như `tools/summarize_matrix.py`.
- Bản đầy đủ của summary: `summary/matrix_summary.md` trong `cs2311_results.zip`.

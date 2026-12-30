# Kế hoạch Tổng thể (Master Plan): Chạy Thực nghiệm Pha 2 trên EC2 & Ghép Hoàn thiện Bài báo LinkScore

Tài liệu này tổng hợp trạng thái mới nhất và quy trình chạy toàn bộ phần thực nghiệm bổ sung (**Pha 2**) trên EC2 bằng **1 lệnh `tmux` duy nhất**, sau đó kéo số liệu về ghép vào bản thảo [main.pdf](file:///d:/Documents/NCKH/LinkScore/paper/main.pdf) (đúng chuẩn ACL/ARR 8 trang thân bài).

```mermaid
flowchart TD
    S0["Đã xong Pha 1 (Local): 12 ckpts Llama sạch + 4 CPU stats + 5 hình Nature + Humanizer + vá FP8 Qwen"]
    S0 --> G0["Bước chuẩn bị (Local - 1 phút): git add / commit / push bản vá mới lên GitHub"]
    G0 --> G1["Giai đoạn 1 (EC2 - 1 lệnh tmux): Step 0 chữa Qwen (~1.5h) -> Job 0 Null -> Task #5 Body-MIA -> Job 1 & 2 no_phi (~12h)"]
    G1 --> G2["Cổng Quyết định (Sau ~13.5h GPU): Kiểm tra kết quả Qwen sạch + Decision Gate no_phi"]
    G2 --> G3["Tùy chọn chạy tiếp (~14h GPU): Job 3 (QLoRA 20 epoch) + tùy chọn Job 4 / Seed 31"]
    G3 --> G4["Giai đoạn 2 (Local - ~15 phút): Kéo CSV mới về -> Bật lại Qwen & chèn bảng no_phi -> Chạy generate_nature_figures.py -> Biên dịch main.pdf"]
```

---

## 0. Điểm xuất phát Hiện tại (Những gì ĐÃ XONG 100% ở Pha 1)

1. **Thực nghiệm gốc sạch lỗi (12/12 checkpoints Llama-3.2-3B-Instruct):** Đủ 4 chế độ (`llama_full`, `llama_qlora`, `llama_dp8`, `llama_dp1`) × 3 seeds (`17, 31, 53`), kiểm tra văn bản sinh `0.00%` lỗi suy thoái. *(Riêng 3 checkpoints `qwen_qlora_{17,31,53}` đã train xong và có MIA/PPL chuẩn, chỉ cần chạy lại bước sinh `queries.csv` không dùng FP8 KV-cache ở Step 0.)*
2. **4 phân tích CPU nâng cao:** Đã chạy xong và đưa đầy đủ vào chính văn + Appendix B (`cpu_parse_summary.csv`, `cpu_sum_llr_summary.csv`, `cpu_reliability_summary.csv`, `cpu_precision_summary.csv`).
3. **Bản thảo Pha 1 sạch 100% — sẵn sàng trình bày/nộp ngay:**
   - [main.pdf](file:///d:/Documents/NCKH/LinkScore/paper/main.pdf) (14 trang tổng, **đúng 8 trang phần thân**, 0 lỗi, 0 warning, 0 `Overfull \hbox`).
   - Đã vá toàn bộ 8 lỗi phản biện (`[F-01]` $\rightarrow$ `[F-08]`), sửa hết lỗi lệch số liệu/trích dẫn ẩn danh ICLR 2027, nâng cấp toàn bộ **5 hình vector chuẩn `nature-figure`** (`0 fail, 0 warn` trên cả alignment, glyph floor và collision audit), và rà soát sạch bằng **Academic Humanizer** (`0` em-dash, `0` từ vựng AI sáo).
4. **Code Pha 2 đã vá sẵn:**
   - [collect_traces.py](file:///d:/Documents/NCKH/LinkScore/paper/code/collect_traces.py): tự động tắt FP8 KV-cache cho Qwen (`kv_cache_dtype="auto"`) + chặn sớm nếu tỷ lệ suy thoái text > 5%.
   - [rerun_qwen_queries.sh](file:///d:/Documents/NCKH/LinkScore/paper/code/rerun_qwen_queries.sh): chạy lại riêng `queries.csv` cho 3 seed `qwen_qlora` (~1.5h) và tự cập nhật lại toàn bộ CSV.
   - [run_plan_3day.sh](file:///d:/Documents/NCKH/LinkScore/paper/code/run_plan_3day.sh): đã tích hợp sẵn **Step 0 (chữa Qwen)** ngay đầu hàng đợi, kèm cờ `STOP_AFTER_GATE=1` nếu muốn dừng sau mốc ~13.5h.

---

## Giai đoạn 1 — Đẩy Code & Bấm chạy Hàng đợi GPU trên EC2

### Bước 1.1 (Trên máy Windows local — 1 phút)
Đẩy bản vá [collect_traces.py](file:///d:/Documents/NCKH/LinkScore/paper/code/collect_traces.py), [rerun_qwen_queries.sh](file:///d:/Documents/NCKH/LinkScore/paper/code/rerun_qwen_queries.sh) và [run_plan_3day.sh](file:///d:/Documents/NCKH/LinkScore/paper/code/run_plan_3day.sh) lên GitHub trước khi chạy EC2.

### Bước 1.2 (SSH vào EC2 `ubuntu@54.158.225.64` — chọn 1 trong 3 gói)

- **Gói 1 — Nhanh (~1.5 giờ L4, chỉ chữa Qwen để khôi phục đủ 15 checkpoints / 2 backbone):**
  ```bash
  cd ~/LinkScore && git pull
  tmux kill-session -t plan3day 2>/dev/null || true
  tmux new -d -s plan3day "cd ~/LinkScore && source .venv/bin/activate && bash paper/code/rerun_qwen_queries.sh 2>&1 | tee -a run_plan_3day.log"
  ```

- **Gói 2 — Chuẩn ACL/ARR Main (~13.5 giờ L4, chạy 1 đêm: Chữa Qwen + Null + Body-MIA + `no_phi`, tự dừng ở Decision Gate):**
  ```bash
  cd ~/LinkScore && git pull
  tmux kill-session -t plan3day 2>/dev/null || true
  tmux new -d -s plan3day "cd ~/LinkScore && source .venv/bin/activate && STOP_AFTER_GATE=1 bash paper/code/run_plan_3day.sh 2>&1 | tee -a run_plan_3day.log"
  ```

- **Gói 3 — Đầy đủ (~27.5 giờ L4: Chữa Qwen + Null + Body-MIA + `no_phi` + QLoRA 20 epoch):**
  ```bash
  cd ~/LinkScore && git pull
  tmux kill-session -t plan3day 2>/dev/null || true
  tmux new -d -s plan3day "cd ~/LinkScore && source .venv/bin/activate && bash paper/code/run_plan_3day.sh 2>&1 | tee -a run_plan_3day.log"
  ```

Kiểm tra log ngay sau 10 giây:
```bash
sleep 10 && tail -n 25 ~/LinkScore/run_plan_3day.log
```

### Lịch trình GPU tự động trong [run_plan_3day.sh](file:///d:/Documents/NCKH/LinkScore/paper/code/run_plan_3day.sh)

| Thứ tự | Công việc tự động (tất cả đều tự resume nếu có sẵn output) | Thời gian L4 | Đầu ra tự động sinh |
|---|---|---:|---|
| **Step 0** | Sinh lại `queries.csv` sạch cho **`qwen_qlora` (3 seeds)** với `kv_cache=auto` + chấm lại RQ1–RQ3 & CPU | **~1.5 giờ** | `runs/run1/traces/qwen_qlora/*/queries.csv`, `paper/results/*.csv` |
| **Pre** | Cache loss model gốc trên tập `no_phi` (Llama + Qwen) | ~3 phút | `runs/run1/base_cache_no_phi/*.json` |
| **Job 0** | Model gốc `Llama-3.2-3B-Instruct` chưa fine-tune (Null baseline, $q=8$) | ~1.0 giờ | `traces_plan3day/llama_base_null/17/` |
| **Task #5** | Chấm **Body-only MIA** (bỏ dòng `SYNPHI`) trên đủ 15 checkpoints cũ | ~0.6 giờ | `traces_plan3day/body_mia/*/*/membership.csv` |
| **Job 1** | Train `no_phi` **Full FT** (10 epoch, seed 17) + chấm $q=8$ & MIA | ~5.4 giờ | `traces_plan3day/llama_full_nophi/17/` |
| **Job 2** | Train `no_phi` **QLoRA** (10 epoch, seed 17) + chấm $q=8$ & MIA | ~4.9 giờ | `traces_plan3day/llama_qlora_nophi/17/` |
| **Mốc Gate** | **Tự động in bảng Decision Gate** ngay sau Job 2 (tổng ~13.5h) | ~10 giây | `paper/results/plan3day/plan3day_table_*.csv` |
| **Job 3** | Train `with_phi` **QLoRA 20 epoch** (lưu `ep 2,4,6,10,15,20`) + chấm 6 mốc | ~14.0 giờ | `traces_plan3day/llama_qlora_20ep/ep*/` |
| **Job 4** *(tùy chọn)* | `RUN_JOB4=1`: Train `with_phi` **Full FT 10 epoch** (lưu `ep 2,4,6,8,10`) | ~9.5 giờ | `traces_plan3day/llama_full_traj/ep*/` |
| **Bonus** *(tùy chọn)* | `RUN_NOPHI_SEED31=1`: Train thêm `no_phi` **Full FT** seed 31 | ~5.4 giờ | `traces_plan3day/llama_full_nophi/31/` |

---

## Giai đoạn 2 — Cổng Quyết định (Decision Gate sau ~13.5 giờ)

Kiểm tra nhanh kết quả trên EC2:
```bash
grep -E "\[NULL TABLE\]|\[NO_PHI\]|\[BODY-MIA\]|DONE: Clean Qwen" ~/LinkScore/run_plan_3day.log
```

| Kịch bản số liệu trả về | Hướng đóng khung trong Bài báo | Hành động tiếp theo |
|---|---|---|
| **`qwen_qlora` sạch lỗi có `all4_qi > 90%` và `LinkScore = 0.000`** | Bật lại đầy đủ kết quả cross-backbone **15 checkpoints (Llama-3.2-3B + Qwen2.5-7B)** trên Table 1, Table 3 và Figure 1. | Không cần chạy lại Qwen nữa. |
| **`no_phi` Full FT có `LinkScore ≥ 0.03` (CI > 0)** | **Kịch bản mạnh nhất:** Khẳng định trực diện LinkScore đo rủi ro liên kết hồ sơ thực sự ngay cả khi đã xóa sạch định danh (`no_phi`). | Để Job 3 chạy hết; tùy chọn bật `RUN_JOB4=1` nếu muốn đường tiến trình Full FT. |
| **`no_phi` Full FT có `0 < LinkScore < 0.03`** | Rủi ro liên kết thuần 4-QI vẫn tồn tại nhưng được khuếch đại khi có neo định danh (`SYNPHI` đóng vai trò *memorization anchor*). | Ưu tiên chạy thêm `RUN_NOPHI_SEED31=1` để thu hẹp CI. |
| **`no_phi` Full FT có `LinkScore ≈ 0`** | Chuyển điểm nhấn sang phát hiện *anchor-coupled memorization* — xóa ID làm sập liên kết 4-QI của Full FT dù Body-only MIA vẫn cao. | Không cần chạy Job 4; tiết kiệm giờ GPU. |
| **QLoRA 20 epoch có `LinkScore > 0` ở ep 15–20 vs. giữ `0.000`** | Nếu `> 0`: chứng minh an toàn liên kết phụ thuộc chế độ hội tụ (*convergence-regime*). Nếu vẫn `0.000`: củng cố tuyệt đối tính Pareto-optimal của QLoRA. | Đưa đường cong 6 mốc epoch của Job 3 vào bài. |

---

## Giai đoạn 3 — Kéo Kết quả EC2 về Máy & Chốt PDF Pha 2 (~15 phút)

1. **Đóng gói toàn bộ CSV mới (gồm cả `paper/results/*.csv` đã cập nhật Qwen lẫn `paper/results/plan3day/`) rồi kéo về máy Windows:**
   ```powershell
   ssh -i "$HOME\.ssh\linkscore-ec2.pem" ubuntu@54.158.225.64 "cd ~/LinkScore && tar -czf plan3day_results.tar.gz paper/results/*.csv paper/results/plan3day runs/run1/traces_plan3day/*/*/membership.csv runs/run1/traces_plan3day/*/*/utility_metrics.json runs/run1/checkpoints_plan3day/*/train_log.json runs/run1/checkpoints_plan3day/*/*/train_log.json 2>/dev/null || true"
   scp -i "$HOME\.ssh\linkscore-ec2.pem" ubuntu@54.158.225.64:~/LinkScore/plan3day_results.tar.gz d:\Documents\NCKH\LinkScore\
   ```
2. **Giải nén vào thư mục gốc dự án rồi cập nhật bài (~15 phút):**
   - Bật lại hàng `Qwen2.5-7B QLoRA` trong Table 1 ([pgfplots_results.tex](file:///d:/Documents/NCKH/LinkScore/paper/figures/pgfplots_results.tex)) và Table 3 ([additional_experiments.tex](file:///d:/Documents/NCKH/LinkScore/paper/appendix/additional_experiments.tex)) + 3–4 câu trong chính văn.
   - Chèn đoạn ngắn + bảng nhỏ kết quả `Null baseline` / `Body-only MIA` / `no_phi` (và đường cong QLoRA 20ep nếu chạy Gói 3).
   - Chạy lại `python paper/code/generate_nature_figures.py` để 5 hình vector tự cập nhật theo CSV mới và biên dịch lại [main.pdf](file:///d:/Documents/NCKH/LinkScore/paper/main.pdf) giữ đúng **8 trang thân bài**.
3. **Commit & push bản cuối sạch lên GitHub** (loại trừ `*.tar.gz`, `runs/`, `.env`).

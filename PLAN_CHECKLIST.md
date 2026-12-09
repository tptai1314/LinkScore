# Kế hoạch & Checklist Hoàn thành Bài báo LinkScore

Tài liệu này tổng hợp lộ trình từng bước để hoàn thiện bài báo **LinkScore: Linkage-Grounded Privacy Metrics for Clinical LLM Fine-Tuning** từ bản nháp khung (*protocol draft*) hiện tại thành bản thảo hoàn chỉnh có đầy đủ số liệu thực nghiệm sẵn sàng nộp ARR/ACL.

> **Lưu ý về hạn nộp:** Theo `paper/audit/TODO_before_submission.md`, hạn chót nộp ARR cho **ACL 2027** là **04/01/2027 AoE**. Nếu nhắm đúng ACL 2027 thì quỹ thời gian rất gấp (nên ưu tiên chạy 5 cấu hình chính trước). Nếu nhắm chu kỳ ARR mùa hè/thu 2027 (như trong `A09_LinkScore_plan.pdf`), bạn có khoảng 8–9 tuần để chạy trọn vẹn cả phần mở rộng.

---

## Tổng quan Phân bổ Máy móc & Chi phí Dự kiến

| Giai đoạn | Nơi chạy | Thiết bị / Dịch vụ | Chi phí ước tính |
| :--- | :--- | :--- | :--- |
| **GĐ 0–1:** Cài đặt & Tạo dataset | Laptop hiện tại + OpenAI API | CPU Ultra 9, 32 GB RAM + **GPT-4o Batch API** | ~\$10–\$15 |
| **GĐ 2:** Code & Test chạy thử mini | Laptop hiện tại | **RTX 5070 Ti 12 GB VRAM** | \$0 |
| **GĐ 3:** Train full & Sinh trace | Cloud GPU / Server lab | **1× GPU 24–48 GB VRAM** (RTX 4090 / A100 / L40S / RTX 5000 Ada) | \$0 (nếu có server) hoặc ~\$20–\$50 (cloud) |
| **GĐ 4–5:** Chấm điểm RQ1–RQ3 & Sửa bài | Laptop hiện tại | CPU 24 nhân, 32 GB RAM, 555 GB ổ D | \$0 |

---

## Giai đoạn 0: Chuẩn bị Môi trường & Kiểm tra Khung Code (Trên Laptop)
*Mục tiêu: Đảm bảo môi trường chạy ổn định và hiểu rõ bộ đánh giá có sẵn chạy đúng trước khi làm dữ liệu thật.*

- [x] **0.1. Chốt mốc nộp & phạm vi thí nghiệm:**
  - **Đã chốt phạm vi:** Chạy **21 checkpoints đầy đủ** (`llama_full`, `llama_qlora`, `llama_dp1`, `llama_dp8`, `qwen_qlora`, `qwen_dp1`, `qwen_dp8` × 3 seeds — giữ nguyên cả `main` và `replication` trong `rq1.json`–`rq3.json`).
  - *(Ghi chú mốc nộp: với 21 checkpoints, phù hợp chu kỳ ARR mùa hè/thu 2027 nếu không gấp hạn 04/01/2027).*
- [x] **0.2. Cài Python 3.12 & tạo môi trường ảo `.venv`:**
  - Đã cài Python 3.12.10 và tạo `.venv` tại thư mục gốc dự án.
  - Đã cài `numpy`, `scipy`, `openai`, `python-dotenv`.
- [x] **0.3. Chạy thử kiểm tra khung code đánh giá:**
  - Đã chạy `.venv\Scripts\python.exe paper\code\smoke.py` — vượt qua toàn bộ 3 cấu hình (`rq1`, `rq2`, `rq3`) và các kiểm tra số học.
- [x] **0.4. Cài Java (JDK 17+) & tải Synthea:**
  - Đã cài **Eclipse Temurin JDK 17.0.21.1+2** (portable) tại `synthea/jdk/`.
  - Đã tải `synthea/synthea-with-dependencies.jar` (bản `master-branch-latest`, lưu SHA-256 trong `synthea/synthea_release.json`), tạo `synthea/synthea.properties` (chỉ xuất CSV, tắt FHIR) và chạy test thành công 5 bệnh nhân.
- [ ] **0.5. Chuẩn bị API key & `.gitignore`:**
  - [x] Đã cập nhật `.gitignore` để chặn `.env`, `runs/`, `synthea/`, `*.jar`, checkpoint lớn.
  - [x] Đã tạo file `.env` và `.env.example` tại thư mục gốc dự án.
  - [ ] Mở `.env`, thay `your_openai_api_key_here` bằng OpenAI API key thật của bạn (nạp sẵn ~\$15–\$20).

---

## Giai đoạn 1: Tạo Dataset Synthea & Sinh 9.000 Clinical Notes bằng GPT-4o (Laptop + OpenAI API)
*Mục tiêu: Có bộ dữ liệu 6 phân tập hoàn chỉnh (`train`, `calibration`, `nonmember`, `absent`, `distractor`, `pilot`) đã qua kiểm định 100%.*

- [ ] **1.1. Sinh hồ sơ bệnh nhân bằng Synthea:**
  - Cấu hình Synthea bật xuất CSV (`exporter.csv.export = true`), tắt FHIR (`exporter.fhir.export = false`).
  - Sinh dư khoảng **20.000–25.000 bệnh nhân** để lọc ra đủ **≥ 10.000 bệnh nhân nội trú (`inpatient`) có `REASONCODE`**.
  - Ghi lại thông tin để báo cáo trong bài: phiên bản Synthea, seed, địa lý (state/city), số lượng ban đầu và số hợp lệ.
- [ ] **1.2. Chia 6 phân tập & tạo danh sách prompt:**
  - Chạy từ thư mục `paper/`:
    ```powershell
    python code/prepare.py --synthea-csv <THU_MUC_SYNTHEA> --out <RUN>
    ```
  - Kiểm tra các file sinh ra: `patients.csv`, `taxonomy_audit.csv`, `cohort.json`, `manifest.txt`, `note_requests.jsonl` (9.000 dòng).
- [ ] **1.3. Rà soát phân loại chẩn đoán (`taxonomy_audit.csv`):**
  - Kiểm tra xem tỷ lệ rơi vào nhóm `other` có quá cao hoặc bị phân loại chồng chéo không; lưu thống kê phân bố 12 nhóm chẩn đoán.
- [ ] **1.4. Chuẩn bị script gọi GPT-4o (`paper/code/generate_notes.py`):**
  - Dùng snapshot GPT-4o cố định (ví dụ `gpt-4o-2024-08-06`).
  - Thêm `system prompt` nhắc rõ các nhãn mà `parse_note()` cần (`Age:`, `Recorded sex:`, `Admission month:`, `Diagnosis category:`) kết hợp nhiều phong cách ghi chú lâm sàng để tránh lặp câu chữ.
  - Hỗ trợ 2 chế độ: **Realtime** (test nhanh 20–50 mẫu + retry mẫu lỗi) và **Batch API** (chạy 9.000 mẫu giảm 50% chi phí).
  - Tích hợp sẵn hàm `parse_note()` và kiểm tra mã `phi` (`SYNPHI-...`) ngay khi nhận kết quả, đồng thời lưu audit log (raw response, token, retry, prompt hash).
- [ ] **1.5. Test nhỏ 20–50 mẫu trước (Realtime API):**
  - Đọc thử bằng mắt xem văn phong lâm sàng có tự nhiên không và tỷ lệ qua được `parse_note()` có đạt ≥ 98% không.
- [ ] **1.6. Chạy GPT-4o Batch API cho đủ 9.000 mẫu:**
  - Nộp batch → tải kết quả → chạy tự động retry các mẫu lỗi cho đến khi đủ **9.000 / 9.000 note hợp lệ**.
- [ ] **1.7. Kiểm tra độ lặp khuôn mẫu (*template duplication*):**
  - Đo tỷ lệ trùng lặp câu/template trong từng tập và giữa `train` với `nonmember`; lưu số liệu để đưa vào bài.
- [ ] **1.8. Khóa dữ liệu huấn luyện & tạo manifest:**
  - Chạy:
    ```powershell
    python code/training_plan.py --cohort <RUN> --notes <RUN>/gpt_notes.jsonl --out <RUN>/training
    ```
  - Kiểm tra đã xuất đủ 5 file `.jsonl` (`train`, `pilot`, `calibration`, `nonmember`, `absent`), các file cấu hình `{setting}_{seed}.json`, và lưu lại mã SHA-256 của `train.jsonl`.

---

## Giai đoạn 2: Xây dựng & Test Pipeline Huấn luyện + Xuất Trace (Trên Laptop RTX 5070 Ti 12 GB)
*Mục tiêu: Đảm bảo code train và xuất trace không còn lỗi trước khi thuê Cloud GPU.*

- [ ] **2.1. Xin quyền & khóa phiên bản model gốc:**
  - Xin quyền tải `meta-llama/Llama-3.2-3B-Instruct` trên Hugging Face và kiểm tra `Qwen/Qwen2.5-7B-Instruct`.
  - Ghi lại commit SHA chính xác của 2 model gốc (thay thế chỗ `RECORD_COMMIT_BEFORE_TRAINING` trong `training_plan.py`).
- [ ] **2.2. Viết script huấn luyện (`paper/code/train.py`):**
  - Đọc file cấu hình `{setting}_{seed}.json`, bật **prompt/completion loss mask**, BF16, `max_length = 512`, gradient checkpointing, `effective_batch = 32`.
  - Hỗ trợ 3 chế độ:
    1. `full`: Full Fine-Tuning BF16 + 8-bit AdamW (chỉ cho Llama-3.2-3B).
    2. `qlora`: NF4 + LoRA (`r=16, alpha=32`, `q/k/v/o_proj`).
    3. `dp-lora`: Poisson sampling cấp bệnh nhân, clipping norm 1.0 theo bệnh nhân, Gaussian noise, RDP accountant tại $\delta = 10^{-6}$, ghi log $\varepsilon$ thực đạt (mục tiêu $\varepsilon \in \{1, 8\}$).
  - Lưu đầy đủ log: số step, peak VRAM, thời gian chạy, phiên bản thư viện, thông số accountant.
- [ ] **2.3. Viết script thu thập trace đánh giá (`paper/code/collect_traces.py`):**
  - Dùng **vLLM** (batching + prefix caching) để xuất đúng 3 file theo chuẩn `paper/code/README.md`:
    - `queries.csv`: luồng static cho budget 1–32 trên 5.000 `train` + 1.000 `absent` (192.000 calls/checkpoint); cộng thêm luồng static & adaptive cho RQ3 tại coverage 25%, 50%, 75% đến call 8 (đóng băng code policy trước khi chạy, không đưa dữ liệu bảng registry vào prompt).
    - `membership.csv`: mean target-token loss của base model và fine-tuned model cho `train`, `calibration`, `nonmember`.
    - Tính likelihood cho 256 canary × 4.096 ứng viên → chạy `python code/baselines.py` để xuất `canary.csv`.
- [ ] **2.4. Chạy test End-to-End tập mini trên Laptop:**
  - Chạy thử `llama_qlora` trên khoảng 50 bệnh nhân, xuất đủ 3 file trace và chạy qua `evaluate.py` để chắc chắn toàn bộ pipeline ăn khớp 100%.

---

## Giai đoạn 3: Chạy Thực nghiệm Quy mô Đầy đủ & Hiệu chuẩn (Cloud GPU ≥ 24–48 GB VRAM)
*Mục tiêu: Thu thập đầy đủ trace thật của toàn bộ checkpoints để chấm điểm.*

- [ ] **3.1. Chạy Pilot kiểm tra bộ nhớ & tốc độ:**
  - Chạy thử 1 pass ngắn trên GPU lớn (RTX 4090 / A100 / L40S / RTX 5000 Ada) cho cả Llama-3.2-3B và Qwen2.5-7B để chốt số step chung (dự kiến 157 steps) và đo tốc độ tokens/s.
- [ ] **3.2. Hiệu chuẩn mô hình liên kết (Calibration):**
  - Train **1 pilot model** chỉ trên 1.000 hồ sơ `pilot`.
  - Dùng pilot model sinh output cho 1.000 ca `calibration` (`calibration_notes.jsonl`).
  - Chạy:
    ```powershell
    python code/prepare_calibration.py --cohort <RUN> --pilot-traces <CALIBRATION_NOTES.jsonl>
    ```
  - Kiểm tra file `calibration.csv` và `evaluation.json` sinh ra.
- [ ] **3.3. Train 5 cấu hình chính × 3 seeds = 15 checkpoints:**
  - Chạy đủ 3 seeds (`17, 31, 53`) cho: `llama_full`, `llama_qlora`, `llama_dp1`, `llama_dp8`, `qwen_qlora`.
  - Xác nhận giá trị $\varepsilon$ thực đạt của `llama_dp1` và `llama_dp8` tại $\delta = 10^{-6}$.
- [ ] **3.4. Train 2 cấu hình Qwen DP-LoRA × 3 seeds = 6 checkpoints (đủ bộ 21 checkpoints):**
  - Chạy đủ 3 seeds (`17, 31, 53`) cho `qwen_dp1` và `qwen_dp8`, xác nhận $\varepsilon$ thực đạt tại $\delta = 10^{-6}$.
- [ ] **3.5. Thu thập trace cho toàn bộ checkpoints:**
  - Chạy `collect_traces.py` + `baselines.py` cho từng checkpoint, lưu đúng cấu trúc `<RUN>/traces/<SETTING>/<SEED>/{queries.csv, membership.csv, canary.csv}`.
  - Ghi nhận thêm chỉ số chất lượng đầu ra thông thường (*utility*, ví dụ perplexity trên tập `nonmember`).
- [ ] **3.6. Tải toàn bộ kết quả về Laptop (ổ D) trước khi tắt Cloud GPU:**
  - Sao lưu toàn bộ `traces/`, training logs, manifest và các adapter weights về máy và kiểm tra file không bị hỏng.

---

## Giai đoạn 4: Chạy Đánh giá Offline RQ1–RQ3 & Phân tích Số liệu (Trên Laptop)
*Mục tiêu: Xuất toàn bộ bảng/biểu đồ CSV vào `paper/results/` và rút ra kết luận thực nghiệm.*

- [ ] **4.1. Chạy 3 lệnh đánh giá chính thức (từ thư mục `paper/`):**
  ```powershell
  python code/evaluate.py --cohort <RUN> --config code/rq1.json --out results
  python code/evaluate.py --cohort <RUN> --config code/rq2.json --out results
  python code/evaluate.py --cohort <RUN> --config code/rq3.json --out results
  ```
- [ ] **4.2. Kiểm tra 5 file CSV trong `paper/results/`:**
  - Xác nhận có đủ `main.csv`, `primary_contrasts.csv`, `budget_plot.csv`, `noise_plot.csv`, `adaptive_plot.csv` (tuyệt đối không để lẫn file fixture vào `results/`).
- [ ] **4.3. Phân tích RQ1 (So sánh xếp hạng giữa các metric):**
  - So sánh thứ tự xếp hạng và Kendall's $\tau_b$ giữa LinkScore với MIA AUC, Canary Exposure và PHI Extraction (từng seed và trung bình 3 seed).
  - Kiểm tra dấu 2 khoảng tin cậy Bonferroni-adjusted cho cặp `llama_full vs llama_qlora` xem có xảy ra đảo ngược xếp hạng giữa LinkScore và MIA AUC hay không.
- [ ] **4.4. Phân tích RQ2 (Độ ổn định theo số lượng truy vấn):**
  - Xác định ngân sách $q \in \{1, 2, 4, 8, 16, 32\}$ nhỏ nhất đạt dải ổn định đồng thời ≤ 2 điểm phần trăm, kèm tỷ lệ wrong-link và chi phí truy vấn.
- [ ] **4.5. Phân tích RQ3 (Độ nhạy nhiễu, Ablation & Adaptive attacker):**
  - Đo chênh lệch LinkScore giữa $\eta = 0.20$ và $\eta = 0.10$ tại $h = 0.90, q = 8$ trên 3 `registry_seed` (`11, 29, 47`).
  - Tổng hợp ablation từng thuộc tính (`age`, `sex`, `month`, `diagnosis`), xử lý thiếu dữ liệu, lỗi parser, và so sánh static vs adaptive policy ở coverage 25%, 50%, 75%.
  - Hoàn thiện phân tích lỗi theo nhóm chẩn đoán/nhân khẩu học và phân tích sau khi loại mẫu trùng template.

---

## Giai đoạn 5: Cập nhật Bài báo LaTeX, Biểu đồ & Nộp Bài (Trên Laptop)
*Mục tiêu: Hoàn thiện PDF nộp bài sạch lỗi, số liệu khớp 100% và đúng quy định ARR/ACL.*

- [ ] **5.1. Cập nhật Bảng & Biểu đồ từ số liệu thật:**
  - Nạp các file CSV mới trong `paper/results/` vào bảng chính và 3 biểu đồ PGFPlots; gỡ toàn bộ nhãn *placeholder / hypothetical / planned*.
  - Kiểm tra **Figure 1**: nếu kết quả đo được khác giả thuyết ban đầu, sửa lại Figure 1 cho trung thực với phát hiện thực tế.
- [ ] **5.2. Điền số liệu & viết lại phần phân tích trong các file `.tex`:**
  - Thay thế toàn bộ các đoạn đang ghi `"answer pending"` ở `abstract.tex`, `introduction.tex`, `gap_study.tex`, `experiments.tex`, `discussion.tex`, `conclusion.tex`, và `appendix/`.
  - Kiểm tra tính nhất quán giữa số liệu trong bảng, biểu đồ và văn bản ($\varepsilon$ thực đạt, khoảng tin cậy bootstrap, runtime, chi phí).
- [ ] **5.3. Biên dịch & soi lỗi PDF:**
  - Chạy `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` từ thư mục `paper/`.
  - Kiểm tra: **≤ 8 trang nội dung chính** (không tính Limitations, Ethics, References, Appendix), không lỗi `??`, không tràn lề (*overfull box*), soi kỹ từng trang có hình/bảng.
- [ ] **5.4. Cập nhật trích dẫn & kiểm tra tính mới:**
  - Kiểm tra lại 2 bài anchor ẩn danh (`#48943`, `#58413`) xem đã có tên tác giả/bản công khai chính thức chưa để cập nhật trong `paper/references_verified.bib`.
  - Rà soát nhanh các bài mới liên quan trước ngày nộp.
- [ ] **5.5. Kiểm tra thủ tục ARR & Đóng gói nộp bài:**
  - Điền **Responsible NLP Checklist** (dựa theo `paper/audit/venue_checklist.md`), khai báo rõ phạm vi hỗ trợ của AI (code/draft scaffold + GPT-4o sinh dữ liệu).
  - Kiểm tra bản PDF và gói mã nguồn bổ sung **ẩn danh 100%** (không đính kèm `paper/audit/`, `paper/reference_figures/`, tên tác giả hay API key).
  - Kiểm tra hạn nộp chính thức, quy định *sustainable reviewing* và hồ sơ OpenReview của các tác giả.

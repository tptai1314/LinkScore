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
- [x] **0.5. Chuẩn bị API key & `.gitignore`:**
  - [x] Đã cập nhật `.gitignore` để chặn `.env`, `runs/`, `synthea/`, `*.jar`, checkpoint lớn.
  - [x] Đã tạo file `.env` và `.env.example` tại thư mục gốc dự án (tích hợp tự đọc `.env` qua `paper/code/env_config.py`).
  - [x] Đã cấu hình OpenRouter API key trong `.env` và hoàn tất sinh 9.000 notes; chỉ còn dán `HF_TOKEN` thật vào `.env` trước khi chạy Cloud GPU.

---

## Giai đoạn 1: Tạo Dataset Synthea & Sinh 9.000 Clinical Notes bằng GPT-4o (Laptop + OpenAI API)
*Mục tiêu: Có bộ dữ liệu 6 phân tập hoàn chỉnh (`train`, `calibration`, `nonmember`, `absent`, `distractor`, `pilot`) đã qua kiểm định 100%.*

- [x] **1.1. Sinh hồ sơ bệnh nhân bằng Synthea:**
  - Cấu hình Synthea bật xuất CSV (`exporter.csv.export = true`), tắt FHIR (`exporter.fhir.export = false`).
  - Đã sinh quần thể Massachusetts đạt **55.990 bệnh nhân đủ chuẩn** (ghi nhận SHA-256 trong `runs/run1/cohort.json` và `synthea/synthea_release.json`).
- [x] **1.2. Chia 6 phân tập & tạo danh sách prompt:**
  - Đã chạy `prepare.py` tạo `runs/run1/` gồm `patients.csv`, `taxonomy_audit.csv`, `cohort.json`, `manifest.txt`, `note_requests.jsonl` (9.000 dòng) với tách biệt 100% ở cấp `patient_id` (đã xác minh cân bằng phân phối $p > 0.05$ và phân tầng $k$-anonymity trong `runs/run1/audit/`).
- [x] **1.3. Rà soát phân loại chẩn đoán (`taxonomy_audit.csv`):**
  - Đã rà soát phân bố 12 nhóm chẩn đoán (112 mã SNOMED) và kiểm định cân bằng `train` vs `nonmember` (`p = 0.7061`).
- [x] **1.4. Chuẩn bị script sinh note (`paper/code/generate_notes.py`):**
  - Đã xây dựng hoàn chỉnh 8 phong cách lâm sàng tự nhiên, xử lý ca sơ sinh/nội trú/cấp cứu nguy cơ cao/trạng thái hành chính, ép dòng `SYNPHI-...` đứng riêng cuối bài và tích hợp hậu kiểm tự động `validate_note()` + `parse_note()`.
- [x] **1.5. Test nhỏ nhiều vòng (20 → 60 → 100 → 200 mẫu mới):**
  - Đã rà soát lâm sàng, loại bỏ lặp khuôn mẫu PMH/disposition và xác nhận tỷ lệ pass 100%.
- [x] **1.6. Sinh đủ 9.000 mẫu (`runs/run1/gpt_notes.jsonl`):**
  - Đã chạy `openai/gpt-6-luna` đạt **9.000 / 9.000 note hợp lệ (100%)** (`18.801.810` tokens, retry rate `11.16%`, `SHA-256: a21f17c3...`).
- [x] **1.7. Kiểm tra Fidelity, Diversity & Near-duplicate chéo tập (`paper/code/audit_dataset.py`):**
  - 100% fidelity trên 4-QI, sinh hiệu & `SYNPHI-...`, 99,98% recall bệnh nền, `0` exact template duplicates, `0` cross-split near-duplicates (`max 5-gram Jaccard = 0.3949`), lưu hồ sơ tái lập tại `runs/run1/audit/dataset_manifest.json`.
- [x] **1.8. Khóa dữ liệu huấn luyện & tạo manifest (`paper/code/training_plan.py`):**
  - Đã xuất song song 2 bản `with_phi` và `no_phi`, tập `utility.jsonl`, 21 file cấu hình `{setting}_{seed}.json` và `training_manifest.json` tại `runs/run1/training/`.

---

## Giai đoạn 2: Xây dựng & Test Pipeline Huấn luyện + Xuất Trace (Trên Laptop RTX 5070 Ti 12 GB)
*Mục tiêu: Đảm bảo code train và xuất trace không còn lỗi trước khi thuê Cloud GPU.*

- [ ] **2.1. Xin quyền & khóa phiên bản model gốc:**
  - Xin quyền tải `meta-llama/Llama-3.2-3B-Instruct` trên Hugging Face, dán `HF_TOKEN` vào `.env` (tất cả script tự đọc qua `env_config.py`).
  - Đã viết `paper/code/pin_revisions.py` — chạy trên Cloud GPU (hoặc CPU khi có `HF_TOKEN`) để tự điền commit SHA vào cả 21 manifest + chạy `audit_dataset.py tokenizer-check`.
- [x] **2.2. Viết script huấn luyện (`paper/code/train.py`):**
  - Đã viết hoàn chỉnh `paper/code/train.py` + `prompts.py` + `env_config.py`: prompt/completion loss mask (`-100`), BF16, `max_length = 512`, gradient checkpointing, hỗ trợ đủ `full` (8-bit AdamW), `qlora` (NF4 + LoRA), `dp-lora` (Poisson sampling cấp bệnh nhân + per-patient global $L_2$ clipping + Opacus RDP accountant tại $\delta = 10^{-6}$), `--pilot`, và đo held-out utility perplexity trên `utility.jsonl`.
- [x] **2.3. Viết script thu thập trace & phân tích bổ sung (`collect_traces.py`, `analyze_extra.py`, `run_cloud_gpu.sh`):**
  - Đã viết `collect_traces.py` (`base-loss`, `membership`, `canary` có Prefix KV-cache, `queries` hỗ trợ vLLM + HF + checkpoint/resume + adaptive policy, `pilot-calibration`), `analyze_extra.py` (phân tầng $k$-anonymity, Privacy–Utility Pareto frontier, subgroup/error breakdown) và `run_cloud_gpu.sh`.
- [x] **2.4. Kiểm thử logic pipeline offline (`paper/code/test_pipeline_offline.py`):**
  - Đã viết & chạy kiểm thử CPU offline toàn chuỗi (`env_config`, `prompts`, loss mask, DP clipping, Prefix KV-cache canary exactness, `prepare_calibration`, `baselines`, `evaluate`, `analyze_extra`). *(Chạy thử 1 checkpoint thật với `STEPS_OVERRIDE=5` ngay khi mở Cloud GPU ở bước 3.1.)*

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

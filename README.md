# LinkScore: Linkage-Grounded Privacy Metrics for Clinical LLM Fine-Tuning

Kho mã nguồn, khung thực nghiệm và bản thảo bài báo (định dạng ACL/ARR 8 trang) cho đề tài **LinkScore (Topic A9)**.

> **Mục đích tài liệu này:** Giải thích toàn diện hệ thống LinkScore là gì, kiến trúc dự án, yêu cầu phần cứng, hướng dẫn cài đặt từ con số 0 trên bất kỳ máy nào (Windows / Linux / Cloud GPU), và toàn bộ quy trình chạy từ sinh dữ liệu đến xuất PDF bài báo.

---

## 1. Hệ thống này là gì?

### Bài toán nghiên cứu
Khi fine-tune mô hình ngôn ngữ lớn (LLM) trên ghi chú lâm sàng (*clinical notes*), các thước đo quyền riêng tư truyền thống như **MIA AUC**, **Canary Exposure**, hay **PHI Extraction** thường mâu thuẫn nhau trong việc xếp hạng phương pháp nào an toàn hơn (anchor `#48943`), và các thước đo dạng *attacker accuracy* có thể bỏ sót tín hiệu thuộc tính vẫn bị rò rỉ (anchor `#58413`). Quan trọng hơn, chúng chưa đo trực tiếp rủi ro mà cơ quan quản lý quan tâm: **khả năng liên kết văn bản mô hình sinh ra với một bệnh nhân thật thông qua sổ đăng ký phụ trợ (*auxiliary registry*)**.

### Giải pháp đề xuất: LinkScore
* **Mô hình đe dọa:** Kẻ tấn công truy vấn LLM đã fine-tune, trích xuất **4 thuộc tính bán định danh** (*quasi-identifiers*) từ văn bản sinh ra:
  1. `age` (tuổi lúc nhập viện, cắt trần tại 90 theo chuẩn HIPAA)
  2. `sex` (giới tính ghi nhận: `female` / `male`)
  3. `month` (tháng nhập viện: 1–12)
  4. `diagnosis` (1 trong 12 nhóm chẩn đoán chuẩn)
* **Thuật toán liên kết:** Chạy mô hình liên kết xác suất **Fellegi–Sunter** đối chiếu với một sổ đăng ký công khai có nhiễu (*noisy auxiliary registry*).
* **Thước đo LinkScore:** Tỷ lệ bệnh nhân được liên kết đúng với xác suất hậu nghiệm **> 0.9**, đi kèm khoảng tin cậy bootstrap theo cặp (*paired bootstrap intervals*).

### 3 Câu hỏi nghiên cứu (RQ1–RQ3)
* **RQ1:** LinkScore có xếp hạng các chế độ fine-tuning (`Full FT`, `QLoRA`, `DP-LoRA` với $\varepsilon \in \{1, 8\}$) khác với MIA AUC, Canary Exposure và PHI Extraction không? (Đo bằng Kendall's $\tau_b$).
* **RQ2:** Cần bao nhiêu lượt truy vấn ($q \in \{1, 2, 4, 8, 16, 32\}$) để ước lượng LinkScore ổn định?
* **RQ3:** LinkScore nhạy cảm như thế nào với nhiễu sổ đăng ký ($\eta \in \{0, 0.05, 0.1, 0.2, 0.4\}$), ngưỡng quyết định ($h \in \{0.5, 0.75, 0.9, 0.95\}$), và kẻ tấn công thích nghi khi chỉ nắm một phần sổ đăng ký (25%, 50%, 75%)?

### Luồng hoạt động tổng thể
```mermaid
flowchart LR
    A["Synthea\n(≥ 10.000 bệnh nhân\ninpatient)"] --> B["prepare.py\n(Chia 6 phân tập +\nnote_requests.jsonl)"]
    B --> C["GPT-4o Batch API\n(Sinh 9.000 notes)"]
    C --> D["training_plan.py\n(Kiểm định parse_note\n+ 21 manifests)"]
    D --> E["GPU Training\n(Llama-3.2-3B &\nQwen2.5-7B, 3 seeds)"]
    E --> F["Trace Collection\n(queries.csv, membership.csv,\ncanary.csv)"]
    F --> G["evaluate.py\n(RQ1, RQ2, RQ3 +\nFellegi-Sunter)"]
    G --> H["paper/results/*.csv\n& main.pdf"]
```

---

## 2. Cấu trúc thư mục dự án

```text
LinkScore/
├── README.md                        # Tài liệu hướng dẫn tổng quan & cài đặt (file này)
├── PLAN_CHECKLIST.md                # Kế hoạch & checklist tiến độ từng bước
├── A09_LinkScore_plan.pdf           # Kế hoạch nghiên cứu gốc (Topic A9)
├── .env.example                     # Mẫu biến môi trường (an toàn để commit)
├── .env                             # [KHÔNG COMMIT] Chứa OPENAI_API_KEY thật
├── .gitignore                       # Chặn .env, .venv/, synthea/, runs/, checkpoint nặng
├── Reference_Papers/                # 2 bài anchor (#48943, #58413) & hướng dẫn đọc
├── .venv/                           # [KHÔNG COMMIT] Môi trường ảo Python 3.12
├── synthea/                         # [KHÔNG COMMIT] JDK 17 portable + Synthea JAR + cấu hình
│   ├── jdk/                         # Eclipse Temurin JDK 17
│   ├── synthea-with-dependencies.jar
│   ├── synthea.properties           # Bật xuất CSV, tắt FHIR
│   └── synthea_release.json         # Lưu tag phiên bản & SHA-256 của Synthea
└── paper/                           # Toàn bộ mã nguồn đánh giá & bản thảo LaTeX
    ├── README.md                    # Hướng dẫn biên dịch bản thảo
    ├── main.tex / main.pdf          # Bản thảo chính (ACL format)
    ├── references_verified.bib      # 42 tài liệu tham khảo đã kiểm định
    ├── sections/ & appendix/        # Nội dung bài báo chia theo mục
    ├── figures/                     # Hình vẽ TikZ/PGFPlots và bảng
    ├── results/                     # Nơi xuất 5 file CSV kết quả thật cho LaTeX
    ├── audit/                       # Báo cáo kiểm định nội bộ & TODO_before_submission.md
    └── code/                        # Khung code xử lý dữ liệu & đánh giá offline
        ├── README.md                # Đặc tả input/output chi tiết của evaluator
        ├── requirements.txt         # Thư viện tối thiểu cho evaluator (numpy, scipy)
        ├── prepare.py               # Lọc Synthea -> 6 phân tập + note_requests.jsonl
        ├── training_plan.py         # Xác minh note -> train.jsonl + 21 config JSON
        ├── prepare_calibration.py   # Tạo calibration.csv & evaluation.json từ pilot
        ├── linkscore.py             # Parser parse_note(), make_registry(), Fellegi-Sunter
        ├── baselines.py             # Tính canary.csv từ loss các ứng viên
        ├── evaluate.py              # Chấm điểm RQ1–RQ3 & xuất CSV vào paper/results/
        ├── rq1.json / rq2.json / rq3.json  # Cấu hình thí nghiệm (21 checkpoints = 7×3 seeds)
        └── smoke.py                 # Kiểm thử nhanh end-to-end không cần GPU/API
```

---

## 3. Yêu cầu phần cứng & Phân tách máy chạy

Dự án có thể tách làm **2 vai trò máy** để tối ưu chi phí:

| Vai trò máy | Cấu hình tối thiểu / khuyến nghị | Những việc chạy trên máy này |
| :--- | :--- | :--- |
| **1. Máy cá nhân (Laptop / PC)**<br>*(kể cả máy 4 GB VRAM hoặc chỉ có CPU)* | • CPU: ≥ 4–8 nhân (khuyên nhiều nhân)<br>• RAM: **≥ 16 GB** (khuyên **32 GB**)<br>• Ổ cứng trống: **≥ 50 GB**<br>• GPU: không bắt buộc (nếu có **12 GB VRAM** thì chạy test được `llama_qlora`, `llama_dp`, `qwen_qlora` cỡ nhỏ) | • Chạy Synthea + `prepare.py`<br>• Gọi **GPT-4o Batch API** sinh 9.000 notes<br>• Chạy `smoke.py` & viết/debug code<br>• Chạy toàn bộ **`evaluate.py` (RQ1–RQ3)** (chạy bằng CPU + RAM)<br>• Biên dịch LaTeX (`main.pdf`) |
| **2. Máy chạy Training & Inference lớn**<br>*(Cloud GPU hoặc Server Lab)* | • GPU: **1× GPU 24–48 GB VRAM** (chuẩn kế hoạch gốc: RTX 5000 Ada 32 GB; tương đương RTX 4090 / A100 / L40S)<br>• RAM: **≥ 32–48 GB**<br>• Ổ cứng trống: **150–250 GB** | • Train **21 checkpoints** (`llama_full`, `llama_qlora`, `llama_dp1`, `llama_dp8`, `qwen_qlora`, `qwen_dp1`, `qwen_dp8` × 3 seeds `17, 31, 53`) + 1 pilot model<br>• Sinh trace đánh giá (192.000 queries/checkpoint + canary likelihoods) bằng **vLLM** |

> **Tại sao bước Training/Inference lớn cần ≥ 24–32 GB VRAM?**
> * `llama_full` (Full Fine-Tuning 3B BF16 + 8-bit AdamW) tốn ~20–22 GB VRAM.
> * `qwen_dp1` / `qwen_dp8` (DP-LoRA 7B với per-patient gradient clipping) tốn ~16–22 GB VRAM.
> * Sinh 192.000 lượt hỏi × 21 checkpoints bằng **vLLM** cần VRAM lớn để chạy batch cao, rút ngắn thời gian từ nhiều ngày xuống còn ~1–2 ngày GPU.

---

## 4. Hướng dẫn cài đặt từ đầu trên máy mới

### Bước 1: Clone dự án
```bash
git clone <URL_REPO_CUA_BAN> LinkScore
cd LinkScore
```

### Bước 2: Cài Python 3.12 & tạo môi trường ảo `.venv`
> **Lưu ý quan trọng:** Bắt buộc dùng **Python 3.12** (tránh Python 3.15+ vì nhiều thư viện AI như `torch`, `bitsandbytes`, `vllm`, `opacus` chưa hỗ trợ ổn định).

* **Trên Windows (PowerShell):**
  ```powershell
  # Cài Python 3.12 (nếu máy chưa có)
  winget install --id Python.Python.3.12 --exact --accept-package-agreements --accept-source-agreements

  # Tạo và kích hoạt .venv
  py -3.12 -m venv .venv
  .\.venv\Scripts\Activate.ps1

  # Cài thư viện nền tảng
  python -m pip install --upgrade pip
  pip install -r paper\code\requirements.txt openai python-dotenv
  ```

* **Trên Linux / Cloud GPU (Ubuntu):**
  ```bash
  sudo apt-get update && sudo apt-get install -y python3.12 python3.12-venv
  python3.12 -m venv .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -r paper/code/requirements.txt openai python-dotenv
  ```

### Bước 3: Cài Java JDK 17+ và tải Synthea (để tạo dataset gốc)
* **Trên Windows (PowerShell — dùng JDK 17 portable, không cần quyền Admin/UAC):**
  ```powershell
  mkdir synthea -Force | Out-Null

  # 1. Tải & giải nén Eclipse Temurin JDK 17 portable
  Invoke-WebRequest -Uri "https://api.adoptium.net/v3/binary/latest/17/ga/windows/x64/jdk/hotspot/normal/eclipse?project=jdk" -OutFile "synthea\temurin17.zip"
  Expand-Archive -Path "synthea\temurin17.zip" -DestinationPath "synthea\jdk" -Force
  Remove-Item "synthea\temurin17.zip" -Force

  # 2. Tải Synthea bản mới nhất (~197 MB)
  Invoke-WebRequest -Uri "https://github.com/synthetichealth/synthea/releases/download/master-branch-latest/synthea-with-dependencies.jar" -OutFile "synthea\synthea-with-dependencies.jar"
  ```

* **Trên Linux (Ubuntu):**
  ```bash
  sudo apt-get install -y openjdk-17-jre-headless
  mkdir -p synthea
  curl -L -o synthea/synthea-with-dependencies.jar \
    https://github.com/synthetichealth/synthea/releases/download/master-branch-latest/synthea-with-dependencies.jar
  ```

* **Tạo file cấu hình `synthea/synthea.properties`:**
  ```properties
  exporter.csv.export = true
  exporter.csv.append_mode = false
  exporter.fhir.export = false
  exporter.fhir.transaction_bundle = false
  exporter.ccda.export = false
  exporter.hospital.fhir.export = false
  exporter.practitioner.fhir.export = false
  exporter.metadata.export = true
  exporter.baseDirectory = ./output/
  ```

### Bước 4: Cấu hình API Key & Hugging Face
1. Sao chép `.env.example` thành `.env` và điền OpenAI API key thật (cần nạp sẵn khoảng **\$15–\$20** cho GPT-4o Batch API):
   ```powershell
   Copy-Item .env.example .env
   ```
   Nội dung `.env`:
   ```env
   OPENAI_API_KEY=sk-...
   OPENAI_MODEL=gpt-4o-2024-08-06
   ```
2. Đăng nhập **Hugging Face** và xin quyền tải model có cổng kiểm duyệt (*gated model*):
   * `meta-llama/Llama-3.2-3B-Instruct`
   * `Qwen/Qwen2.5-7B-Instruct` (mở, Apache 2.0)

### Bước 5: Cài thêm gói GPU (chỉ cần trên máy chạy Training/Inference)
```bash
# Ví dụ với CUDA 12.x trên Linux Cloud GPU
pip install torch transformers peft bitsandbytes accelerate datasets vllm opacus
```

### Bước 6: Cài LaTeX (chỉ cần trên máy muốn biên dịch `main.pdf`)
* **Windows:** Cài **MiKTeX** + **Git for Windows** (hoặc Strawberry Perl để có `perl` cho `latexmk`).
* **Linux:** `sudo apt-get install -y texlive-full latexmk`

---

## 5. Kiểm tra nhanh sau khi cài đặt (`Smoke Test`)

Chạy lệnh sau ngay sau Bước 2 (không cần GPU, không cần API key, không cần Synthea):

```powershell
# Windows
.\.venv\Scripts\python.exe paper\code\smoke.py

# Linux
.venv/bin/python paper/code/smoke.py
```

Kết quả đạt chuẩn sẽ in ra:
```text
All three synthetic fixture experiments and numerical checks passed.
```

---

## 6. Quy trình chạy toàn bộ Pipeline thực nghiệm

> Mọi lệnh `code/*.py` dưới đây chạy từ thư mục `paper/` (ví dụ `cd paper`).

### Bước A — Sinh dữ liệu Synthea & chia 6 phân tập
Sinh dư **20.000–25.000 bệnh nhân** để lọc ra đủ tối thiểu **10.000 bệnh nhân `inpatient` có `REASONCODE`**:

```powershell
# Chạy Synthea (ví dụ trên Windows dùng JDK portable)
$java = (Get-ChildItem synthea\jdk -Recurse -Filter java.exe | Select-Object -First 1).FullName
& $java -Xmx8g -jar synthea\synthea-with-dependencies.jar `
  -c synthea\synthea.properties -s 173 -p 25000 `
  --exporter.baseDirectory="runs/synthea_raw" Massachusetts

# Chia 6 phân tập (5k train, 1k calibration, 1k nonmember, 1k absent, 1k distractor, 1k pilot)
cd paper
..\.venv\Scripts\python.exe code\prepare.py --synthea-csv ..\runs\synthea_raw\csv --out ..\runs\run1
```

Đầu ra trong `runs/run1/`: `patients.csv`, `taxonomy_audit.csv`, `cohort.json`, `manifest.txt`, và `note_requests.jsonl` (9.000 yêu cầu sinh note).

### Bước B — Sinh 9.000 Clinical Notes bằng GPT-4o & Khóa tập huấn luyện
1. Gửi `runs/run1/note_requests.jsonl` lên **GPT-4o Batch API** (lưu kết quả dạng JSONL mỗi dòng `{"case": "...", "text": "..."}` vào `runs/run1/gpt_notes.jsonl`).
   * **Lưu ý quan trọng:** System prompt khi gọi GPT-4o cần yêu cầu giữ rõ các nhãn mà `parse_note()` trong `paper/code/linkscore.py` nhận diện (`Age:`, `Recorded sex:`, `Admission month:`, `Diagnosis category:`) cùng mã `SYNPHI-...`, đồng thời đa dạng hóa văn phong lâm sàng.
2. Xác minh toàn bộ note & xuất 21 file cấu hình huấn luyện:
   ```powershell
   ..\.venv\Scripts\python.exe code\training_plan.py `
     --cohort ..\runs\run1 `
     --notes ..\runs\run1\gpt_notes.jsonl `
     --out ..\runs\run1\training
   ```

### Bước C — Hiệu chuẩn, Huấn luyện 21 Checkpoints & Thu thập Trace (trên Cloud GPU)
1. **Hiệu chuẩn (Calibration):** Train 1 pilot model trên `pilot.jsonl`, sinh đầu ra cho 1.000 ca `calibration` → chạy:
   ```bash
   python code/prepare_calibration.py --cohort ../runs/run1 --pilot-traces ../runs/run1/calibration_notes.jsonl
   ```
2. **Train 21 checkpoints** theo các file `runs/run1/training/{setting}_{seed}.json` (7 cấu hình × 3 seeds `17, 31, 53`).
3. **Thu thập 3 file trace** vào đúng đường dẫn `runs/run1/traces/<SETTING>/<SEED>/`:
   * `queries.csv`: cột `pid, policy, retained, call, text, registry_seed` (static budgets 1–32 cho `train` + `absent`; static & adaptive cho RQ3 ở mức `retained` = `0.25, 0.50, 0.75` đến call 8).
   * `membership.csv`: cột `pid, base_loss, tuned_loss` cho `train`, `calibration`, `nonmember`.
   * `canary.csv`: cột `pid, rank, space` (tạo từ file loss 4.096 ứng viên/canary bằng `python code/baselines.py --cohort ../runs/run1 --losses <CANARY_LOSSES.csv> --out <OUT>/canary.csv`).

### Bước D — Chấm điểm Offline RQ1–RQ3 & Biên dịch Bài báo (trên Laptop)
```powershell
cd paper
..\.venv\Scripts\python.exe code\evaluate.py --cohort ..\runs\run1 --config code\rq1.json --out results
..\.venv\Scripts\python.exe code\evaluate.py --cohort ..\runs\run1 --config code\rq2.json --out results
..\.venv\Scripts\python.exe code\evaluate.py --cohort ..\runs\run1 --config code\rq3.json --out results

# Biên dịch PDF bài báo (sau khi cập nhật văn bản/biểu đồ theo kết quả thật)
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Các file kết quả chính xuất ra trong `paper/results/`: `main.csv`, `primary_contrasts.csv`, `budget_plot.csv`, `noise_plot.csv`, `adaptive_plot.csv`.

---

## 7. Checklist khi chuyển dự án sang máy khác

| Thành phần | Có trên Git? | Cần làm gì trên máy mới? |
| :--- | :---: | :--- |
| Mã nguồn, bản thảo LaTeX, `PLAN_CHECKLIST.md`, `.env.example` | **Có** | `git clone` là có đầy đủ |
| `.venv/` (thư viện Python) | Không | Chạy lại Bước 2 (cài Python 3.12 + `pip install`) |
| `.env` (chứa `OPENAI_API_KEY`) | Không | Copy thủ công hoặc tạo mới từ `.env.example` |
| `synthea/` (JDK 17 + JAR 197 MB) | Không | Chạy lại Bước 3 (hoặc copy thẳng thư mục `synthea/` qua USB/Drive) |
| `runs/` (dữ liệu Synthea, `gpt_notes.jsonl`, `traces/`) | Không | **Rất quan trọng:** Nếu đã sinh dataset hoặc chạy xong Cloud GPU, nhớ nén/sao lưu thư mục `runs/` sang máy mới để không tốn tiền gọi lại API hay chạy lại GPU |

### Các lỗi thường gặp & cách khắc phục nhanh
* **Lỗi `git` không nhận lệnh trên Windows:** Thêm `C:\Users\<USER>\AppData\Local\Programs\Git\cmd` (hoặc `C:\Program Files\Git\cmd`) vào biến môi trường `PATH`.
* **Cài JDK 17 qua `winget` báo lỗi `1602` (UAC):** Dùng bản portable ZIP chính thức của Adoptium như hướng dẫn ở Bước 3 (không cần quyền Admin).
* **Không cài được `torch` / `scipy` trên Python 3.15:** Luôn gọi đúng `py -3.12` hoặc `.venv\Scripts\python.exe`.
* **Biên dịch `latexmk` lỗi thiếu Perl trên Windows:** Thêm thư mục `usr\bin` của Git for Windows (chứa `perl.exe`) vào `PATH`.

---

## 8. Tài liệu tham khảo nội bộ
* [PLAN_CHECKLIST.md](PLAN_CHECKLIST.md) — Lộ trình chi tiết và danh sách việc cần tick từng bước.
* [A09_LinkScore_plan.pdf](A09_LinkScore_plan.pdf) — Kế hoạch nghiên cứu gốc (Topic A9).
* [paper/README.md](paper/README.md) — Hướng dẫn biên dịch bản thảo LaTeX.
* [paper/code/README.md](paper/code/README.md) — Đặc tả chi tiết schema file đầu vào/đầu ra và ước lượng thời gian chạy.
* [paper/audit/TODO_before_submission.md](paper/audit/TODO_before_submission.md) — Danh sách kiểm định bắt buộc trước khi nộp ARR/ACL.

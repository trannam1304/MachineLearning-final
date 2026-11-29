# Đồ Án Cuối Kỳ — Nhập Môn Học Máy (HK1 2026–2027)

Kho mã nguồn và tài liệu báo cáo phục vụ **Tiểu luận Cuối kỳ môn Nhập môn Học máy (*Introduction to Machine Learning*)**.

- **Cổng nộp eLearning:** `20/11/2026` – `04/12/2026` *(Mục tiêu hoàn thành nội bộ: `30/11/2026`, nộp sớm `03/12/2026`)*
- **Tên hồ sơ nộp cuối:** `52400217_52400230_52400186.docx`, `52400217_52400230_52400186.pdf`, `52400217_52400230_52400186.zip`

---

## 1. Thành Viên Nhóm & Phân Công Nhiệm Vụ

| Vai trò | Họ và tên | MSSV | Phụ trách chính | Thư mục / File sở hữu |
|---|---|---|---|---|
| **Thành viên 1 (TV1)** | **Nguyễn Anh Hào** | `52400186` | `1b`, `1e` (FNN NumPy trên Concrete UCI) + Code Integrator | `src/q1_fnn/{data_loader.py,metrics.py,fnn_model.py}`, `run_q1.py` |
| **Thành viên 2 (TV2)** | **Nguyễn Trọng Quý** | `52400230` | `1a`, `1c`, `1d` (Lý thuyết, Early Stopping, L2) + Review Toán OMML | `src/q1_fnn/{early_stopping.py,regularization.py}` |
| **Thành viên 3 (TV3)** | **Trần Hữu Nam** | `52400217` | Trọn vẹn **Câu 2b (LSTM)** (`2b-a`, `2b-b`, `2b-c`) + Chủ biên Word/PDF | `src/q2_lstm/*`, `run_q2.py`, `cau_2b_lstm.ipynb`, `BAO_CAO_CAU_2B_LSTM_52400217.docx`, `52400217_52400230_52400186.docx` |

> **Quy tắc sở hữu file:** Mỗi thành viên chỉ chỉnh sửa các file thuộc phạm vi phụ trách của mình. Nếu cần đổi tên hàm hoặc tham số giao tiếp trong `src/q1_fnn/` hay `configs/config.py`, vui lòng thống nhất theo [CODING_GUIDELINES.md](CODING_GUIDELINES.md) trước khi sửa để tránh xung đột khi ghép code.

---

## 2. Cấu Trúc Thư Mục Dự Án

```text
ML-final/
├── configs/
│   └── config.py                        # RANDOM_SEED = 42 và cấu hình siêu tham số (Q1 & Q2_LSTM_CONFIG)
├── data/
│   └── raw/                             # Đặt các file CSV/XLS dữ liệu thô tại đây (Git bỏ qua tự động)
│       └── .gitkeep
├── src/
│   ├── q1_fnn/                          # [TV1 + TV2] Câu 1: FNN tự cài đặt bằng NumPy
│   │   ├── data_loader.py               # [TV1] Nạp & tiền xử lý Concrete UCI, chia Train/Val/Test
│   │   ├── metrics.py                   # [TV1] Tính MSE, RMSE, MAE
│   │   ├── fnn_model.py                 # [TV1] Forward, Backprop, Gradient Descent
│   │   ├── early_stopping.py            # [TV2] EarlyStopping + lưu/khôi phục best_weights
│   │   └── regularization.py            # [TV2] L2 Regularization (loss & gradient)
│   └── q2_lstm/                         # [TV3] Câu 2b: LSTM dự báo phụ tải điện PJM
│       ├── data_loader.py               # Làm sạch DST, chronological split 70/15/15, MinMaxScaler, sliding window
│       ├── lstm_model.py                # build_baseline_lstm, build_regularized_lstm, build_extended_lstm
│       └── train_eval.py                # Huấn luyện, inverse_transform về MW, tính MSE/RMSE/MAE/R²
├── utils/
│   └── plotting.py                      # Hàm vẽ biểu đồ thống nhất cho Q1 & Q2b (300 DPI)
├── outputs/
│   ├── figures/                         # Biểu đồ .png (300 DPI) dùng để chèn vào báo cáo Word
│   └── tables/                          # Bảng kết quả .csv (làm tròn 4 chữ số thập phân; Git bỏ qua *.csv)
├── check_gradients.py                   # [TV1] Kiểm chứng đạo hàm Backpropagation bằng sai phân hữu hạn
├── run_q1.py                            # [TV1] Script chạy thực nghiệm 4 cấu hình Câu 1
├── run_q2.py                            # [TV3] Script chạy thực nghiệm 3 cấu hình Câu 2b
├── cau_2b_lstm.ipynb                    # [TV3] Notebook trình bày trực quan Câu 2b
├── BAO_CAO_TV1_NGUYEN_ANH_HAO_52400186.md   # [TV1] Báo cáo phần 1b & 1e (chuẩn định dạng Khoa)
├── BAO_CAO_TV2_NGUYEN_TRONG_QUY_52400230.md # [TV2] Báo cáo phần 1a, 1c & 1d
├── BAO_CAO_CAU_2B_LSTM_52400217.docx    # [TV3] Báo cáo Word hoàn chỉnh riêng phần Câu 2b (OMML + 300 DPI)
├── BAO_CAO_CAU_2B_LSTM_52400217.md      # [TV3] Bản Markdown đối chiếu nội dung Câu 2b
├── 52400217_52400230_52400186.docx      # File Word Master của nhóm (đã sẵn Câu 2b, chờ ghép Câu 1)
├── CODING_GUIDELINES.md                 # Quy chuẩn đặt tên, Interface Contracts, ký hiệu toán
├── TONG_QUAN_VA_PHAN_CONG_CUOI_KY.md    # Kế hoạch phân công & tiến độ nước rút
├── TV3_SPEC_CAU_2B_LSTM.md              # Đặc tả chi tiết Câu 2b (LSTM)
├── pyproject.toml                       # Cấu hình định dạng Ruff
├── requirements.txt                     # Danh sách thư viện Python cần cài đặt
└── .gitignore                           # Chặn đẩy data, *.csv, *.zip, checkpoint mô hình lên Git
```

---

## 3. Cài Đặt Môi Trường Chạy (Python 3.10+)

### Bước 1: Tạo môi trường ảo và cài thư viện
Mở terminal tại thư mục gốc `ML-final/`:

```powershell
# Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Nâng cấp pip và cài các thư viện phụ thuộc
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu dùng Linux/macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Cảnh báo bắt buộc cho Câu 1 (`src/q1_fnn/` và `run_q1.py`):**  
> Theo quy định trong `Essay Final HK1-2627 (1).pdf`, **Câu 1 chỉ được phép dùng** `numpy`, `pandas`, `matplotlib` và `scikit-learn` (chỉ để tiền xử lý, chia tập dữ liệu và tính chỉ số). **CẤM TUYỆT ĐỐI** `import` `tensorflow`, `keras`, `torch`, `jax` hoặc `MLPRegressor` trong mã nguồn Câu 1. Thư viện `tensorflow` trong `requirements.txt` chỉ dùng cho **Câu 2b (`src/q2_lstm/` và `run_q2.py`)**.

---

## 4. Chuẩn Bị Bộ Dữ Liệu (Datasets)

File `.gitignore` đã được cấu hình để **không đẩy dữ liệu và file `.csv` lên Git** (`data/**`, `*.csv`, `*.xls`, `*.xlsx`, `*.zip` đều bị bỏ qua). Do đó, sau khi clone hoặc tải code về máy mới, mỗi thành viên cần tự tải bộ dữ liệu và đặt vào `data/raw/`:

### 4.1. Dữ liệu Câu 1 — Concrete Compressive Strength (UCI #165)
- **Nguồn:** https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
- **Cách đặt file:** Giải nén và đặt file dữ liệu (ví dụ `Concrete_Data.xls` hoặc bản `.csv`) vào thư mục `data/raw/`.

### 4.2. Dữ liệu Câu 2b — PJM Hourly Energy Consumption (`PJME_hourly.csv`)
- **Nguồn:** Kaggle — https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption
- **Cách đặt file:** Tải về, giải nén lấy file **`PJME_hourly.csv`** và đặt đúng tại đường dẫn:
  ```text
  data/raw/PJME_hourly.csv
  ```
- **Lưu ý đường dẫn:** Không hardcode đường dẫn riêng trên máy (như `C:\Users\...` hay `D:\...`). Toàn bộ mã nguồn phải dùng đường dẫn tương đối thông qua `pathlib.Path` hoặc biến từ `configs/config.py`.

---

## 5. Hướng Dẫn Chạy Thực Nghiệm & Kiểm Chứng

### 5.1. Chạy toàn bộ thực nghiệm Câu 2b (LSTM — đã hoàn thiện)

Từ thư mục gốc `ML-final/`, chạy lệnh:

```powershell
python run_q2.py
```

**Kết quả sinh ra tự động (tái lập 100% với `RANDOM_SEED = 42`):**
- Bảng số liệu (`outputs/tables/` — làm tròn 4 chữ số thập phân):
  - `outputs/tables/q2_dataset_summary.csv`: Thống kê làm sạch dữ liệu (`145,366` bản ghi gốc $\rightarrow$ `145,392` giờ sạch, cửa sổ `17,520` giờ, chia `70/15/15`).
  - `outputs/tables/q2_results_comparison.csv`: Bảng kết quả `MSE`, `RMSE`, `MAE`, $R^2$ trên đơn vị gốc `MW` cho cả 3 cấu hình:
    1. `(1) LSTM Baseline`
    2. `(2) LSTM + Giảm Overfitting` (`Dropout 0.1` + `L2 1e-6` + `EarlyStopping` + `ReduceLROnPlateau`)
    3. `(3) Stacked LSTM (2b-c)` (2 tầng LSTM `64 → 64`)
- Biểu đồ 300 DPI (`outputs/figures/`):
  - `outputs/figures/q2_loss_curves_comparison.png`
  - `outputs/figures/q2_pred_vs_actual_test.png`
  - `outputs/figures/q2_metrics_bar_comparison.png`

#### Chạy bằng Jupyter Notebook (`cau_2b_lstm.ipynb`):
- Mở `cau_2b_lstm.ipynb` trong VS Code hoặc JupyterLab và chọn đúng kernel Python đã cài `requirements.txt`.
- Mặc định trong cell đầu tiên có biến `RUN_TRAINING_FROM_SCRATCH = False` để nạp nhanh kết quả chính thức từ `outputs/tables/` và `outputs/figures/`. Đổi thành `True` nếu muốn huấn luyện lại toàn bộ 3 cấu hình từ đầu ngay trong Notebook (~2.5–3.5 phút trên CPU).
- Notebook đã có sẵn cơ chế tự động chạy qua subprocess sạch nếu nhân Jupyter trên Windows gặp xung đột `msvcp140.dll` khi nạp TensorFlow.

### 5.2. Chạy toàn bộ thực nghiệm Câu 1 (FNN — đã hoàn thiện)

Từ thư mục gốc dự án, chạy lần lượt các lệnh kiểm chứng và thực nghiệm:

```powershell
# 1. Kiểm thử các mô-đun & xác minh đạo hàm Backpropagation
python src/q1_fnn/early_stopping.py
python src/q1_fnn/regularization.py
python check_gradients.py

# 2. Chạy thực nghiệm đầy đủ 4 cấu hình Câu 1
python run_q1.py
```

**Kết quả sinh ra tự động (`RANDOM_SEED = 42`, kiến trúc `[8, 128, 64, 32, 1]`, `lr = 0.003`, `patience = 150`, `lambda_l2 = 0.05`):**
- Bảng số liệu (`outputs/tables/q1_results.csv`):

| Cấu hình | Train MSE | Val MSE | Test MSE | Test RMSE | Test MAE | Epochs Ran | Best Epoch |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(i) FNN Baseline` | 2.0359 | 23.7703 | 23.6612 | 4.8643 | 3.1842 | 1500 | 1500 |
| `(ii) FNN + Early Stopping` | 3.0708 | 21.0884 | 26.0514 | 5.1041 | 3.3756 | 835 | 685 |
| `(iii) FNN + L2 Regularization` | 1.9514 | 21.5231 | 20.4968 | 4.5273 | 2.9640 | 1500 | 1500 |
| `(iv) FNN + Early Stopping + L2` | 3.9696 | 20.7592 | 20.7076 | 4.5506 | 3.0893 | 807 | 657 |

- Biểu đồ 300 DPI (`outputs/figures/`):
  - `q1_config1_baseline_loss.png`, `q1_config2_early_stopping_loss.png`, `q1_config3_l2_loss.png`, `q1_config4_es_l2_loss.png`
  - `q1_config1_baseline_pred.png`, `q1_config2_early_stopping_pred.png`, `q1_config3_l2_pred.png`, `q1_config4_es_l2_pred.png`
  - `q1_validation_comparison.png`, `q1_metrics_comparison.png`

---

## 6. Quy Trình Dùng Git & Ghép Báo Cáo Cuối Kỳ

### 6.1. Quy trình Git cho nhóm (không đẩy rác & file nặng)
1. **Kiểm tra trạng thái trước khi push:**
   - File `.gitignore` đã tự động bỏ qua: `data/**` (giữ `.gitkeep`), `*.csv`, `*.xls*`, `*.zip`, `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `~$*.docx`.
   - Nếu thư mục `ML-final/` trên máy chưa khởi tạo Git, chạy `git init` **ngay bên trong `ML-final/`** trước khi thêm `remote` và `push`:
     ```powershell
     git init
     git status
     ```
2. **Nếu trước đây đã lỡ theo dõi file `.csv` hoặc `data/`:**
   ```powershell
   git rm -r --cached data/ outputs/tables/
   git add data/raw/.gitkeep outputs/tables/.gitkeep .gitignore
   ```
3. **Không chỉnh sửa trực tiếp lên file của người khác:** Khi TV1/TV2 cần cập nhật code Câu 1, chỉ commit trong `src/q1_fnn/`, `run_q1.py`, và phần cấu hình Câu 1 trong `configs/config.py`.

### 6.2. Quy trình ghép Báo cáo Word & Nộp bài (`TV3 – Chủ biên`)
1. TV1 (`1b, 1e`) và TV2 (`1a, 1c, 1d`) gửi nội dung báo cáo Word phần Câu 1 cho TV3 (`Trần Hữu Nam`) để ghép vào vị trí khung chờ trong file Master **`52400217_52400230_52400186.docx`**.
2. Kiểm tra lại toàn bộ định dạng Khoa CNTT – TDTU (Khổ A4, lề trái `3.5 cm`, phải `2.0 cm`, trên `3.5 cm`, dưới `3.0 cm`, `Times New Roman 13pt`, tên bảng phía trên, tên hình phía dưới, công thức toán chuẩn OMML Cambria Math).
3. Xuất ra file PDF chuẩn **`52400217_52400230_52400186.pdf`**.
4. Đóng gói mã nguồn sạch (loại bỏ `.venv/`, `__pycache__/`, file tạm) cùng `.docx` và `.pdf` thành **`52400217_52400230_52400186.zip`** và nộp lên eLearning trước hạn **`04/12/2026`**.

---

## 7. Checklist Nghiệm Thu Trước Khi Nộp

- [ ] **Câu 1 (`src/q1_fnn/`, `run_q1.py`):** Không chứa bất kỳ `import` nào của PyTorch / TensorFlow / Keras / `MLPRegressor`; có $\ge 2$ tầng ẩn; đủ 4 cấu hình thực nghiệm; chứng minh đủ Chain Rule & L2.
- [ ] **Câu 2b (`src/q2_lstm/`, `run_q2.py`):** Chạy `python run_q2.py` không lỗi, ra kết quả đồng nhất với `RANDOM_SEED = 42`; chia dữ liệu theo thứ tự thời gian không shuffle; scaler chỉ `fit` trên tập Train; metrics tính trên đơn vị gốc `MW`.
- [ ] **Git hygiene:** Không push `data/raw/PJME_hourly.csv`, `*.csv`, `*.zip`, `.venv/` lên remote repository.
- [ ] **Hồ sơ nộp:** Đủ `52400217_52400230_52400186.docx`, `52400217_52400230_52400186.pdf` và mã nguồn Python trong `52400217_52400230_52400186.zip`; tải ngược lại từ eLearning để kiểm tra không lỗi file.

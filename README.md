# Đồ Án Cuối Kỳ — Nhập Môn Học Máy (HK1 2026–2027)

Kho mã nguồn, dữ liệu thực nghiệm và báo cáo học thuật phục vụ **Tiểu luận Cuối kỳ môn Nhập môn Học máy (*Introduction to Machine Learning*)** — Khoa Công nghệ Thông tin, Trường Đại học Tôn Đức Thắng (TDTU).

- **Cổng nộp eLearning:** `20/11/2026` – `04/12/2026`
- **Hồ sơ nộp chính thức:** `52400217_52400230_52400186.docx`, `52400217_52400230_52400186.pdf` và gói nén `52400217_52400230_52400186.zip`
- **Tài liệu hướng dẫn chi tiết từng mô-đun:** [HUONG_DAN_CAU_TRUC_VA_CHAY_CODE.md](HUONG_DAN_CAU_TRUC_VA_CHAY_CODE.md)

---

## 1. Thành Viên Nhóm & Phân Công Nhiệm Vụ

| Họ và tên | MSSV | Vai trò | Phần phụ trách chính | Mô-đun / File sở hữu |
|---|---|---|---|---|
| **Trần Hữu Nam** | `52400217` | Nhóm trưởng | Trọn vẹn **Câu 2b (LSTM)** (`2b-a`, `2b-b`, `2b-c`) + Biên tập tổng hợp báo cáo Word/PDF | `src/q2_lstm/*`, `run_q2.py`, `cau_2b_lstm.ipynb`, `52400217_52400230_52400186.docx`, `52400217_52400230_52400186.pdf` |
| **Nguyễn Trọng Quý** | `52400230` | Thành viên | **Câu 1 (`1a`, `1c`, `1d`)**: Cơ sở lý thuyết FNN & chứng minh Chain Rule, cài đặt & lý thuyết Early Stopping, L2 Regularization + Rà soát công thức toán học | `src/q1_fnn/{early_stopping.py,regularization.py}` |
| **Nguyễn Anh Hào** | `52400186` | Thành viên | **Câu 1 (`1b`, `1e`)**: Tiền xử lý Concrete UCI, tự cài đặt FNN thuần NumPy, Gradient Checking, thực nghiệm đa hạt giống 4 cấu hình + Tích hợp mã nguồn chung | `src/q1_fnn/{data_loader.py,metrics.py,fnn_model.py}`, `check_gradients.py`, `run_q1.py` |

---

## 2. Cấu Trúc Thư Mục Dự Án

```text
MachineLearning-final/
├── configs/
│   ├── __init__.py
│   └── config.py                        # RANDOM_SEED = 42, đường dẫn chuẩn & siêu tham số Q1 + Q2b
├── data/
│   ├── concrete_data.csv                # Cache cục bộ bộ dữ liệu Concrete UCI #165 (1,030 mẫu, Câu 1)
│   └── raw/
│       ├── .gitkeep
│       └── PJME_hourly.csv              # Chuỗi phụ tải điện theo giờ PJM (145,366 bản ghi, Câu 2b)
├── src/
│   ├── __init__.py
│   ├── q1_fnn/                          # Câu 1: FNN hồi quy tự cài đặt thuần NumPy (cấm DL/autograd)
│   │   ├── __init__.py
│   │   ├── data_loader.py               # Nạp Concrete UCI, chia Train/Val/Test (70/15/15), StandardScaler
│   │   ├── metrics.py                   # Tính MSE, RMSE, MAE, R²
│   │   ├── fnn_model.py                 # Forward Propagation, Backpropagation (Chain Rule), Gradient Descent
│   │   ├── early_stopping.py            # EarlyStopping (patience, min_delta, deep-copy & restore best_weights)
│   │   └── regularization.py            # L2 Regularization / Weight Decay (loss & gradient trên W*)
│   └── q2_lstm/                         # Câu 2b: LSTM dự báo chuỗi thời gian (TensorFlow/Keras)
│       ├── __init__.py
│       ├── data_loader.py               # Tự tải/cache PJM, xử lý DST, chia tuần tự 70/15/15, MinMaxScaler, cửa sổ trượt
│       ├── lstm_model.py                # build_baseline_lstm, build_regularized_lstm, build_extended_lstm (Stacked 2 tầng)
│       └── train_eval.py                # Huấn luyện (shuffle=False), inverse_transform về MW, tính Pure MSE & metrics
├── utils/
│   ├── __init__.py
│   └── plotting.py                      # Toàn bộ hàm xuất biểu đồ chuẩn 300 DPI cho Câu 1 & Câu 2b
├── outputs/
│   ├── figures/                         # Toàn bộ sơ đồ kiến trúc & biểu đồ thực nghiệm (.png, 300 DPI)
│   └── tables/                          # Bảng kết quả thực nghiệm (.csv) đối chiếu trực tiếp vào báo cáo
├── check_gradients.py                   # Kiểm chứng đạo hàm giải tích Backpropagation vs. sai phân trung tâm
├── run_q1.py                            # Chạy thực nghiệm 4 cấu hình Câu 1 (5 seeds) & tùy chọn --tune
├── run_q2.py                            # Chạy thực nghiệm 3 cấu hình Câu 2b (MAX_EPOCHS = 100)
├── cau_2b_lstm.ipynb                    # Notebook tự chứa (Colab / Jupyter) cho Câu 2b
├── 52400217_52400230_52400186.docx      # Báo cáo Word hoàn chỉnh chuẩn định dạng Khoa CNTT – TDTU
├── 52400217_52400230_52400186.pdf       # Bản xuất PDF chính thức đối chiếu nộp eLearning
├── HUONG_DAN_CAU_TRUC_VA_CHAY_CODE.md   # Hướng dẫn chi tiết cấu trúc code và cách chạy từng phần
├── pyproject.toml                       # Cấu hình chuẩn hóa mã nguồn Ruff
├── requirements.txt                     # Danh sách thư viện Python (ràng buộc phiên bản tương thích)
└── .gitignore                           # Cấu hình loại trừ dữ liệu thô, .venv, __pycache__ khi làm việc với Git
```

---

## 3. Cài Đặt Môi Trường (Python 3.10 – 3.12)

Khuyến nghị sử dụng **Python 3.10 – 3.12** để tương thích đồng thời với cả thư viện NumPy/Scikit-learn của Câu 1 và `tensorflow>=2.15.0,<2.20` của Câu 2b.

```powershell
# 1. Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Nâng cấp pip và cài đặt đầy đủ thư viện
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Trên Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Ràng buộc thư viện bắt buộc ở Câu 1 (`src/q1_fnn/`, `check_gradients.py`, `run_q1.py`):**  
> Tuân thủ tuyệt đối quy định đề bài, toàn bộ mã nguồn Câu 1 **chỉ sử dụng** `numpy`, `pandas`, `matplotlib` và `scikit-learn` (chỉ dùng cho tiền xử lý, chia tập dữ liệu và tính chỉ số đánh giá); **cấm tuyệt đối** sử dụng `tensorflow`, `keras`, `torch`, `jax`, `MLPRegressor` hoặc bất kỳ công cụ tự động tính đạo hàm (`autograd`) nào. Thư viện `tensorflow` và `kagglehub` trong `requirements.txt` chỉ phục vụ riêng cho **Câu 2b (`src/q2_lstm/`, `run_q2.py`)**.

---

## 4. Chuẩn Bị Bộ Dữ Liệu (Tự Động Tải & Lưu Cache Cục Bộ)

Cả hai bài thực nghiệm đều đã được tích hợp cơ chế **ưu tiên đọc file cục bộ trước, tự động tải và lưu cache nếu chưa có**:

1. **Câu 1 — Concrete Compressive Strength (UCI Dataset #165):**
   - Gồm `1,030` mẫu, `8` đặc trưng đầu vào liên tục và `1` biến mục tiêu cường độ chịu nén bê tông (`MPa`), không có giá trị khuyết thiếu.
   - `src/q1_fnn/data_loader.py` tự động đọc `data/concrete_data.csv` (hoặc `data/raw/Concrete_Data.xls`), nếu chưa có sẽ tự tải từ OpenML (`data_id=4353`) và lưu cache tại `data/concrete_data.csv`.
   - Chia tỷ lệ `70% Train / 15% Validation / 15% Test`, `StandardScaler` chỉ `fit` duy nhất trên tập Train.

2. **Câu 2b — PJM Hourly Energy Consumption (`PJME_hourly.csv`):**
   - Chuỗi tiêu thụ điện năng theo giờ của lưới điện miền Đông PJM (`145,366` bản ghi gốc $\rightarrow$ làm sạch trùng/khuyết giờ DST thành `145,392` giờ liên tục $\rightarrow$ trích cửa sổ 2 năm gần nhất gồm `17,520` giờ liên tiếp từ `2016-08-03` đến `2018-08-03`).
   - `src/q2_lstm/data_loader.py` tự động kiểm tra `data/raw/PJME_hourly.csv`; nếu chưa có sẽ tự động tải qua `kagglehub` (`robikscube/hourly-energy-consumption`) và lưu vào `data/raw/PJME_hourly.csv`.
   - Chia **tuần tự theo trục thời gian `70% / 15% / 15%` (tuyệt đối không shuffle)**, `MinMaxScaler([0, 1])` chỉ `fit` trên tập Train, cửa sổ trượt `seq_len = 24` giờ dự báo giờ thứ 25.

---

## 5. Hướng Dẫn Chạy Thực Nghiệm & Kết Quả Chuẩn Hóa

### 5.1. Câu 1 — Mạng FNN Hồi Quy Tự Cài Đặt Bằng NumPy

Từ thư mục gốc dự án, chạy lần lượt các lệnh tự kiểm thử và thực nghiệm:

```powershell
# 1. Tự kiểm thử logic Early Stopping (1c), L2 Regularization (1d) & Gradient Checking (1a/1b)
python src/q1_fnn/early_stopping.py
python src/q1_fnn/regularization.py
python check_gradients.py

# 2. (Tùy chọn) Chạy quy trình tinh chỉnh siêu tham số chỉ dựa trên Validation MSE
python run_q1.py --tune

# 3. Chạy thực nghiệm chính thức 4 cấu hình trên 5 hạt giống ngẫu nhiên [42, 0, 1, 2, 3]
python run_q1.py
```

**Cấu hình thực nghiệm Câu 1 (`configs/config.py`):**
- Kiến trúc `3` tầng ẩn: `[8, 128, 64, 32, 1]` (`activation = "relu"` ở tầng ẩn, tuyến tính ở tầng đầu ra).
- Tối ưu hóa Mini-batch Gradient Descent: `LEARNING_RATE = 0.003`, `BATCH_SIZE = 32`, `EPOCHS = 1500`.
- Siêu tham số điều chuẩn (chọn qua Validation MSE): `PATIENCE = 300`, `MIN_DELTA = 0.0`, `LAMBDA_L2 = 5.0`.

**Bảng kết quả tổng hợp 5 seeds (`outputs/tables/q1_results.csv` — Mean ± Std):**

| Cấu hình mô hình | Train MSE ($\text{MPa}^2$) | Val MSE ($\text{MPa}^2$) | Test MSE ($\text{MPa}^2$) ↓ | Test RMSE ($\text{MPa}$) ↓ | Test MAE ($\text{MPa}$) ↓ | Test $R^2$ ↑ | Epochs Ran | Best Epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `(i) FNN Baseline` | 2.5972 ± 1.6209 | 25.8929 ± 2.9884 | 23.4792 ± 2.8425 | 4.8381 ± 0.3008 | 3.2170 ± 0.2516 | 0.9103 ± 0.0109 | 1500.0 ± 0.0 | — |
| `(ii) FNN + Early Stopping` | 4.1257 ± 1.2206 | 22.3321 ± 2.1940 | 24.5361 ± 3.0937 | 4.9452 ± 0.3188 | 3.2399 ± 0.0898 | 0.9063 ± 0.0118 | 842.0 ± 188.9 | 542.0 ± 188.9 |
| `(iii) FNN + L2 Regularization` | 3.3569 ± 0.5784 | 23.8317 ± 3.1463 | **22.0677 ± 0.8391** | **4.6969 ± 0.0896** | **3.1357 ± 0.1697** | **0.9157 ± 0.0032** | 1500.0 ± 0.0 | — |
| `(iv) FNN + Early Stopping + L2` | 4.4767 ± 1.2372 | **21.6087 ± 2.0406** | 22.9668 ± 3.1177 | 4.7837 ± 0.3225 | 3.1918 ± 0.1901 | 0.9123 ± 0.0119 | **707.2 ± 231.1** | **407.2 ± 231.1** |

- **Bảng dữ liệu xuất ra:** `outputs/tables/q1_results.csv`, `outputs/tables/q1_results_per_seed.csv`.
- **Biểu đồ 300 DPI (`outputs/figures/`):** `q1_fnn_architecture.png`, `q1_config1_baseline_loss.png`, `q1_config2_early_stopping_loss.png`, `q1_config3_l2_loss.png`, `q1_config4_es_l2_loss.png`, `q1_validation_comparison.png`, `q1_metrics_comparison.png`, `q1_pred_comparison.png`.

---

### 5.2. Câu 2b — Mạng LSTM Dự Báo Chuỗi Thời Gian Phụ Tải Điện PJM

Chạy trực tiếp trên máy bằng script Python (hoặc mở `cau_2b_lstm.ipynb` trên Google Colab / Jupyter và chọn `Run All`):

```powershell
python run_q2.py
```

**Cấu hình thực nghiệm Câu 2b (`Q2_LSTM_CONFIG` trong `configs/config.py`, `RANDOM_SEED = 42`, `MAX_EPOCHS = 100`):**
1. **`(1) LSTM Baseline` (`21,121` tham số):** `LSTM(64) → Dense(64, ReLU) → Dense(1)`, `lr = 2e-3`, chạy đủ `100` epoch không điều chuẩn để quan sát hiện tượng Overfitting cuối kỳ.
2. **`(2) LSTM + Giảm Overfitting` (`21,121` tham số):** Kết hợp `Dropout(0.2)`, `L2(1e-5)` trên kernel, `EarlyStopping(monitor='val_mse', patience=10, min_delta=1e-5, restore_best_weights=True)` và `ReduceLROnPlateau(factor=0.5, patience=4)`.
3. **`(3) Stacked LSTM (2b-c)` (`54,145` tham số):** Xếp chồng 2 tầng sâu `LSTM(64, return_sequences=True) → LSTM(64) → Dropout(0.2) → Dense(64, ReLU) → Dense(1)`, `lr = 3e-3` cùng toàn bộ cơ chế chống Overfitting.

**Bảng kết quả thực nghiệm trên đơn vị gốc MW (`outputs/tables/q2_results_comparison.csv`):**

| Mô hình thực nghiệm | Tham số | Epochs (Best) | Train Time (s) | Train MSE (Scaled / $\text{MW}^2$) | Val MSE Final (Scaled / $\text{MW}^2$) | Test MSE ($\text{MW}^2$) ↓ | Test RMSE ($\text{MW}$) ↓ | Test MAE ($\text{MW}$) ↓ | Test $R^2$ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `(1) LSTM Baseline` | 21,121 | 100 (96) | 112.7450 | 0.000215 (295,693.9328) | 0.000172 (236,660.1919) | 329,584.1340 | 574.0942 | 469.3370 | 0.9938 |
| `(2) LSTM + Giảm Overfitting` | 21,121 | 58 (58) | **68.9445** | 0.000212 (291,720.1201) | 0.000240 (330,655.5046) | **229,273.3156** | **478.8249** | **359.3065** | **0.9957** |
| `(3) Stacked LSTM (2b-c)` | 54,145 | **41 (37)** | 91.1901 | **0.000179 (246,177.1746)** | 0.000178 (244,934.6716) | 252,606.6411 | 502.5999 | 390.8603 | 0.9953 |

- **Bảng dữ liệu xuất ra:** `outputs/tables/q2_dataset_summary.csv`, `outputs/tables/q2_results_comparison.csv`.
- **Biểu đồ 300 DPI (`outputs/figures/`):** `q2_lstm_cell_architecture.png`, `q2_loss_curves_comparison.png` *(thang log)*, `q2_pred_vs_actual_test.png`, `q2_metrics_bar_comparison.png`.

---

## 6. Quy Chuẩn Đóng Gói Hồ Sơ Nộp Bài (`52400217_52400230_52400186.zip`)

Trước khi nén file nộp lên hệ thống eLearning (hạn chót `04/12/2026`), kiểm tra đảm bảo gói nén **`52400217_52400230_52400186.zip`** bao gồm:

1. **Báo cáo hoàn chỉnh (2 định dạng bắt buộc):**
   - `52400217_52400230_52400186.docx` (đã cập nhật toàn bộ trường Mục lục, Danh mục hình vẽ, Danh mục bảng biểu).
   - `52400217_52400230_52400186.pdf` (xuất trực tiếp từ bản `.docx` chính thức, không lỗi công thức toán hay ngắt trang).
2. **Mã nguồn Python & Kết quả tái lập sạch:**
   - Các thư mục `configs/`, `src/`, `utils/`, `outputs/` (gồm biểu đồ `.png` 300 DPI và bảng `.csv`), cùng `data/concrete_data.csv` (~50 KB, giúp chạy `run_q1.py` offline ngay lập tức).
   - Các file thực thi và hướng dẫn gốc: `check_gradients.py`, `run_q1.py`, `run_q2.py`, `cau_2b_lstm.ipynb`, `requirements.txt`, `pyproject.toml`, `README.md`, `HUONG_DAN_CAU_TRUC_VA_CHAY_CODE.md`.
   - **Loại bỏ hoàn toàn** khi nén nộp: `.venv/`, `.git/`, `__pycache__/`, các file nháp nội bộ (`BAO_CAO_*.md`, `BAO_CAO_CAU_2B_*.docx`, `TONG_QUAN_*.md`, `CODING_GUIDELINES.md`, `TV3_SPEC_*.md`).

---

## 7. Checklist Nghiệm Thu Cuối Cùng

- [x] **Câu 1 (`src/q1_fnn/`, `check_gradients.py`, `run_q1.py`):** Cài đặt thuần NumPy 100%, không import thư viện Deep Learning / autograd; mạng `3` tầng ẩn ($\ge 2$); Gradient Check sai số $< 5 \times 10^{-9}$; đủ 4 cấu hình thực nghiệm qua 5 seeds.
- [x] **Câu 2b (`src/q2_lstm/`, `run_q2.py`):** Chia tập theo thứ tự thời gian (`shuffle=False`); `MinMaxScaler` chỉ `fit` trên Train; đánh giá trên đơn vị vật lý `MW`; biểu đồ Learning Curves hiển thị chuẩn trên thang log; so sánh đầy đủ Baseline, Giảm Overfitting và Stacked LSTM 2 tầng.
- [x] **Báo cáo Word & PDF (`52400217_52400230_52400186.docx` / `.pdf`):** Đầy đủ sơ đồ kiến trúc trực quan cho cả FNN và LSTM Cell, công thức toán chuẩn Equation Word, bảng biểu & tham chiếu hình đồng bộ 100% với CSV và biểu đồ xuất ra.

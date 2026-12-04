# Hướng Dẫn Bố Cục Code, Cách Chạy & Xem Kết Quả (Câu 1 & Câu 2b)

Tài liệu này giải thích chi tiết nhiệm vụ của từng thư mục/file trong dự án `ML-final/`, ánh xạ từng phần đề bài (Câu 1 và Câu 2b) vào đúng file code, hướng dẫn cách chạy và cách kiểm tra kết quả đầu ra.

---

## 1. Bố Cục Tổng Thể & Nhiệm Vụ Từng Thư Mục / File

Dự án được chia làm **2 bài thực nghiệm độc lập** (Câu 1: FNN viết tay bằng NumPy; Câu 2b: LSTM dùng TensorFlow/Keras), dùng chung cấu hình đường dẫn và hàm vẽ biểu đồ.

```text
ML-final/
├── configs/                # Cấu hình đường dẫn, seed và siêu tham số dùng chung
├── data/                   # Dữ liệu đầu vào (raw & dữ liệu đã cache)
├── src/                    # Mã nguồn lõi chia theo từng câu
│   ├── q1_fnn/             # Lõi thuật toán Câu 1 (FNN thuần NumPy)
│   └── q2_lstm/            # Lõi thuật toán Câu 2b (LSTM TensorFlow/Keras)
├── utils/                  # Tiện ích dùng chung (vẽ biểu đồ 300 DPI)
├── outputs/                # Nơi tự động xuất kết quả sau khi chạy code
│   ├── figures/            # Ảnh biểu đồ .png
│   └── tables/             # Bảng số liệu .csv
├── check_gradients.py      # Kiểm chứng đạo hàm Backprop (Câu 1)
├── run_q1.py               # File chạy chính toàn bộ thực nghiệm Câu 1
├── run_q2.py               # File chạy chính toàn bộ thực nghiệm Câu 2b
├── cau_2b_lstm.ipynb       # Notebook Colab/Jupyter chạy Câu 2b tự chứa
└── ... (các file báo cáo .md, .docx, tài liệu phân công & cấu hình repo)
```

### 1.1. Thư mục cấu hình & tiện ích dùng chung

| Đường dẫn | Nhiệm vụ |
|---|---|
| `configs/__init__.py` | Đánh dấu `configs` là một Python package để các file khác `import`. |
| `configs/config.py` | Khai báo toàn bộ đường dẫn tương đối (`PROJECT_ROOT`, `DATA_DIR`, `DATA_RAW_DIR`, `OUTPUTS_DIR`, `FIGURES_DIR`, `TABLES_DIR`), `RANDOM_SEED = 42`, `DEFAULT_DPI = 300`, cấu hình Câu 1 (`TRAIN_RATIO`, `VAL_RATIO`, `TEST_RATIO`, `HIDDEN_DIMS = [128, 64, 32]`, `ACTIVATION = "relu"`, `LEARNING_RATE = 0.003`, `EPOCHS = 1500`, `BATCH_SIZE = 32`, `PATIENCE`, `MIN_DELTA`, `LAMBDA_L2`) và từ điển `Q2_LSTM_CONFIG` cho 3 mô hình Câu 2b. |
| `utils/__init__.py` | Đánh dấu `utils` là Python package. |
| `utils/plotting.py` | Chứa toàn bộ hàm vẽ biểu đồ chuẩn 300 DPI bằng `matplotlib` cho cả Câu 1 (`plot_learning_curve`, `plot_validation_comparison`, `plot_prediction_scatter`, `plot_prediction_comparison`, `plot_q1_metrics_comparison`) và Câu 2b (`plot_q2_loss_curves_comparison`, `plot_q2_pred_vs_actual`, `plot_q2_metrics_comparison`). |

### 1.2. Thư mục `data/` (Dữ liệu)

| Đường dẫn | Nhiệm vụ |
|---|---|
| `data/raw/PJME_hourly.csv` | Bộ dữ liệu chuỗi thời gian tiêu thụ điện theo giờ của lưới điện PJM (**dùng cho Câu 2b**). Nếu chưa có sẵn, `src/q2_lstm/data_loader.py` tự động tải từ Kaggle (`robikscube/hourly-energy-consumption`) qua `kagglehub` và lưu cache tại đây. |
| `data/raw/.gitkeep` | File rỗng giúp Git giữ lại thư mục `data/raw/` khi `.gitignore` bỏ qua các file dữ liệu nặng. |
| `data/concrete_data.csv` *(tự sinh)* | File cache dữ liệu Concrete Compressive Strength (UCI #165) **dùng cho Câu 1**. Nếu chưa có file này (hoặc `data/raw/Concrete_Data.xls`), code trong `src/q1_fnn/data_loader.py` sẽ tự tải từ OpenML (`data_id=4353`) ở lần chạy đầu tiên và lưu lại tại đây. |

### 1.3. Thư mục `src/q1_fnn/` (Mã nguồn lõi Câu 1 — FNN thuần NumPy)

> **Lưu ý quy định:** Câu 1 chỉ dùng `numpy`, `pandas`, `matplotlib` và `scikit-learn` (chỉ để chia tập/chuẩn hóa/tính metric), **không** dùng PyTorch/TensorFlow/Keras.

| Đường dẫn | Nhiệm vụ & Hàm/Class chính |
|---|---|
| `src/q1_fnn/__init__.py` | Khởi tạo package `src.q1_fnn`. |
| `src/q1_fnn/data_loader.py` | `fetch_and_save_concrete_csv()` nạp dữ liệu Concrete UCI (ưu tiên CSV cache -> `Concrete_Data.xls` -> tải OpenML); `load_concrete_data()` chia Train/Val/Test (`70% / 15% / 15%`) và chuẩn hóa bằng `StandardScaler` (`fit` chỉ trên Train để tránh data leakage). |
| `src/q1_fnn/fnn_model.py` | Lớp `FeedforwardNN` cài đặt thủ công hoàn toàn bằng NumPy: khởi tạo trọng số He/Xavier (`_init_parameters`), Forward Propagation (`forward`, `_forward_with_cache`), Backpropagation theo Chain Rule (`backward`), cập nhật Gradient Descent (`_update_parameters`), vòng lặp huấn luyện mini-batch/full-batch (`fit`) và tính MSE / Objective có L2 (`compute_mse`, `compute_objective`). |
| `src/q1_fnn/early_stopping.py` | Lớp `EarlyStopping` theo dõi `val_loss` với `patience` và `min_delta`, sao lưu sâu (`_clone_weights`) và khôi phục bộ trọng số tốt nhất (`restore_best_weights`). Có sẵn khối `if __name__ == "__main__"` để tự kiểm thử logic. |
| `src/q1_fnn/regularization.py` | Hàm `compute_l2_loss()` và `compute_l2_grad()` tính thành phần phạt L2 (Weight Decay) và đạo hàm theo `W` (không phạt bias `b`). Có sẵn khối `if __name__ == "__main__"` để kiểm tra đạo hàm bằng sai phân hữu hạn. |
| `src/q1_fnn/metrics.py` | Hàm `compute_regression_metrics()` tính `mse`, `rmse`, `mae`, `r2` cho đánh giá hồi quy. |

### 1.4. Thư mục `src/q2_lstm/` (Mã nguồn lõi Câu 2b — LSTM bằng TensorFlow/Keras)

| Đường dẫn | Nhiệm vụ & Hàm chính |
|---|---|
| `src/q2_lstm/__init__.py` | Khởi tạo package `src.q2_lstm` và export các hàm chính. |
| `src/q2_lstm/data_loader.py` | `ensure_pjm_csv()` kiểm tra cache `data/raw/PJME_hourly.csv` hoặc tự tải từ Kaggle qua `kagglehub`; `load_timeseries_data()` đọc `PJME_hourly.csv`, gộp giờ trùng DST bằng trung bình, nội suy giờ khuyết theo thời gian, lấy cửa sổ `recent_hours = 17520` (2 năm gần nhất), **chia tuần tự thời gian `70/15/15` (không shuffle)**, `MinMaxScaler` chỉ `fit` trên Train, rồi gọi `create_sequences()` tạo cửa sổ trượt `seq_len = 24` giờ để dự đoán giờ thứ 25. |
| `src/q2_lstm/lstm_model.py` | Xây dựng 3 kiến trúc Keras LSTM: `build_baseline_lstm()` (1 tầng LSTM `64` + Dense `64` + Output `1`), `build_regularized_lstm()` (thêm `Dropout` và `kernel_regularizer=l2`), và `build_extended_lstm()` (Stacked 2 tầng LSTM `64 -> 64` hoặc Bidirectional LSTM cho phần 2b-c). |
| `src/q2_lstm/train_eval.py` | `train_forecaster()` chạy `model.fit(..., shuffle=False)` kèm `EarlyStopping` & `ReduceLROnPlateau` (theo dõi `val_mse` thuần không tính phạt L2); `evaluate_forecaster()` dùng `scaler.inverse_transform` đưa dự đoán về đơn vị gốc **MW** rồi tính `MSE, RMSE, MAE, R2`; `compute_pure_mse()` tính MSE thuần trên Train/Val ở chế độ inference. |

### 1.5. Các file thực thi ở thư mục gốc (`ML-final/`)

| File | Nhiệm vụ |
|---|---|
| `check_gradients.py` | Kiểm chứng độ chính xác công thức Backpropagation trong `FeedforwardNN` bằng phương pháp sai phân hữu hạn trung tâm (so sánh gradient giải tích và gradient số cho cả `tanh`, `sigmoid`, `relu` với `lambda_l2 = 0.0` và `0.5`). |
| `run_q1.py` | Script chạy thực nghiệm Câu 1. Chạy 4 cấu hình trên 5 seed (`[42, 0, 1, 2, 3]`): `(i) Baseline`, `(ii) Early Stopping`, `(iii) L2`, `(iv) Early Stopping + L2`, sử dụng bộ siêu tham số đã tinh chỉnh import trực tiếp từ `configs/config.py` (`LAMBDA_L2 = 5.0`, `PATIENCE = 300`, `MIN_DELTA = 0.0`). Hỗ trợ cờ `--tune` để chạy tinh chỉnh siêu tham số trên Validation. |
| `run_q2.py` | Script chạy thực nghiệm Câu 2b. Cố định `RANDOM_SEED = 42`, nạp dữ liệu PJM, huấn luyện tuần tự 3 mô hình `(1) LSTM Baseline`, `(2) LSTM + Giảm Overfitting`, `(3) Stacked LSTM (2b-c)`, xuất bảng CSV và 3 biểu đồ PNG. |
| `cau_2b_lstm.ipynb` | Notebook tự chứa dành cho Google Colab/Jupyter cho Câu 2b: tự ghi lại mã nguồn vào thư mục làm việc, tải/đọc `PJME_hourly.csv`, chạy `run_q2_experiments()`, hiển thị bảng/ảnh trực tiếp và nén kết quả thành `q2_outputs.zip`. |

### 1.6. Thư mục `outputs/` & các file tài liệu/cấu hình khác

- `outputs/tables/`: Chứa kết quả dạng bảng `.csv` (`.gitkeep` giữ thư mục trống trên Git).
- `outputs/figures/`: Chứa ảnh biểu đồ `.png` độ phân giải 300 DPI (`.gitkeep` giữ thư mục trống trên Git).
- Tài liệu đề bài & hướng dẫn nhóm:
  - `Essay Final HK1-2627 (1).pdf`: Đề bài gốc của môn học.
  - `README.md`: Tài liệu tổng quan dự án, cấu trúc mã nguồn, bảng kết quả chuẩn hóa và quy trình đóng gói nộp bài.
  - `TONG_QUAN_VA_PHAN_CONG_CUOI_KY.md`, `CODING_GUIDELINES.md`, `TV3_SPEC_CAU_2B_LSTM.md`: Phân công nhiệm vụ, quy ước giao diện code và đặc tả chi tiết Câu 2b.
- Tài liệu báo cáo chính thức & bản thảo:
  - `52400217_52400230_52400186.docx` & `52400217_52400230_52400186.pdf`: Báo cáo tổng hợp hoàn chỉnh của nhóm chuẩn định dạng Khoa CNTT – TDTU.
  - `BAO_CAO_TV1_NGUYEN_ANH_HAO_52400186.md` (Phần 1b, 1e), `BAO_CAO_TV2_NGUYEN_TRONG_QUY_52400230.md` (Phần 1a, 1c, 1d), `BAO_CAO_CAU_2B_LSTM_52400217.md` (Trọn vẹn Câu 2b).
- Cấu hình dự án: `requirements.txt` (thư viện cần cài), `pyproject.toml` (cấu hình linter/formatter `ruff`), `.gitignore` (bỏ qua dữ liệu, CSV, `.venv`, file tạm khi push Git).

---

## 2. Chuẩn Bị Môi Trường Trước Khi Chạy

Mở terminal (PowerShell) tại thư mục gốc `d:\ML-final`:

```powershell
# 1. Tạo và kích hoạt môi trường ảo (khuyên dùng Python 3.10 - 3.12 vì TensorFlow giới hạn < 2.20)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đặt toàn bộ thư viện
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Kiểm tra dữ liệu đầu vào:**
> - **Câu 2b:** Tự động tải `PJME_hourly.csv` từ Kaggle (`robikscube/hourly-energy-consumption`) qua `kagglehub` và lưu cache vào `data/raw/PJME_hourly.csv` nếu máy chưa có (cần mạng ở lần đầu; trên máy bạn hiện đã có sẵn file này).
> - **Câu 1:** Không cần tải tay trước; nếu chưa có `data/concrete_data.csv` hay `data/raw/Concrete_Data.xls`, `run_q1.py` sẽ tự tải bộ Concrete UCI từ OpenML (cần có mạng ở lần chạy đầu tiên).

---

## 3. Cách Chạy Câu 1, Câu 2 và Từng Phần Nhỏ Bên Trong

Luôn đứng tại thư mục gốc `d:\ML-final` khi chạy các lệnh dưới đây.

### 3.1. Cách chạy Câu 1 và các phần nhỏ (`1a` – `1e`)

Trong codebase Câu 1, phần lý thuyết (`1a`) nằm trong báo cáo, còn code được chia thành các mô-đun tương ứng từng câu nhỏ và gộp thực nghiệm tại `run_q1.py`:

| Câu nhỏ | Nội dung tương ứng trong code | Lệnh chạy (PowerShell) |
|---|---|---|
| **Kiểm chứng `1a` / `1b`** *(Backpropagation)* | Kiểm tra đạo hàm giải tích so với sai phân hữu hạn trên `tanh`, `sigmoid`, `relu` (cả khi có và không có L2) | `python check_gradients.py` |
| **Kiểm thử riêng `1c`** *(Early Stopping)* | Chạy self-test kiểm tra `patience`, `min_delta`, lưu và khôi phục `best_weights` | `python src/q1_fnn/early_stopping.py` |
| **Kiểm thử riêng `1d`** *(L2 Regularization)* | Chạy self-test kiểm tra `compute_l2_loss`, `compute_l2_grad` và đảm bảo không phạt bias | `python src/q1_fnn/regularization.py` |
| **Chạy tinh chỉnh siêu tham số** *(tuỳ chọn)* | Grid search `lambda_l2`, `patience`, `min_delta` chỉ dựa trên Validation MSE | `python run_q1.py --tune` |
| **Chạy toàn bộ `1b` + `1c` + `1d` + `1e`** *(Thực nghiệm chính thức)* | Huấn luyện và so sánh đủ **4 cấu hình** `(i)`, `(ii)`, `(iii)`, `(iv)` qua 5 seeds `[42, 0, 1, 2, 3]` | `python run_q1.py` |

**Lưu ý nếu muốn chạy riêng lẻ từng cấu hình trong `1e`:**  
`run_q1.py` chạy gộp cả 4 cấu hình trong biến `EXPERIMENTS` (dòng 54–59 của `run_q1.py`) để xuất bảng so sánh và biểu đồ chung. Nếu chỉ muốn test nhanh 1 cấu hình, bạn có thể tạm giữ lại 1 phần tử trong danh sách `EXPERIMENTS`, nhưng lưu ý bước vẽ `plot_prediction_comparison` ở cuối hàm `run_experiments` cần đủ key của cấu hình `(i)`, `(ii)` và `(iii)`.

---

### 3.2. Cách chạy Câu 2b và các phần nhỏ (`2b-a`, `2b-b`, `2b-c`)

Tương tự Câu 1, phần `2b-a` là lý thuyết trong file báo cáo (`BAO_CAO_CAU_2B_LSTM_52400217.md`), còn toàn bộ thực nghiệm code của **`2b-b`** và **`2b-c`** được gom vào `run_q2.py` để đảm bảo dùng chung một pipeline dữ liệu và xuất bảng/biểu đồ so sánh trực tiếp:

| Câu nhỏ | Cấu hình chạy trong `run_q2.py` | Cách chạy |
|---|---|---|
| **`2b-b`** (Mô hình cơ bản & Giảm Overfitting) | Chạy `(1) LSTM Baseline` (1 tầng 64, 100 epochs, không EarlyStopping) và `(2) LSTM + Giảm Overfitting` (`Dropout=0.2`, `l2_reg=1e-5`, `EarlyStopping`, `ReduceLROnPlateau`) | Chạy chung qua `python run_q2.py` |
| **`2b-c`** (Nghiên cứu mở rộng) | Chạy `(3) Stacked LSTM (2b-c)` (2 tầng LSTM `64 -> 64`, `lr=3e-3` kèm các kỹ thuật điều chuẩn) | Chạy chung qua `python run_q2.py` |

**2 cách thực thi toàn bộ Câu 2b:**

1. **Cách 1 — Chạy trực tiếp bằng Python trên máy (khuyên dùng khi code local):**
   ```powershell
   python run_q2.py
   ```
2. **Cách 2 — Chạy bằng Jupyter Notebook / Google Colab:**
   - Mở file `cau_2b_lstm.ipynb` trên Google Colab (hoặc VS Code / JupyterLab).
   - Chọn `Runtime > Run all`. Notebook sẽ tự tạo mã nguồn trong thư mục làm việc, tải `PJME_hourly.csv` (hoặc yêu cầu upload nếu không tải được), chạy `run_q2_experiments()`, hiển thị ngay bảng kết quả cùng 3 biểu đồ và đóng gói thành file `q2_outputs.zip` để tải về.

**Mẹo chạy nhanh riêng từng cấu hình Câu 2b (nếu cần test nhanh trong Python):**  
Bạn có thể mở Python hoặc chỉnh tạm danh sách `experiments` (dòng 138–142 của `run_q2.py`) để giữ lại `"baseline"`, `"regularized"` hoặc `"extended"`, tuy nhiên để ra đủ 3 đường trên biểu đồ và bảng so sánh hoàn chỉnh thì nên chạy nguyên bản `python run_q2.py`.

---

## 4. Cách Xem Kết Quả Sau Khi Chạy

Sau khi chạy xong `run_q1.py` hoặc `run_q2.py`, bạn có thể xem kết quả ở **3 nơi**:

### 4.1. Xem trực tiếp trên màn hình Terminal
- `python check_gradients.py`: In ra sai số tương đối (`relative error`) và trạng thái `[PASS]` / `[FAIL]` cho từng hàm kích hoạt.
- `python run_q1.py`: In tiến trình từng seed/cấu hình (`Val_MSE`, `Test_MSE`, `Epochs_Ran`, `Best_Epoch`) và in bảng tổng hợp `Mean ± Std` ở cuối.
- `python run_q2.py`: In thống kê làm sạch dữ liệu PJM, số epoch chạy của từng mô hình LSTM và bảng so sánh chi tiết các chỉ số trên thang chuẩn hóa lẫn đơn vị gốc **MW**.

### 4.2. Xem bảng số liệu CSV trong `outputs/tables/`

- **Kết quả Câu 1:**
  - `outputs/tables/q1_results.csv`: Bảng tổng hợp `Mean ± Std` của 4 cấu hình qua 5 seeds (`Train_MSE`, `Val_MSE`, `Test_MSE`, `Test_RMSE`, `Test_MAE`, `Test_R2`, `Epochs_Ran`, `Best_Epoch`, `Argmin_Val_Epoch`).
  - `outputs/tables/q1_results_per_seed.csv`: Bảng chi tiết kết quả của từng seed (`42, 0, 1, 2, 3`).
  - `outputs/tables/q1_tuning_lambda.csv` và `outputs/tables/q1_tuning_early_stopping.csv`: Chỉ xuất hiện khi bạn chạy `python run_q1.py --tune`.
- **Kết quả Câu 2b:**
  - `outputs/tables/q2_dataset_summary.csv`: Thống kê chuỗi gốc PJM, cửa sổ 2 năm (`17,520` giờ) và các tập Train/Validation/Test (`Min_MW`, `Max_MW`, `Mean_MW`, `Std_MW`).
  - `outputs/tables/q2_results_comparison.csv`: Bảng so sánh 3 mô hình LSTM (`Num_Params`, `Epochs_Run`, `Best_Epoch`, `Train_Time_Sec`, `Train/Val_MSE_Scaled`, `Train/Val_MSE_MW2`, `Test_MSE`, `Test_RMSE`, `Test_MAE`, `Test_R2`).

**Cách mở file CSV dễ nhìn:**
- Trong **VS Code / Antigravity**: Click thẳng vào file `.csv` để xem dạng văn bản hoặc dùng extension xem bảng (như *Edit csv* / *Rainbow CSV* / *Excel Viewer*).
- Mở trực tiếp bằng **Microsoft Excel**.
- Hoặc in nhanh bằng PowerShell / Python:
  ```powershell
  python -c "import pandas as pd; print(pd.read_csv('outputs/tables/q1_results.csv').to_string(index=False))"
  python -c "import pandas as pd; print(pd.read_csv('outputs/tables/q2_results_comparison.csv').to_string(index=False))"
  ```

### 4.3. Xem biểu đồ PNG (300 DPI) trong `outputs/figures/`

Click trực tiếp vào file ảnh trong IDE (VS Code) hoặc mở bằng Windows Photos tại thư mục `outputs/figures/`:

- **8 biểu đồ của Câu 1:**
  - `q1_fnn_architecture.png`: Sơ đồ kiến trúc mạng FNN nhiều tầng ẩn cho bài toán hồi quy (Mục 1a).
  - `q1_config1_baseline_loss.png`: Đường Train/Val Loss của `(i) FNN Baseline` (seed 42).
  - `q1_config2_early_stopping_loss.png`: Đường Train/Val Loss của `(ii) FNN + Early Stopping` (có đánh dấu `Best_Epoch`).
  - `q1_config3_l2_loss.png`: Đường Train/Val Loss của `(iii) FNN + L2 Regularization`.
  - `q1_config4_es_l2_loss.png`: Đường Train/Val Loss của `(iv) FNN + Early Stopping + L2`.
  - `q1_validation_comparison.png`: So sánh trực tiếp đường Validation Loss của cả 4 cấu hình trên cùng đồ thị.
  - `q1_metrics_comparison.png`: Biểu đồ cột so sánh `Test_MSE`, `Test_RMSE`, `Test_MAE` (kèm thanh sai số std qua 5 seeds).
  - `q1_pred_comparison.png`: Đồ thị phân tán (Scatter) giá trị dự đoán so với thực tế (MPa) trên tập Test.

- **4 biểu đồ của Câu 2b:**
  - `q2_lstm_cell_architecture.png`: Sơ đồ cấu trúc bên trong ô nhớ LSTM gồm Cell State và 3 cổng điều khiển (Mục 2b-a).
  - `q2_loss_curves_comparison.png`: So sánh đường Train/Val MSE thuần (thang log) của cả 3 mô hình LSTM (`(1)`, `(2)`, `(3)`).
  - `q2_pred_vs_actual_test.png`: Đường dự đoán phụ tải điện (MW) so với thực tế trong 168 giờ liên tiếp (1 tuần) trên tập Test.
  - `q2_metrics_bar_comparison.png`: Biểu đồ cột so sánh `Test RMSE`, `Test MAE` (MW) và `Test R2` giữa 3 cấu hình LSTM.

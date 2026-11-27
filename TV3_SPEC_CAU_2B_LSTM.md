# Đặc Tả Nhiệm Vụ Toàn Diện — Thành Viên 3 (TV3): Câu 2b (LSTM) & Chủ Biên Báo Cáo

> **Mục đích file:** Tài liệu đặc tả tự chứa (self-contained specification) dành cho AI Assistant và Thành viên 3 (**Trần Hữu Nam — MSSV: `52400217`**) thực hiện **trọn vẹn Câu 2b (5.0 điểm)** và **vai trò Chủ biên báo cáo Word/PDF** cho đồ án cuối kỳ môn *Nhập môn Học máy (Introduction to Machine Learning)*.
> **Tham chiếu gốc:** [TONG_QUAN_VA_PHAN_CONG_CUOI_KY.md](TONG_QUAN_VA_PHAN_CONG_CUOI_KY.md) · [CODING_GUIDELINES.md](CODING_GUIDELINES.md) · `Essay Final HK1-2627 (1).pdf`

---

## 1. Thông Tin Chung & Phạm Vi Trách Nhiệm

- **Thành viên thực hiện (TV3):** Trần Hữu Nam (`52400217`)
- **Nhóm:** `52400217` (Nam - TV3) · `52400230` (Quý - TV2) · `52400186` (Hào - TV1)
- **Tên file báo cáo & gói nộp cuối:** `52400217_52400230_52400186.docx`, `52400217_52400230_52400186.pdf`, `52400217_52400230_52400186.zip`
- **Phạm vi công việc của TV3 (đã cập nhật gộp toàn bộ `2b-a`):**
  1. **Phần `2b-a` — Trình bày lý thuyết LSTM (2.0 điểm):** Trọn bộ 100% (cả cấu trúc/công thức, so sánh Vanilla RNN, **ví dụ minh họa huấn luyện & dự đoán trên chuỗi thời gian**, và **bảng/phần so sánh với các mô hình khác**).
  2. **Phần `2b-b` — Thực nghiệm & phân tích LSTM (2.0 điểm):** Triển khai LSTM cơ bản + các kỹ thuật giảm Overfitting trên bộ dữ liệu **PJM Hourly Energy Consumption**, so sánh trước/sau qua chỉ số và biểu đồ.
  3. **Phần `2b-c` — Nghiên cứu mở rộng (1.0 điểm):** Áp dụng 1 cải tiến cho LSTM (ví dụ **Stacked LSTM** hoặc **Bidirectional LSTM**), chạy thực nghiệm và phân tích hiệu quả so với mô hình cơ sở.
  4. **Chủ biên Báo cáo (Report Editor-in-Chief):** Tạo template Word chuẩn Khoa CNTT TDTU, ghép bài từ TV1 (`1b, 1e`) và TV2 (`1a, 1c, 1d`), hoàn thiện bìa, mục lục tự động, danh mục hình/bảng, TLTK và xuất PDF.

> [!CAUTION]
> **Ranh giới tuyệt đối giữa các thành viên:**
> - AI chỉ tạo/sửa các file thuộc phần Câu 2b (`src/q2_lstm/`, `run_q2.py`, `utils/plotting.py` phần dùng cho Q2, `configs/config.py` phần `Q2`, `outputs/` của Q2 và nội dung báo cáo Câu 2b).
> - **KHÔNG** chạm, sửa, hay tạo lại bất kỳ file nào thuộc **Câu 1 (`src/q1_fnn/`, `run_q1.py`)** của TV1 và TV2.

---

## 2. Cấu Hình Kỹ Thuật & Bộ Dữ Liệu Đã Chốt

### 2.1. Bộ dữ liệu: Hourly Energy Consumption (PJM)
- **Nguồn:** Kaggle — `robikscube/hourly-energy-consumption` (`https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption`)
- **Đặc điểm dữ liệu:** Gồm nhiều file CSV theo từng khu vực của lưới điện PJM (ví dụ `PJME_hourly.csv`, `AEP_hourly.csv`, `COMED_hourly.csv`...). Mỗi file gồm 2 cột:
  - `Datetime`: Mốc thời gian theo giờ (`YYYY-MM-DD HH:MM:SS`).
  - `[REGION]_MW`: Phụ tải tiêu thụ điện theo giờ tính bằng Megawatt (`MW`), ví dụ `PJME_MW` trong `PJME_hourly.csv`.
- **Quy ước chọn vùng & tiền xử lý bắt buộc:**
  1. Chọn **1 chuỗi tiêu biểu làm chuỗi chính** (khuyến nghị **`PJME_hourly.csv`**, cột mục tiêu **`PJME_MW`**; thiết kế tham số `data_path` / `target_col` linh hoạt để dễ đổi file CSV nếu cần).
  2. Chuyển `Datetime` sang kiểu `datetime`, **sắp xếp tăng dần theo thời gian** (`sort_values("Datetime")`).
  3. Xử lý bản ghi trùng giờ hoặc khuyết giờ (do chuyển giờ mùa hè/DST trong dữ liệu PJM): gộp trùng theo `Datetime` bằng trung bình (`groupby("Datetime").mean()`), kiểm tra và xử lý missing values nếu có (nội suy tuyến tính theo thời gian hoặc forward fill), **ghi nhận rõ số lượng bản ghi trước/sau làm sạch** để đưa vào báo cáo.
  4. **Chia dữ liệu theo thứ tự thời gian (Chronological Split):** `70% Train / 15% Validation / 15% Test` — **CẤM TUYỆT ĐỐI `shuffle=True`** trước khi chia để tránh rò rỉ dữ liệu tương lai (data leakage).
  5. **Chuẩn hóa dữ liệu (`MinMaxScaler` hoặc `StandardScaler`):** **CHỈ `fit` trên tập Train**, sau đó `transform` cho Train, Validation, Test.
  6. **Tạo chuỗi trượt (Sliding Window):** `seq_len = 24` (dùng 24 giờ quá khứ dự đoán giờ thứ 25; có thể thử `seq_len = 24` làm chuẩn và ghi chú rõ).
  7. *(Ghi chú tốc độ chạy)* Nếu toàn bộ chuỗi `PJME_hourly.csv` (>145,000 giờ) huấn luyện quá chậm trên CPU, có thể giữ toàn bộ chuỗi **hoặc** lấy cửa sổ nhiều năm gần nhất (ví dụ 3–5 năm cuối, ~26,000–43,800 giờ), miễn sao đủ lớn để huấn luyện ổn định, thể hiện rõ hiện tượng Overfitting ở Baseline và công bố minh bạch khoảng thời gian đã chọn trong báo cáo.

### 2.2. Framework & Tính Tái Lập
- **Framework duy nhất:** **TensorFlow / Keras** (`tensorflow>=2.15`, sử dụng `tensorflow.keras`). **Không** dùng PyTorch trong `src/q2_lstm/`.
- **Các thư viện phụ trợ được phép:** `numpy`, `pandas`, `scikit-learn` (`MinMaxScaler`/`StandardScaler`, `mean_squared_error`, `mean_absolute_error`, `r2_score`), `matplotlib`.
- **Tính tái lập (`RANDOM_SEED = 42`):** Cố định seed ở đầu `run_q2.py` và trước khi khởi tạo mô hình:
  ```python
  import os
  import random
  import numpy as np
  import tensorflow as tf

  RANDOM_SEED = 42
  os.environ["PYTHONHASHSEED"] = str(RANDOM_SEED)
  random.seed(RANDOM_SEED)
  np.random.seed(RANDOM_SEED)
  tf.random.set_seed(RANDOM_SEED)
  ```

---

## 3. Kiến Trúc Thư Mục & Hợp Đồng Giao Diện (Bắt Buộc Tuân Thủ)

Code phải khớp 100% cấu trúc và chữ ký hàm của [CODING_GUIDELINES.md](CODING_GUIDELINES.md) để TV1 (Hào - Code Integrator) ghép chung với Câu 1 không gặp lỗi:

```text
Endterm_ML_Project/
├── configs/
│   └── config.py                  # Chứa RANDOM_SEED = 42 & Q2_LSTM_CONFIG
├── data/
│   └── raw/                       # Chứa file CSV tải từ Kaggle (vd PJME_hourly.csv)
├── src/
│   └── q2_lstm/                   # [Nam - TV3 sở hữu 100%]
│       ├── __init__.py
│       ├── data_loader.py         # Đọc PJM CSV, làm sạch, split chronological, scale, sliding window
│       ├── lstm_model.py          # build_baseline_lstm, build_regularized_lstm, build_extended_lstm
│       └── train_eval.py          # train_forecaster, evaluate_forecaster (inverse scale -> metrics)
├── utils/
│   └── plotting.py                # Hàm vẽ chuẩn (dpi=300, figsize=(8,5), bảng màu chuẩn)
├── outputs/
│   ├── figures/                   # Lưu ảnh .png (300 DPI)
│   └── tables/                    # Lưu bảng .csv (làm tròn 4 chữ số thập phân)
├── run_q2.py                      # Script chạy toàn bộ 3 cấu hình & xuất toàn bộ hình/bảng
└── requirements.txt               # Khai báo tensorflow, numpy, pandas, scikit-learn, matplotlib
```

### 3.1. Quy tắc đường dẫn & Style Python (PEP 8)
- **Đường dẫn tương đối:** Tuyệt đối **không** hardcode đường dẫn riêng trên máy (như `C:\Users\...` hay `D:\...`). Luôn dùng `pathlib.Path`:
  ```python
  from pathlib import Path

  PROJECT_ROOT = Path(__file__).resolve().parents[2]  # trong src/q2_lstm/*.py
  FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
  TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
  ```
- **Type Hints & Google-style Docstrings:** Bắt buộc trên mọi hàm/lớp, ghi rõ shape mảng (`(N, seq_len, num_features)`).
- **Quy ước tên biến:** `num_samples`, `X`, `y`, `y_pred`, `lr`, `lambda_l2`, `patience`, `min_delta`, `train_loss`, `val_loss`, `test_loss`.

### 3.2. Interface Contracts bắt buộc cho `src/q2_lstm/`

#### A. `src/q2_lstm/data_loader.py`
```python
def create_sequences(
    data: np.ndarray,
    seq_len: int,
    target_col_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return X of shape (N, seq_len, num_features) and y of shape (N,)."""

def load_timeseries_data(
    seq_len: int = 24,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    csv_path: str | Path | None = None,
    target_col: str = "PJME_MW",
) -> dict[str, object]:
    """Split chronologically (NO random shuffle!) and fit scaler ONLY on train set.
    Return {'X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test', 'scaler', ...}."""
```
*(Lưu ý: giữ nguyên các key bắt buộc `'X_train'`, `'y_train'`, `'X_val'`, `'y_val'`, `'X_test'`, `'y_test'`, `'scaler'`; có thể bổ sung thêm key thông tin như `'test_timestamps'`, `'summary'` phục vụ vẽ biểu đồ theo thời gian và viết báo cáo).*

#### B. `src/q2_lstm/lstm_model.py`
```python
def build_baseline_lstm(
    input_shape: tuple[int, int],
    hidden_size: int = 64,
    dropout_rate: float = 0.0,
    l2_reg: float = 0.0,
    lr: float = 1e-3,
) -> tf.keras.Model:
    """Build single-layer Keras LSTM baseline model compiled with MSE loss."""

def build_extended_lstm(
    input_shape: tuple[int, int],
    hidden_sizes: tuple[int, int] = (64, 32),
    dropout_rate: float = 0.2,
    l2_reg: float = 1e-4,
    lr: float = 1e-3,
    bidirectional: bool = False,
) -> tf.keras.Model:
    """Build extended LSTM model (Stacked LSTM or Bidirectional LSTM) for 2b-c."""
```

#### C. `src/q2_lstm/train_eval.py`
```python
def evaluate_forecaster(
    model: object,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler: object | None = None,
) -> dict[str, object]:
    """Inverse-transform predictions if scaler is given, then return {
        'mse': float,
        'rmse': float,
        'mae': float,
        'r2': float,
        'y_true': np.ndarray,
        'y_pred': np.ndarray,
    }."""
```
*(Lưu ý quan trọng: Khi `scaler` được truyền vào, phải `inverse_transform` cả `y_test` và `y_pred` về đơn vị gốc **MW** rồi mới tính `mse`, `rmse`, `mae`, `r2` để các chỉ số mang ý nghĩa vật lý thực tế).*

---

## 4. Yêu Cầu Chi Tiết 3 Cấu Hình Thực Nghiệm (`run_q2.py`)

`run_q2.py` phải chạy trọn vẹn và so sánh công bằng trên **cùng tập dữ liệu Train/Val/Test và `seq_len`** cho 3 cấu hình:

| Cấu hình | Mục tiêu Rubric | Thiết kế đề xuất trong TensorFlow/Keras |
|---|---|---|
| **(1) LSTM Baseline** | `2b-b` (trước chống Overfitting) | 1 tầng `LSTM(units=128)` *(hoặc `64` — chọn dung lượng đủ lớn & số epoch phù hợp như `40–60` epochs, không Dropout, không L2, không Early Stopping)* để quan sát rõ khoảng cách giữa `train_loss` và `val_loss` (Overfitting). |
| **(2) LSTM + Giảm Overfitting** | `2b-b` (sau chống Overfitting) | Kết hợp các kỹ thuật chống Overfitting:<br>- **Dropout** (ví dụ `dropout=0.2` / lớp `Dropout(0.2)`)<br>- **L2 Regularization** (`kernel_regularizer=tf.keras.regularizers.l2(1e-4)`)<br>- **Early Stopping** (`tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, min_delta=1e-4, restore_best_weights=True)`)<br>*(Có thể kèm `ReduceLROnPlateau` nếu giúp hội tụ ổn định).* |
| **(3) Mô hình Mở rộng (`2b-c`)** | `2b-c` (cải tiến nâng cao) | **Stacked LSTM (2 tầng LSTM)** giữ nguyên **cùng bộ kỹ thuật chống Overfitting** (Dropout, L2, Early Stopping) và cùng `seq_len`/split như cấu hình (2) để cô lập đúng hiệu quả của cải tiến kiến trúc khi so sánh trực tiếp với cả (1) và (2) *(hoặc so sánh thêm Bidirectional LSTM nếu cần — nếu dùng Bidirectional phải giải thích rõ chỉ đọc hai chiều trên cửa sổ quá khứ $t-\text{seq\_len} \dots t-1$, không nhìn trước $y_t$)*. |

> [!IMPORTANT]
> **Kiểm chứng trung thực & Bảng siêu tham số:**
> - Sau khi chạy `run_q2.py`, phải đối chiếu trực tiếp `train_loss` và `val_loss` thực tế của Cấu hình (1) so với (2), và (2) so với (3) — **mọi nhận xét trong báo cáo phải bám đúng số liệu và hình ảnh thực tế thu được**.
> - Ghi lại đầy đủ **bảng siêu tham số (Hyperparameters)** của cả 3 cấu hình (`seq_len`, `hidden_size`, `dropout_rate`, `l2_reg`, `lr`, `batch_size`, `max_epochs`, `patience`, `min_delta`) để đưa vào mục `2b-b` và `2b-c`.

### 4.1. Quy chuẩn biểu đồ & bảng xuất ra (`outputs/`)
Theo Mục 6 của [CODING_GUIDELINES.md](CODING_GUIDELINES.md):
- **Biểu đồ (`.png`, `dpi=300`, `bbox_inches="tight"`, `figsize=(8, 5)`):**
  - Cỡ chữ: Tiêu đề `13pt` (đậm), nhãn trục `11pt`, số trục & chú thích `10pt`.
  - Bảng màu thống nhất:
    - `Train`: `#1F77B4` (xanh dương)
    - `Validation / Predicted`: `#D62728` (đỏ)
    - `Baseline / Reference / Actual`: `#7F7F7F` (xám, nét đứt `--`) hoặc `#1F77B4` cho Actual khi đối chiếu Predicted `#D62728`
    - `Best / Extended`: `#2CA02C` (xanh lá)
  - Các biểu đồ tối thiểu cần xuất:
    1. `q2_loss_curves_comparison.png`: Learning curves (`Train Loss` vs `Val Loss`) của cả 3 cấu hình để thấy rõ hiệu quả giảm Overfitting.
    2. `q2_pred_vs_actual_test.png`: Đường dự đoán vs giá trị thực tế (`MW`) trên một đoạn liên tiếp tiêu biểu của tập Test (ví dụ 168 giờ = 1 tuần đầu hoặc cuối tập Test để đường biểu đồ rõ nét, không bị nén đặc).
    3. `q2_metrics_bar_comparison.png` *(khuyến khích)*: Biểu đồ cột so sánh `RMSE`, `MAE`, $R^2$ giữa 3 cấu hình.
- **Bảng số liệu (`.csv`, làm tròn đúng 4 chữ số thập phân `f"{val:.4f}"`):**
  1. `outputs/tables/q2_dataset_summary.csv`: Số mẫu gốc, số mẫu sau làm sạch, số mẫu Train/Val/Test, khoảng thời gian từng tập, Min/Max/Mean/Std (MW).
  2. `outputs/tables/q2_results_comparison.csv`: Bảng tổng hợp `Model`, `Train_Loss_Final`, `Val_Loss_Best`, `Epochs_Run`, `Test_MSE`, `Test_RMSE`, `Test_MAE`, `Test_R2` cho cả 3 cấu hình (trên đơn vị gốc `MW`).

---

## 5. Yêu Cầu Chi Tiết Phần Báo Cáo Word (`2b-a`, `2b-b`, `2b-c`)

Khi sinh nội dung báo cáo (bằng tiếng Việt học thuật chuẩn mực, không đạo văn, không dùng văn phong chat AI), cần phủ kín **100% Rubric Câu 2b**:

### 5.1. Phần `2b-a`: Trình bày lý thuyết (2.0 điểm)
1. **Kiến trúc & Công thức toán học của LSTM:**
   - Mô tả trực giác luồng dữ liệu qua 1 LSTM cell tại bước thời gian $t$: nhận $x_t$, $h_{t-1}$, $C_{t-1}$, xuất ra $h_t$, $C_t$.
   - Trình bày đầy đủ 4 thành phần: **Cell State** ($C_t$), **Forget Gate** ($f_t$), **Input Gate** ($i_t$ và trạng thái ứng viên $\tilde{C}_t$), **Output Gate** ($o_t$), kèm **đầy đủ 6 phương trình chuẩn** (ghi bằng cú pháp LaTeX sạch để dễ chuyển sang Word OMML Cambria Math).
2. **Cơ chế lưu trữ và quên thông tin so với Vanilla RNN:**
   - So sánh trực diện phương trình cập nhật trạng thái ẩn của Vanilla RNN ($h_t = \tanh(W_h h_{t-1} + W_x x_t + b)$) với đường truyền cộng tuyến tính của Cell State trong LSTM ($C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$).
   - Giải thích rõ tại sao Vanilla RNN bị **triệt tiêu/bùng nổ gradient (vanishing/exploding gradient)** khi truyền ngược qua chuỗi dài và cách LSTM khắc phục nhờ *constant error carousel / gradient highway* điều tiết bởi $f_t$.
3. **Ví dụ minh họa quy trình huấn luyện & dự đoán trên chuỗi thời gian (bắt buộc):**
   - Dùng ngay bài toán **dự báo phụ tải điện PJM theo giờ** với ví dụ số nhỏ trực quan (ví dụ cửa sổ trượt `seq_len = 3` giờ liên tiếp $[x_1, x_2, x_3]$ để dự đoán giờ thứ 4 $\hat{y}_4$).
   - Minh họa từng bước:
     - *Giai đoạn chuẩn bị:* Chuẩn hóa Min-Max về $[0, 1]$, tạo cặp mẫu $(X, y)$ bằng Sliding Window.
     - *Giai đoạn huấn luyện (Training):* Khởi tạo $h_0 = 0, C_0 = 0$; lặp qua $t=1 \rightarrow 3$ tính $f_t, i_t, \tilde{C}_t, C_t, o_t, h_t$; đưa $h_3$ qua lớp Dense/Linear ra $\hat{y}_4$; tính hàm mất mát MSE; lan truyền ngược theo thời gian (**BPTT**) để cập nhật trọng số bằng Adam.
     - *Giai đoạn dự đoán (Inference):* Đưa 3 giá trị giờ gần nhất đã scale qua mô hình đã học $\rightarrow$ nhận $\hat{y}_{t+1}$ $\rightarrow$ biến đổi ngược (*inverse transform*) về đơn vị `MW`.
4. **So sánh LSTM với các mô hình học máy khác (bắt buộc):**
   - Bảng so sánh tổng hợp + đoạn phân tích nhận xét chi tiết giữa **5 mô hình**: **LSTM**, **Vanilla RNN**, **ARIMA**, **Linear Regression**, và **Random Forest Regression**.
   - Các tiêu chí so sánh rõ ràng: *Bản chất mô hình (tuyến tính/phi tuyến/thống kê/tuần tự)*, *Khả năng nắm bắt phụ thuộc ngắn & dài hạn*, *Cách xử lý dữ liệu thời gian (trực tiếp chuỗi hay phải tạo biến trễ lag features thủ công)*, *Yêu cầu dữ liệu & chi phí huấn luyện*, *Ưu điểm & nhược điểm điển hình trong dự báo chuỗi thời gian*.

### 5.2. Phần `2b-b`: Thực nghiệm & phân tích (2.0 điểm)
- Mô tả bộ dữ liệu **PJM Hourly Energy Consumption** (khu vực đã chọn, số dòng, đơn vị MW, xử lý trùng/thiếu giờ, biểu đồ hoặc thống kê mô tả).
- Mô tả chiến lược chia Train/Validation/Test theo thời gian (`70% / 15% / 15%`), chuẩn hóa không rò rỉ dữ liệu, cấu trúc `seq_len`.
- Trình bày kết quả **(1) LSTM Baseline** và **(2) LSTM + Giảm Overfitting** (nêu rõ nguyên lý từng kỹ thuật Dropout, L2 Regularization, Early Stopping đã dùng).
- Đưa bảng số liệu `MSE`, `RMSE`, `MAE`, $R^2$ (khớp tuyệt đối với `outputs/tables/q2_results_comparison.csv`) và chèn các hình `outputs/figures/*.png`, phân tích rõ mức cải thiện và khả năng kiểm soát Overfitting.

### 5.3. Phần `2b-c`: Nghiên cứu mở rộng (1.0 điểm)
- Trình bày động cơ và kiến trúc của cải tiến đã chọn (ví dụ **Stacked LSTM** 2 tầng + tối ưu siêu tham số).
- So sánh trực tiếp bảng chỉ số & biểu đồ giữa mô hình mở rộng và mô hình cơ sở (cả Baseline lẫn bản chống Overfitting).
- Phân tích sâu nguyên nhân tăng/giảm độ chính xác, chi phí tính toán (số tham số, thời gian train/epoch) và kết luận rút ra.

### 5.4. Quy chuẩn định dạng Word Khoa CNTT — TDTU
- Khổ **A4**; lề trái `3.5 cm`, phải `2 cm`, trên `3.5 cm`, dưới `3 cm`; Header/Footer `1.27 cm`.
- Văn bản thường: `Times New Roman` `13pt`, căn đều 2 bên (*Justify*), dãn dòng `1.5`, `Before 0pt`, `After 6pt`, thụt đầu dòng `1.27 cm`.
- Tên bảng đặt **phía trên** (`Bảng X.Y: ...`), tên hình đặt **phía dưới** (`Hình X.Y: ...`).
- Tất cả công thức toán học và ký hiệu biến trong đoạn văn phải đánh dấu rõ để chuyển sang **Equation OMML (Cambria Math)**.

---

## 6. Thứ Tự Thực Thi Đề Xuất Cho AI

Khi được yêu cầu thực hiện nhiệm vụ từ file này, AI cần thực hiện theo đúng trình tự sau:
1. **Kiểm tra dữ liệu đầu vào:** Xác nhận file CSV PJM trong thư mục dữ liệu (nếu chưa có trong workspace thì hướng dẫn tải/đặt đúng vào `data/raw/` hoặc kiểm tra đường dẫn tương đối).
2. **Sinh mã nguồn chuẩn Interface Contract:** Tạo `configs/config.py` (chứa phần cấu hình Q2), `utils/plotting.py`, `src/q2_lstm/{__init__.py,data_loader.py,lstm_model.py,train_eval.py}`, `run_q2.py` và `requirements.txt`.
3. **Chạy thực nghiệm & kiểm chứng tái lập:** Chạy `python run_q2.py`, xác nhận không lỗi `FileNotFoundError`/`ModuleNotFoundError`, chạy 2 lần với `RANDOM_SEED = 42` ra kết quả đồng nhất, kiểm tra các file trong `outputs/tables/*.csv` và `outputs/figures/*.png`.
4. **Viết báo cáo Câu 2b (`2b-a`, `2b-b`, `2b-c`):** Sinh file markdown/docx nội dung Câu 2b sử dụng **100% số liệu thật** đọc từ `outputs/tables/*.csv` và dẫn đúng tên các hình đã xuất ở `outputs/figures/*.png`.
5. **Kiểm tra Checklist nghiệm thu (AI Hygiene):**
   - [ ] Không sửa/xóa bất kỳ file nào của Câu 1.
   - [ ] Không import PyTorch trong `src/q2_lstm/`; chỉ dùng TensorFlow/Keras + NumPy/Pandas/Scikit-learn/Matplotlib.
   - [ ] Dữ liệu chia theo thứ tự thời gian, không shuffle; scaler chỉ `fit` trên tập Train.
   - [ ] Metrics (`MSE`, `RMSE`, `MAE`, $R^2$) tính sau khi `inverse_transform` về đơn vị `MW`.
   - [ ] Toàn bộ đường dẫn dùng `pathlib.Path`, chạy được từ thư mục gốc project.
   - [ ] Báo cáo đủ 4 ý `2b-a`, đủ so sánh trước/sau `2b-b`, đủ so sánh cải tiến `2b-c`, số liệu khớp 100% với CSV.

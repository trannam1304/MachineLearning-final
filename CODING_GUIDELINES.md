# Quy Chuẩn Code & Hợp Đồng Giao Diện Nhóm (Coding Guidelines)

> **Mục đích:** Đảm bảo 3 thành viên (kể cả khi dùng AI hỗ trợ viết code) tạo ra mã nguồn đồng bộ về đặt tên, ký hiệu toán học, cấu trúc thư mục, định dạng biểu đồ và tương thích 100% khi ghép bài — **không cần dùng Git**.
>
> **Cách dùng cho AI:** Trước khi nhờ AI sinh code cho phần của mình, hãy đính kèm file này (hoặc copy mục 3, 4, 5, 6 tương ứng phần việc của bạn) vào prompt.

---

## 1. Quy Trình Làm Riêng & Ghép File (Không Dùng Git)

Nhóm sử dụng **1 thư mục Google Drive chung** (hoặc gửi file qua nhóm chat kèm đúng tên phiên bản) với cấu trúc thư mục gốc thống nhất:

```text
Endterm_ML_Project/
├── configs/
│   └── config.py                  # Toàn bộ siêu tham số & RANDOM_SEED = 42
├── src/
│   ├── q1_fnn/                    # Câu 1 (Bắt buộc tự cài đặt bằng NumPy)
│   │   ├── data_loader.py         # [Hào - TV1] Tải, tiền xử lý Concrete UCI, chia Train/Val/Test
│   │   ├── metrics.py             # [Hào - TV1] MSE, RMSE, MAE
│   │   ├── fnn_model.py           # [Hào - TV1] Forward, Backprop, Gradient Descent
│   │   ├── early_stopping.py      # [Quý - TV2] EarlyStopping + lưu/khôi phục best_weights
│   │   └── regularization.py      # [Quý - TV2] L2 loss & L2 gradient
│   └── q2_lstm/                   # [Nam - TV3] Câu 2b (LSTM chuỗi thời gian)
│       ├── data_loader.py
│       ├── lstm_model.py
│       └── train_eval.py
├── utils/
│   └── plotting.py                # [Hào + Nam] Style chung cho toàn bộ biểu đồ
├── outputs/
│   ├── figures/                   # Ảnh biểu đồ (.png, 300 DPI) chèn vào Word
│   └── tables/                    # Bảng số liệu (.csv) đối chiếu vào Word
├── run_q1.py                      # [Hào - TV1] Chạy đủ 4 cấu hình Câu 1 & xuất hình/bảng
├── run_q2.py                      # [Nam - TV3] Chạy baseline + chống overfitting + mở rộng Câu 2b
├── requirements.txt
└── pyproject.toml
```

### Quy tắc chia sẻ để không ghi đè mất code
1. **Mỗi file thuộc quyền sở hữu của đúng 1 người** (đã đánh dấu `[Hào - TV1]`, `[Quý - TV2]`, `[Nam - TV3]` ở trên). Không tự ý sửa file của người khác rồi gửi đè; nếu cần đổi giao diện hàm, nhắn thống nhất trước.
2. **Đặt tên khi gửi sửa đổi qua Zalo/Drive:** Nếu gửi lại bản cập nhật, ghi rõ phiên bản hoặc ngày giờ (VD: `early_stopping_v2_2711.py`), người nhận đổi về đúng tên chuẩn trong cây thư mục khi ghép.
3. **Tuyệt đối không hardcode đường dẫn riêng trên máy** (cấm kiểu `C:\Users\TenBan\Desktop\data.csv`). Luôn dùng đường dẫn tương đối qua `pathlib.Path`:
   ```python
   from pathlib import Path

   PROJECT_ROOT = Path(__file__).resolve().parents[2]
   FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
   ```

---

## 2. Quy Chuẩn Đặt Tên & Style Python (PEP 8)

- **Tên file / module / thư mục:** `snake_case` (VD: `early_stopping.py`, `data_loader.py`).
- **Tên Class:** `PascalCase` (VD: `FeedforwardNN`, `EarlyStopping`, `CNNClassifier`, `LSTMForecaster`).
- **Tên hàm / phương thức / biến:** `snake_case` (VD: `train_val_test_split`, `val_loss`, `best_weights`).
- **Hằng số & cấu hình toàn cục:** `UPPER_SNAKE_CASE` (VD: `RANDOM_SEED = 42`, `DEFAULT_DPI = 300`).
- **Type Hints & Docstring:** Bắt buộc dùng Type Hints ở chữ ký hàm và Docstring kiểu Google (ngắn gọn, ghi rõ shape mảng/tensor).
- **Tính tái lập (Reproducibility):** Luôn đặt `RANDOM_SEED = 42` cố định cho `random`, `numpy`, và `torch`/`tensorflow`.

Mẫu chuẩn một hàm/phương thức:
```python
def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MSE, RMSE, and MAE for regression evaluation.

    Args:
        y_true: Ground-truth target array of shape (N,) or (N, 1).
        y_pred: Predicted target array of shape (N,) or (N, 1).

    Returns:
        Dictionary containing keys 'mse', 'rmse', and 'mae'.
    """
```

---

## 3. Quy Ước Ký Hiệu Toán Học ↔ Tên Biến (Khớp Code & Báo Cáo Word)

| Khái niệm | Ký hiệu trong Word (OMML) | Tên biến chuẩn trong Python |
|---|---|---|
| Số mẫu dữ liệu | $N$ hoặc $m$ | `num_samples` |
| Đầu vào, nhãn thật, dự đoán | $X, y, \hat{y}$ | `X`, `y`, `y_pred` |
| Ma trận trọng số, bias tầng $l$ | $W^{[l]}, b^{[l]}$ | `weights["W1"]`, `weights["b1"]`... |
| Tổng có trọng số, kích hoạt tầng $l$ | $Z^{[l]}, A^{[l]}$ | `Z`, `A` |
| Gradient theo trọng số, bias | $\nabla_{W^{[l]}} \mathcal{L}, \nabla_{b^{[l]}} \mathcal{L}$ | `dW`, `db` |
| Tốc độ học (Learning rate) | $\eta$ hoặc $\alpha$ | `lr` |
| Hệ số phạt L2 (Weight decay) | $\lambda$ | `lambda_l2` |
| Tham số Early Stopping | `patience`, $\delta_{\min}$ (`min_delta`) | `patience`, `min_delta` |
| Lỗi tập Train / Validation / Test | $\mathcal{L}_{\text{train}}, \mathcal{L}_{\text{val}}, \mathcal{L}_{\text{test}}$ | `train_loss`, `val_loss`, `test_loss` |

---

## 4. Ràng Buộc Thư Viện (Cực Kỳ Quan Trọng)

- **Câu 1 (`src/q1_fnn/` & `run_q1.py`):**
  - **ĐƯỢC PHÉP:** `numpy`, `pandas`, `matplotlib`, `scikit-learn` *(CHỈ dùng cho tiền xử lý dữ liệu, chia tập Train/Val/Test và tính chỉ số đánh giá)*.
  - **CẤM TUYỆT ĐỐI:** `torch`, `tensorflow`, `keras`, `jax`, `sklearn.neural_network.MLPRegressor` hoặc bất kỳ thư viện xây dựng/huấn luyện mạng nơ-ron hay autograd nào.
- **Câu 2 (`src/q2_lstm/` & `run_q2.py`):**
  - Được phép dùng thư viện Deep Learning (`torch` hoặc `tensorflow`/`keras`). Nam chọn **1 framework duy nhất** cho gọn môi trường cài đặt.

---

## 5. Hợp Đồng Giao Diện (Interface Contracts)

> Các thành viên **giữ nguyên chính xác tên class, tên hàm, tham số và kiểu trả về** dưới đây để ghép code chạy ngay không cần chỉnh sửa chéo.

### 5.1. Câu 1 — Giao tiếp giữa TV1 (`FNN`) và TV2 (`EarlyStopping`, `L2`)

#### A. `src/q1_fnn/metrics.py` *(TV1 phụ trách)*
```python
def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Return {'mse': float, 'rmse': float, 'mae': float}."""
```

#### B. `src/q1_fnn/early_stopping.py` *(TV2 phụ trách)*
```python
class EarlyStopping:
    """Monitor validation loss and store/restore the best model weights."""

    def __init__(self, patience: int = 20, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: float = float("inf")
        self.best_epoch: int = 0
        self.counter: int = 0
        self.best_weights: dict[str, np.ndarray] | None = None

    def step(
        self,
        epoch: int,
        val_loss: float,
        weights: dict[str, np.ndarray],
    ) -> bool:
        """Update state on current val_loss.

        Save a deep copy of `weights` if `val_loss < self.best_loss - self.min_delta`.
        Returns True when training should stop (`self.counter >= self.patience`).
        """

    def restore_best_weights(self) -> dict[str, np.ndarray] | None:
        """Return a deep copy of the best saved weights."""
```

#### C. `src/q1_fnn/regularization.py` *(TV2 phụ trách)*
```python
def compute_l2_loss(
    weights: dict[str, np.ndarray],
    lambda_l2: float,
    num_samples: int,
) -> float:
    """Compute L2 penalty term added to MSE objective (apply to W* only, not b*)."""

def compute_l2_grad(
    weight_matrix: np.ndarray,
    lambda_l2: float,
    num_samples: int,
) -> np.ndarray:
    """Compute L2 gradient contribution d(L2)/dW matching the loss definition."""
```
*(Lưu ý quan trọng: TV2 cần đảm bảo hệ số $1/2$ hoặc $1/(2m)$ trong `compute_l2_loss` khớp toán học chính xác với `compute_l2_grad` và khớp với phần chứng minh trong báo cáo Word!)*

#### D. `src/q1_fnn/fnn_model.py` *(TV1 phụ trách)*
```python
class FeedforwardNN:
    """Multi-layer Feedforward Neural Network implemented from scratch with NumPy."""

    def __init__(
        self,
        layer_dims: list[int],
        activation: str = "relu",
        lr: float = 0.01,
        lambda_l2: float = 0.0,
        seed: int = 42,
    ) -> None: ...

    def get_weights(self) -> dict[str, np.ndarray]:
        """Return deep copy of weights dict {'W1': ..., 'b1': ..., ...}."""

    def set_weights(self, weights: dict[str, np.ndarray]) -> None:
        """Load deep copy of weights dict into model parameters."""

    def forward(self, X: np.ndarray) -> np.ndarray: ...

    def predict(self, X: np.ndarray) -> np.ndarray: ...

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 500,
        batch_size: int | None = None,
        early_stopping: EarlyStopping | None = None,
    ) -> dict[str, list[float]]:
        """Train model and return {'train_loss': [...], 'val_loss': [...]}."""
```

---

### 5.2. Câu 2b — Giao diện chuẩn cho LSTM (`src/q2_lstm/`) *(Nam - TV3 phụ trách)*

> Nam chuẩn hóa đầu ra thực nghiệm theo 1 cấu trúc thống nhất để dễ lập bảng so sánh và vẽ biểu đồ cho cả 3 cấu hình: `(1) LSTM Baseline`, `(2) LSTM + Giảm Overfitting`, `(3) Mô hình Mở rộng (2b-c)`.

- **`data_loader.py`:**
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
  ) -> dict[str, object]:
      """Split chronologically (NO random shuffle!) and fit scaler ONLY on train set.
      Return {'X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test', 'scaler'}."""
  ```
  *(Lưu ý: Dữ liệu chuỗi thời gian **bắt buộc chia theo thứ tự thời gian**, không shuffle ngẫu nhiên trước khi chia để tránh rò rỉ dữ liệu tương lai!)*
- **`lstm_model.py`:**
  - `build_baseline_lstm(input_shape: tuple[int, int], hidden_size: int = 64, dropout_rate: float = 0.0) -> object`
  - `build_extended_lstm(input_shape: tuple[int, int], ...) -> object` *(phần 2b-c: Stacked LSTM / Bidirectional LSTM / tuned model)*
- **`train_eval.py`:**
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

---

## 6. Quy Chuẩn Biểu Đồ & Xuất Bảng (`utils/plotting.py`)

Để biểu đồ của Câu 1 (TV1) và Câu 2 (TV3) đồng bộ khi chèn vào báo cáo Word:
- **Kích thước ảnh:** `figsize = (8, 5)` cho learning curves; `figsize = (7, 6)` cho confusion matrix.
- **Độ phân giải & định dạng:** `dpi = 300`, lưu file `.png` với `bbox_inches="tight"`.
- **Cỡ chữ tối thiểu trên hình:** Tiêu đề `13pt` (đậm), nhãn trục `11pt`, số trên trục & chú thích `10pt`.
- **Bảng màu thống nhất:**
  - `Train`: `#1F77B4` (xanh dương)
  - `Validation / Predicted`: `#D62728` (đỏ)
  - `Baseline / Reference`: `#7F7F7F` (xám, nét đứt `--`)
  - `Best / Extended`: `#2CA02C` (xanh lá)
- **Bảng số liệu:** Làm tròn thống nhất **4 chữ số thập phân** (`f"{val:.4f}"`), lưu bản `.csv` vào `outputs/tables/` để TV3 copy chính xác vào bảng Word.

---

## 7. Checklist "AI Hygiene" Trước Khi Gửi File Cho Nhóm

- [ ] Đã xóa toàn bộ lời dẫn chat của AI hoặc comment dư thừa kiểu `# Here is the updated code...`.
- [ ] Đã chạy kiểm thử độc lập file/script từ đầu đến cuối, không báo `FileNotFoundError` hoặc `ModuleNotFoundError`.
- [ ] Đã đặt `RANDOM_SEED = 42` và kiểm tra kết quả chạy 2 lần cho ra cùng số liệu.
- [ ] Nếu là file thuộc **Câu 1**: Kiểm tra kỹ phần `import` **không chứa** `torch`, `tensorflow`, `keras`, `MLPRegressor`.
- [ ] Đã format code sạch sẽ (nếu cài `ruff`: chạy `ruff check .` và `ruff format .`).

# BÁO CÁO TIỂU LUẬN CUỐI KỲ — PHẦN PHỤ TRÁCH CỦA THÀNH VIÊN 1 (TV1)

> **Họ và tên:** Nguyễn Anh Hào — **MSSV:** `52400186`  
> **Phạm vi phụ trách:** Câu 1 — Mục **1b (Cài đặt ứng dụng)** & Mục **1e (Thực nghiệm và đánh giá)**  
> **Lưu ý định dạng dành cho Chủ biên ghép Word (Trần Hữu Nam – TV3):**  
> - Khổ giấy A4; Lề trái `3.5 cm`, phải `2.0 cm`, trên `3.5 cm`, dưới `3.0 cm`; Header/Footer `1.27 cm`.  
> - Văn bản thường: `Times New Roman 13pt`, màu đen, căn đều hai bên, dãn dòng `1.5`, `Before 0pt`, `After 6pt`, thụt đầu dòng `1.27 cm`.  
> - Đề mục cấp 2 (`X.Y Tên`): `14pt`, đậm; Đề mục cấp 3 (`X.Y.Z Tên`): `14pt`, đậm + nghiêng; căn trái, dãn dòng `1.5`, `Before/After 6pt`.  
> - Bảng: tiêu đề đặt **phía trên** (`Bảng X.Y: ...`, `13pt`, căn giữa), hàng đầu đậm, nền `#F2F2F2`; Hình: ảnh căn giữa, tiêu đề đặt **phía dưới** (`Hình X.Y: ...`, `13pt`, hơi nghiêng).  
> - Công thức & biến số toán học (kể cả trong đoạn văn như $X$, $y$, $\hat{y}$, $W^{[l]}$, $b^{[l]}$, $\lambda$, $\eta$): **chuyển sang Equation Word (OMML, font Cambria Math)** khi đưa vào `.docx`.

---

# CÂU 1: XÂY DỰNG VÀ HUẤN LUYỆN MẠNG NƠ-RON TRUYỀN THẲNG (FNN) CHO BÀI TOÁN HỒI QUY

## 1b. Cài đặt ứng dụng

### 1.2.1. Mô tả bộ dữ liệu thực tế Concrete Compressive Strength

Để đánh giá thuật toán lan truyền ngược (*Backpropagation*) trên mạng nơ-ron truyền thẳng (*Feedforward Neural Network* – FNN) tự cài đặt cho bài toán hồi quy phi tuyến, nhóm lựa chọn bộ dữ liệu **Concrete Compressive Strength** (Dataset #165) từ kho dữ liệu **UCI Machine Learning Repository** (nguồn chính thức: `https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength`, tác giả Prof. I-Cheng Yeh).

Bộ dữ liệu gồm $N = 1030$ mẫu thí nghiệm thực tế trong phòng thí nghiệm về cường độ chịu nén của bê tông, không có giá trị bị khuyết thiếu (*missing values* = $0$), trong đó có $25$ dòng dữ liệu trùng lặp trong bản gốc UCI #165 (được giữ nguyên theo thông lệ chuẩn khi chia tập ngẫu nhiên để đảm bảo số lượng $N = 1030$ mẫu) [1]. Mỗi mẫu gồm $n_0 = 8$ biến đầu vào định lượng liên tục mô tả thành phần vật liệu và tuổi dưỡng hộ bê tông, cùng $1$ biến mục tiêu đầu ra là cường độ chịu nén thực tế đo bằng đơn vị Megapascal ($\text{MPa}$). Thống kê mô tả chi tiết của từng thuộc tính được trình bày trong Bảng 1.2.

**Bảng 1.2: Thống kê mô tả các đặc trưng đầu vào và biến mục tiêu của bộ dữ liệu Concrete Compressive Strength ($N = 1030$)**

| Tên biến (code) | Ý nghĩa & Đơn vị | Số mẫu | Trung bình | Độ lệch chuẩn | Giá trị nhỏ nhất | Trung vị (50%) | Giá trị lớn nhất |
|---|---|---:|---:|---:|---:|---:|---:|
| `cement` | Xi măng ($\text{kg/m}^3$) | 1030 | 281.17 | 104.51 | 102.00 | 272.90 | 540.00 |
| `slag` | Xỉ lò cao nghiền mịn ($\text{kg/m}^3$) | 1030 | 73.90 | 86.28 | 0.00 | 22.00 | 359.40 |
| `fly_ash` | Tro bay ($\text{kg/m}^3$) | 1030 | 54.19 | 64.00 | 0.00 | 0.00 | 200.10 |
| `water` | Nước trộn ($\text{kg/m}^3$) | 1030 | 181.57 | 21.35 | 121.80 | 185.00 | 247.00 |
| `superplasticizer` | Phụ gia siêu dẻo ($\text{kg/m}^3$) | 1030 | 6.20 | 5.97 | 0.00 | 6.40 | 32.20 |
| `coarse_agg` | Cốt liệu thô / Đá ($\text{kg/m}^3$) | 1030 | 972.92 | 77.75 | 801.00 | 968.00 | 1145.00 |
| `fine_agg` | Cốt liệu mịn / Cát ($\text{kg/m}^3$) | 1030 | 773.58 | 80.18 | 594.00 | 779.50 | 992.60 |
| `age` | Tuổi dưỡng hộ (ngày) | 1030 | 45.66 | 63.17 | 1.00 | 28.00 | 365.00 |
| `strength` *(Mục tiêu)* | Cường độ nén ($\text{MPa}$) | 1030 | 35.82 | 16.71 | 2.33 | 34.44 | 82.60 |

Quan sát Bảng 1.2 cho thấy các đặc trưng đầu vào có miền giá trị chênh lệch rất lớn giữa các cột (chẳng hạn `coarse_agg` dao động từ $801.00$ đến $1145.00\text{ kg/m}^3$, trong khi `superplasticizer` chỉ từ $0.00$ đến $32.20\text{ kg/m}^3$). Do đó, bước chuẩn hóa dữ liệu là bắt buộc để tránh sự áp đảo về thang đo của các đặc trưng lớn và giúp thuật toán Gradient Descent hội tụ ổn định.

### 1.2.2. Quy trình tiền xử lý, chia tập dữ liệu và chuẩn hóa

Quy trình tiền xử lý được cài đặt tập trung trong mô-đun `src/q1_fnn/data_loader.py` với hạt giống ngẫu nhiên cố định $\text{seed} = 42$ nhằm đảm bảo khả năng tái lập kết quả 100%:

1. **Làm sạch dữ liệu:** Nạp dữ liệu từ `data/concrete_data.csv` (hoặc tự động tải từ kho UCI/OpenML nếu chưa có bản lưu cục bộ), kiểm tra giá trị khuyết thiếu và ép kiểu số thực `float64` với ma trận đặc trưng $X \in \mathbb{R}^{1030 \times 8}$ và vector mục tiêu $y \in \mathbb{R}^{1030 \times 1}$.
2. **Phân chia dữ liệu (Train / Validation / Test):** Sử dụng hàm `train_test_split` của `scikit-learn` để chia dữ liệu thành 3 tập độc lập theo tỷ lệ 70% - 15% - 15%:
   - Tập huấn luyện (*Training set*): $N_{\text{train}} = 721$ mẫu (70%), dùng để tính gradient và cập nhật tham số $(W, b)$.
   - Tập kiểm định (*Validation set*): $N_{\text{val}} = 154$ mẫu (15%), dùng để theo dõi khả năng tổng quát hóa qua từng epoch, kích hoạt Early Stopping và lựa chọn siêu tham số.
   - Tập kiểm thử (*Testing set*): $N_{\text{test}} = 155$ mẫu (15%), giữ độc lập hoàn toàn trong suốt quá trình huấn luyện và chỉ dùng đánh giá cuối cùng.
3. **Chuẩn hóa đặc trưng (`StandardScaler`):** Mỗi đặc trưng $x_j$ được đưa về phân phối có trung bình $0$ và phương sai $1$ theo công thức:
   $$x_j^{\text{scaled}} = \frac{x_j - \mu_j^{\text{train}}}{\sigma_j^{\text{train}}} \quad (1.30)$$
   Trong đó, tham số trung bình $\mu_j^{\text{train}}$ và độ lệch chuẩn $\sigma_j^{\text{train}}$ được ước lượng **duy nhất trên tập Train** (`scaler.fit_transform(X_train)`), sau đó dùng chính các tham số này để biến đổi tập Validation và Test (`scaler.transform(...)`). Cách làm này ngăn chặn hoàn toàn hiện tượng rò rỉ dữ liệu (*data leakage*) từ tập đánh giá vào quá trình tiền xử lý. Giá trị đầu ra $y$ giữ nguyên đơn vị gốc $\text{MPa}$ để các chỉ số sai số phản ánh trực tiếp sai lệch vật lý.

### 1.2.3. Thiết kế kiến trúc mạng FNN thuần NumPy và kiểm chứng đạo hàm

Toàn bộ mạng nơ-ron truyền thẳng được **tự cài đặt hoàn toàn bằng Python và NumPy** trong lớp `FeedforwardNN` (`src/q1_fnn/fnn_model.py`), tuyệt đối không sử dụng bất kỳ thư viện mạng nơ-ron hay tự động tính đạo hàm nào (`PyTorch`, `TensorFlow/Keras`, `MLPRegressor` hoặc `autograd`).

- **Kiến trúc mạng:** Mạng gồm $3$ tầng ẩn ($\ge 2$ tầng ẩn theo yêu cầu đề bài) với cấu trúc số nơ-ron mỗi tầng là $[8 \rightarrow 128 \rightarrow 64 \rightarrow 32 \rightarrow 1]$ (tổng cộng $4$ tầng có tham số học $L = 4$):
  - Tầng đầu vào: $n_0 = 8$ nút tương ứng $8$ đặc trưng đã chuẩn hóa.
  - Ba tầng ẩn liên tiếp: $n_1 = 128$, $n_2 = 64$, $n_3 = 32$ nơ-ron, sử dụng hàm kích hoạt **ReLU** ($g(z) = \max(0, z)$).
  - Tầng đầu ra: $n_4 = 1$ nơ-ron sử dụng kích hoạt **tuyến tính** ($A^{[4]} = Z^{[4]}$) phù hợp với bài toán hồi quy dự đoán giá trị thực liên tục.
- **Khởi tạo tham số:** Các ma trận trọng số tầng ẩn dùng khởi tạo **He Initialization** ($W^{[l]} \sim \mathcal{N}(0, 2/n_{l-1})$) [3] phù hợp với ReLU, tầng đầu ra dùng **Xavier Initialization** ($W^{[L]} \sim \mathcal{N}(0, 1/n_{L-1})$), và các vector bias $b^{[l]}$ được khởi tạo bằng $0$.
- **Lan truyền tiến, lan truyền ngược và tích hợp mô-đun:** Hàm `_forward_with_cache` tính và lưu các tensor trung gian $Z^{[l]}, A^{[l]}$; hàm `backward` tính chính xác đạo hàm riêng $\nabla_{W^{[l]}}\mathcal{L}$ và $\nabla_{b^{[l]}}\mathcal{L}$ theo quy tắc đạo hàm hàm hợp [2] đã chứng minh ở Mục 1a, đồng thời hỗ trợ cộng trực tiếp gradient phạt L2 (`compute_l2_grad` từ `regularization.py`) [5] và gọi cơ chế giám sát dừng sớm (`EarlyStopping.step` và `restore_best_weights` từ `early_stopping.py`) [4].
- **Kiểm chứng tính đúng đắn của Backpropagation (*Gradient Checking*):** Trước khi chạy thực nghiệm, mã nguồn `check_gradients.py` thực hiện đối chiếu đạo hàm giải tích do `FeedforwardNN.backward` tính ra với đạo hàm số xấp xỉ theo sai phân trung tâm ($\varepsilon = 10^{-7}$):
  $$\frac{\partial \mathcal{L}}{\partial \theta} \approx \frac{\mathcal{L}(\theta + \varepsilon) - \mathcal{L}(\theta - \varepsilon)}{2\varepsilon} \quad (1.31)$$
  Kết quả kiểm tra trên cả $3$ hàm kích hoạt đều đạt sai số tương đối nhỏ hơn $10^{-8}$ (cụ thể: `tanh`: $2.474 \times 10^{-9}$; `sigmoid`: $4.040 \times 10^{-9}$; `relu`: $3.465 \times 10^{-9}$), khẳng định cài đặt lan truyền ngược là chính xác tuyệt đối về mặt toán học.

### 1.2.4. Các chỉ số đánh giá mô hình hồi quy

Hiệu năng dự đoán của mô hình được tính toán trong mô-đun `src/q1_fnn/metrics.py` thông qua ba chỉ số hồi quy chuẩn trên đơn vị gốc ($\text{MPa}$ và $\text{MPa}^2$):

- **Mean Squared Error (MSE):** Phạt nặng các sai số dự đoán lớn:
  $$\text{MSE} = \frac{1}{m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right)^2 \quad (1.32)$$
- **Root Mean Squared Error (RMSE):** Đưa sai số về cùng đơn vị $\text{MPa}$ với biến mục tiêu:
  $$\text{RMSE} = \sqrt{\text{MSE}} = \sqrt{\frac{1}{m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right)^2} \quad (1.33)$$
- **Mean Absolute Error (MAE):** Đo sai số tuyệt đối trung bình, ít nhạy cảm với nhiễu ngoại lai:
  $$\text{MAE} = \frac{1}{m} \sum_{i=1}^{m} \left|\hat{y}^{(i)} - y^{(i)}\right| \quad (1.34)$$

---

## 1e. Thực nghiệm và đánh giá

### 1.5.1. Thiết lập kịch bản thực nghiệm

Để đánh giá độc lập và kết hợp vai trò của kỹ thuật **Early Stopping** [4] và **L2 Regularization** [5] trong việc hạn chế hiện tượng Overfitting và giảm phương sai do chọn hạt giống ngẫu nhiên (*random seed*), chương trình `run_q1.py` thực thi tuần tự $4$ cấu hình trên cùng tập dữ liệu Concrete UCI ($721 / 154 / 155$) [1], cùng kiến trúc mạng $[8, 128, 64, 32, 1]$ và lặp lại trên **$5$ hạt giống ngẫu nhiên (`seeds = [42, 0, 1, 2, 3]`)** để báo cáo giá trị trung bình và độ lệch chuẩn ($\text{Mean} \pm \text{Std}$), đồng thời lấy `seed = 42` làm cấu hình đại diện vẽ đường cong học tập. Các siêu tham số điều chuẩn (`lambda_l2 = 5.0`, `patience = 300`, `min_delta = 0.0`) được tinh chỉnh thuần túy dựa trên tập Validation (`run_q1.py --tune`) mà tuyệt đối không chạm vào tập Test. Cấu hình siêu tham số chi tiết của từng thí nghiệm được tổng hợp trong Bảng 1.3.

**Bảng 1.3: Cấu hình siêu tham số cho $4$ thí nghiệm so sánh trên mạng FNN (5 seeds: `[42, 0, 1, 2, 3]`)**

| Ký hiệu cấu hình | Mô tả phương pháp | Tốc độ học ($\eta$) | Số epoch tối đa | Kích thước mini-batch | Early Stopping (`patience`, `min_delta`) | L2 Regularization ($\lambda$) |
|---|---|---:|---:|---:|---|---|
| **(i) FNN Baseline** | FNN cơ bản | $0.003$ | $1500$ | $32$ | Không áp dụng | $\lambda = 0$ (Không áp dụng) |
| **(ii) FNN + Early Stopping** | FNN kết hợp dừng sớm | $0.003$ | $1500$ | $32$ | `patience = 300`, `min_delta = 0.0` | $\lambda = 0$ (Không áp dụng) |
| **(iii) FNN + L2 Regularization** | FNN kết hợp phạt trọng số L2 | $0.003$ | $1500$ | $32$ | Không áp dụng | $\lambda = 5.0$ |
| **(iv) FNN + Early Stopping + L2** | FNN kết hợp cả hai kỹ thuật | $0.003$ | $1500$ | $32$ | `patience = 300`, `min_delta = 0.0` | $\lambda = 5.0$ |

*(Lưu ý về lựa chọn siêu tham số: Với huấn luyện mini-batch kích thước $32$, đường mất mát trên tập Validation có dao động theo từng batch nên qua khảo sát trên tập Validation, `patience = 300` và `min_delta = 0.0` giúp mô hình không bị dừng quá sớm trước khi hội tụ hoàn toàn; đồng thời hệ số phạt $\lambda = 5.0$ chuẩn hóa theo $m = N_{\text{train}} = 721$ mang lại mức điều chuẩn tối ưu trên tập Validation).*

### 1.5.2. Kết quả định lượng trên các tập Training, Validation và Testing

Sau khi chạy hoàn chỉnh toàn bộ kịch bản thực nghiệm trên $5$ seeds trong `run_q1.py`, bảng tổng hợp các chỉ số đánh giá `MSE`, `RMSE`, `MAE`, $R^2$, cùng số epoch thực chạy, `Best Epoch` (chỉ áp dụng khi bật Early Stopping) và `Argmin Val Epoch` (epoch thực tế mà Validation MSE đạt giá trị nhỏ nhất) được trình bày ở Bảng 1.4.

**Bảng 1.4: Kết quả so sánh hiệu năng ($\text{Mean} \pm \text{Std}$ trên 5 seeds) của $4$ cấu hình mạng FNN trên bộ dữ liệu Concrete UCI**

| Cấu hình mô hình | Train MSE ($\text{MPa}^2$) | Val MSE ($\text{MPa}^2$) | Test MSE ($\text{MPa}^2$) | Test RMSE ($\text{MPa}$) | Test MAE ($\text{MPa}$) | Test $R^2$ | Số epoch chạy | Best Epoch | Argmin Val Epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **(i) FNN Baseline** | 2.5972 ± 1.6209 | 25.8929 ± 2.9884 | 23.4792 ± 2.8425 | 4.8381 ± 0.3008 | 3.2170 ± 0.2516 | 0.9103 ± 0.0109 | 1500.0 ± 0.0 | — | 608.6 ± 234.6 |
| **(ii) FNN + Early Stopping** | 4.1257 ± 1.2206 | 22.3321 ± 2.1940 | 24.5361 ± 3.0937 | 4.9452 ± 0.3188 | 3.2399 ± 0.0898 | 0.9063 ± 0.0118 | 842.0 ± 188.9 | 542.0 ± 188.9 | 542.0 ± 188.9 |
| **(iii) FNN + L2 Regularization** | 3.3569 ± 0.5784 | 23.8317 ± 3.1463 | **22.0677 ± 0.8391** | **4.6969 ± 0.0896** | **3.1357 ± 0.1697** | **0.9157 ± 0.0032** | 1500.0 ± 0.0 | — | 1009.8 ± 382.4 |
| **(iv) FNN + Early Stopping + L2** | 4.4767 ± 1.2372 | **21.6087 ± 2.0406** | 22.9668 ± 3.1177 | 4.7837 ± 0.3225 | 3.1918 ± 0.1901 | 0.9123 ± 0.0119 | **707.2 ± 231.1** | **407.2 ± 231.1** | **407.2 ± 231.1** |

*(Ghi chú: Ký hiệu `—` tại cột `Best Epoch` của cấu hình (i) và (iii) biểu thị không áp dụng cơ chế Early Stopping khôi phục trọng số, mô hình sử dụng trọng số tại epoch cuối $1500$; cột `Argmin Val Epoch` ghi nhận thời điểm Validation MSE thực tế đạt cực tiểu trong quá trình chạy).*

### 1.5.3. Trực quan hóa quá trình huấn luyện và so sánh mô hình

Quá trình biến thiên của hàm mất mát trên tập Training và Validation qua các epoch cho từng cấu hình (tại hạt giống đại diện `seed = 42`) được minh họa từ Hình 1.1 đến Hình 1.4 (mỗi hình gồm hai khung: đường cong toàn trình bên trái và vùng phóng đại hội tụ từ epoch $\ge 30$ bên phải để quan sát rõ khoảng cách tổng quát hóa). Hình 1.5 và Hình 1.6 tổng hợp so sánh đường Validation Loss và các chỉ số sai số $\text{Mean} \pm \text{Std}$ trên tập Testing giữa cả $4$ cấu hình. Cuối cùng, Hình 1.7 đối chiếu trực tiếp sai số dự đoán từng mẫu trên tập Testing so với `(i) FNN Baseline` bằng biểu đồ đốm tròn đồng kích thước khác độ trong suốt cho cả `(ii) Early Stopping` và mô hình tốt nhất `(iii) L2 Regularization`.

![Learning Curve - (i) FNN Baseline](outputs/figures/q1_config1_baseline_loss.png)
*Hình 1.1: Đường cong Training Loss và Validation Loss của cấu hình (i) FNN Baseline qua 1500 epoch (seed = 42).*

![Learning Curve - (ii) FNN + Early Stopping](outputs/figures/q1_config2_early_stopping_loss.png)
*Hình 1.2: Đường cong Training Loss và Validation Loss của cấu hình (ii) FNN + Early Stopping (dừng tại epoch 985, khôi phục trọng số tốt nhất tại epoch 685 trên seed = 42).*

![Learning Curve - (iii) FNN + L2 Regularization](outputs/figures/q1_config3_l2_loss.png)
*Hình 1.3: Đường cong Training Loss và Validation Loss của cấu hình (iii) FNN + L2 Regularization ($\lambda = 5.0$, seed = 42).*

![Learning Curve - (iv) FNN + Early Stopping + L2](outputs/figures/q1_config4_es_l2_loss.png)
*Hình 1.4: Đường cong Training Loss và Validation Loss của cấu hình (iv) FNN + Early Stopping + L2 (dừng tại epoch 451, khôi phục trọng số tốt nhất tại epoch 151 trên seed = 42).*

![Validation Loss Comparison](outputs/figures/q1_validation_comparison.png)
*Hình 1.5: So sánh đường Validation MSE Loss giữa 4 cấu hình mô hình FNN (seed = 42).*

![Metrics Comparison](outputs/figures/q1_metrics_comparison.png)
*Hình 1.6: So sánh trực quan các chỉ số Test MSE, Test RMSE và Test MAE (Mean ± Std trên 5 seeds) giữa 4 cấu hình FNN.*

![Test Predictions Comparison vs Baseline](outputs/figures/q1_pred_comparison.png)
*Hình 1.7: So sánh dự đoán trên tập Testing so với (i) FNN Baseline (đốm xanh dương nhạt) bằng đốm tròn đồng kích thước trong suốt cho (ii) Early Stopping (trái) và (iii) L2 Regularization tốt nhất (phải) (seed = 42).*

### 1.5.4. Phân tích ảnh hưởng đến hiện tượng Overfitting và khả năng tổng quát hóa

Từ kết quả định lượng trung bình trên $5$ hạt giống ngẫu nhiên ở Bảng 1.4 và các biểu đồ từ Hình 1.1 đến Hình 1.7, có thể rút ra $4$ nhận xét trung thực và chuyên sâu về bản chất quá khớp (*Overfitting*) và hiệu quả của hai kỹ thuật phòng chống:

1. **Hiện tượng Overfitting rõ nét ở mô hình FNN Baseline (i):**
   Mạng $3$ tầng ẩn $[8, 128, 64, 32, 1]$ có dung lượng tham số lớn so với $721$ mẫu huấn luyện. Khi không có cơ chế kiểm soát, mô hình ghi nhớ sâu các chi tiết nhiễu trên tập Training, đẩy $\text{Train MSE}$ xuống rất thấp ($2.5972 \pm 1.6209\text{ MPa}^2$), nhưng lỗi trên tập Validation lại chững lại ở mức cao ($25.8929 \pm 2.9884\text{ MPa}^2$, gấp gần $10$ lần lỗi huấn luyện) và $\text{Test MSE}$ đạt $23.4792 \pm 2.8425\text{ MPa}^2$ ($\text{Test RMSE} = 4.8381 \pm 0.3008\text{ MPa}$, $R^2 = 0.9103 \pm 0.0109$). Điều này thể hiện rõ ở khung phóng đại bên phải của Hình 1.1 khi đường Validation tách xa đường Training từ sau epoch $200$ đến tận epoch $1500$.

2. **Tác động và hạn chế của Early Stopping đơn lẻ (ii):**
   Khi kích hoạt Early Stopping (`patience = 300`, `min_delta = 0.0`), mô hình tự động dừng trung bình ở $842.0 \pm 188.9$ epoch (tiết kiệm 43.9% số epoch huấn luyện so với ngưỡng $1500$) và khôi phục bộ trọng số tại `Best Epoch = 542.0 ± 188.9`. Trên tập Validation, $\text{Val MSE}$ cải thiện rõ rệt từ $25.8929$ xuống $22.3321 \pm 2.1940\text{ MPa}^2$ (giảm 13.75%). Tuy nhiên, trên tập Test độc lập, $\text{Test MSE}$ lại tăng nhẹ lên $24.5361 \pm 3.0937\text{ MPa}^2$ ($\text{Test RMSE} = 4.9452 \pm 0.3188\text{ MPa}$) so với mức $23.4792\text{ MPa}^2$ của Baseline. Nguyên nhân là do Early Stopping đơn lẻ chỉ chọn điểm dừng dựa trên một tập Validation hữu hạn ($154$ mẫu) mà không trực tiếp ràng buộc độ lớn trọng số trong không gian tham số, nên kết quả trên tập Test ($155$ mẫu) chịu ảnh hưởng đáng kể bởi phương sai chia tập (*hold-out variance*) giữa các seed.

3. **Tác động nổi bật của L2 Regularization / Weight Decay (iii):**
   Bổ sung thành phần phạt $\frac{\lambda}{2m}\sum_l \|W^{[l]}\|_F^2$ với $\lambda = 5.0$ ($m = N_{\text{train}} = 721$) giúp kìm hãm các trọng số có độ lớn bất thường, buộc mạng học một mặt hồi quy trơn mượt hơn. Kết quả thống kê trên $5$ seeds khẳng định cấu hình (iii) **đạt hiệu năng tổng quát hóa tốt nhất và ổn định nhất trên tập Test**: $\text{Test MSE} = 22.0677 \pm 0.8391\text{ MPa}^2$ (giảm 6.01% so với Baseline), $\text{Test RMSE} = 4.6969 \pm 0.0896\text{ MPa}$, $\text{Test MAE} = 3.1357 \pm 0.1697\text{ MPa}$ và $\text{Test } R^2 = 0.9157 \pm 0.0032$. Đặc biệt, độ lệch chuẩn của $\text{Test MSE}$ giảm mạnh từ $2.8425$ xuống chỉ còn $0.8391$ (giảm hơn $3.3$ lần phương sai giữa các lần khởi tạo), cho thấy L2 giúp quá trình hội tụ cực kỳ ổn định.

4. **Sự đánh đổi khi kết hợp Early Stopping + L2 Regularization (iv):**
   Khi phối hợp cả hai kỹ thuật, cấu hình (iv) đạt **Validation MSE thấp nhất trong cả $4$ thí nghiệm ($21.6087 \pm 2.0406\text{ MPa}^2$, giảm 16.55% so với Baseline)** và **giảm hơn một nửa số epoch huấn luyện xuống còn $707.2 \pm 231.1$ epoch** (tiết kiệm 52.9% chi phí tính toán, `Best Epoch = 407.2 ± 231.1`). Trên tập Test, cấu hình (iv) đạt $\text{Test MSE} = 22.9668 \pm 3.1177\text{ MPa}^2$ ($\text{Test RMSE} = 4.7837 \pm 0.3225\text{ MPa}$), cải thiện so với cả Baseline và Early Stopping đơn lẻ, nhưng vẫn có phương sai giữa các seed cao hơn cấu hình (iii) dùng L2 thuần túy do thời điểm dừng sớm bị chi phối bởi biến động ngẫu nhiên của tập Validation ($154$ mẫu).

**Kết luận phần thực nghiệm Câu 1:** Mạng FNN tự cài đặt bằng NumPy giải quyết hiệu quả bài toán hồi quy cường độ nén bê tông; qua đánh giá đa hạt giống ($5$ seeds), **L2 Regularization ($\lambda = 5.0$)** là kỹ thuật mang lại khả năng tổng quát hóa tốt nhất và độ ổn định cao nhất trên tập Test ($\text{Test MSE} = 22.0677 \pm 0.8391\text{ MPa}^2$), trong khi việc kết hợp thêm **Early Stopping** giúp đạt $\text{Val MSE}$ thấp nhất ($21.6087 \pm 2.0406\text{ MPa}^2$) và tiết kiệm hơn 52% thời gian huấn luyện.

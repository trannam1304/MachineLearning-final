# BÁO CÁO TIỂU LUẬN CUỐI KỲ — PHẦN PHỤ TRÁCH CỦA THÀNH VIÊN 2
**Họ và tên:** Nguyễn Trọng Quý  
**Mã số sinh viên:** `52400230`  
**Phần nội dung đảm nhiệm:**
1. **Câu 1 – Mục 1a (1.0 điểm):** Cơ sở lý thuyết mạng FNN nhiều tầng ẩn, công thức Lan truyền tiến (Forward Propagation), hàm mất mát MSE, chứng minh thuật toán Lan truyền ngược (Backpropagation) bằng quy tắc đạo hàm hàm hợp (Chain Rule), và mã giả (Pseudocode) huấn luyện bằng Gradient Descent.
2. **Câu 1 – Mục 1c (1.0 điểm):** Nguyên lý hoạt động của kỹ thuật Early Stopping, vai trò của các siêu tham số `patience` và `min_delta`, cơ chế lưu trữ và khôi phục bộ trọng số tốt nhất.
3. **Câu 1 – Mục 1d (1.0 điểm):** Nguyên lý và cơ sở toán học của kỹ thuật L2 Regularization (Weight Decay), hàm mục tiêu kết hợp MSE và L2, chứng minh công thức đạo hàm (gradient) và quy tắc cập nhật tham số.

---

# CÂU 1: XÂY DỰNG VÀ HUẤN LUYỆN MẠNG NƠ-RON TRUYỀN THẲNG (FNN) CHO BÀI TOÁN HỒI QUY

## 1a. Cơ sở lý thuyết

### 1.1. Kiến trúc mạng nơ-ron truyền thẳng nhiều tầng ẩn (Multi-layer FNN) cho bài toán hồi quy

Mạng nơ-ron truyền thẳng nhiều tầng ẩn (*Multi-layer Feedforward Neural Network* – FNN, hay còn gọi là *Multi-Layer Perceptron* – MLP) là một mô hình học sâu có cấu trúc đồ thị có hướng không chu trình (*Directed Acyclic Graph*). Trong mạng FNN, luồng thông tin chỉ di chuyển theo một chiều duy nhất từ tầng đầu vào (*Input Layer*), đi qua liên tiếp các tầng ẩn (*Hidden Layers*) và kết thúc tại tầng đầu ra (*Output Layer*), hoàn toàn không có các kết nối phản hồi (*feedback loops*) như trong mạng nơ-ron hồi quy (RNN).

Xét bài toán hồi quy có giám sát với tập dữ liệu huấn luyện gồm $m$ mẫu quan sát $\mathcal{D} = \left\{\left(x^{(i)}, y^{(i)}\right)\right\}_{i=1}^{m}$, trong đó mỗi mẫu đầu vào $x^{(i)} \in \mathbb{R}^{1 \times d}$ là một vector hàng chứa $d$ đặc trưng số liên tục (với bộ dữ liệu *Concrete Compressive Strength* UCI #165 [1], $d = 8$ đặc trưng thành phần cấp phối và tuổi bê tông), còn $y^{(i)} \in \mathbb{R}$ là biến mục tiêu liên tục cần dự báo (cường độ chịu nén bê tông, tính bằng MPa). Khi biểu diễn ở dạng ma trận hóa trên toàn bộ tập (hoặc một mini-batch) gồm $m$ mẫu, dữ liệu đầu vào và nhãn thực tế có dạng:

$$X = \begin{bmatrix} x^{(1)} \\ x^{(2)} \\ \vdots \\ x^{(m)} \end{bmatrix} \in \mathbb{R}^{m \times d}, \quad y = \begin{bmatrix} y^{(1)} \\ y^{(2)} \\ \vdots \\ y^{(m)} \end{bmatrix} \in \mathbb{R}^{m \times 1} \quad (1.1)$$

Một mạng FNN tổng quát có $L$ tầng tính toán ($L \ge 3$, tương ứng với **ít nhất $L - 1 \ge 2$ tầng ẩn**) được cấu thành bởi:
1. **Tầng đầu vào (Tầng $l = 0$):** Gồm $n_0 = d$ nút đầu vào, nhận trực tiếp ma trận đặc trưng $A^{[0]} = X \in \mathbb{R}^{m \times n_0}$. Tầng này không chứa tham số huấn luyện.
2. **Các tầng ẩn (Tầng $l = 1, 2, \dots, L - 1$):** Mỗi tầng ẩn thứ $l$ gồm $n_l$ nơ-ron tính toán. Tầng thứ $l$ nhận đầu vào là ma trận kích hoạt $A^{[l-1]} \in \mathbb{R}^{m \times n_{l-1}}$ từ tầng ngay trước đó, thực hiện phép biến đổi afin thông qua ma trận trọng số $W^{[l]} \in \mathbb{R}^{n_{l-1} \times n_l}$ và vector độ lệch (*bias*) $b^{[l]} \in \mathbb{R}^{1 \times n_l}$, sau đó áp dụng hàm kích hoạt phi tuyến $g^{[l]}(\cdot)$ theo từng phần tử để tạo ra biểu diễn đặc trưng bậc cao $A^{[l]} \in \mathbb{R}^{m \times n_l}$. Việc xếp chồng từ hai tầng ẩn phi tuyến trở lên ($L - 1 \ge 2$) cho phép mạng FNN xấp xỉ các mặt phẳng siêu không gian phi tuyến phức tạp theo Định lý Xấp xỉ Phổ quát (*Universal Approximation Theorem*).
3. **Tầng đầu ra (Tầng $l = L$):** Đối với bài toán hồi quy đơn mục tiêu, tầng đầu ra có $n_L = 1$ nơ-ron. Khác với bài toán phân loại (thường dùng Sigmoid hoặc Softmax), tầng đầu ra của mạng FNN hồi quy sử dụng **hàm kích hoạt tuyến tính (hàm đồng nhất)** $g^{[L]}(z) = z$ để miền giá trị dự đoán $\hat{y} = A^{[L]} \in \mathbb{R}^{m \times 1}$ không bị giới hạn và có thể bao phủ toàn bộ trục số thực $\mathbb{R}$.

Sơ đồ luồng biến đổi dữ liệu qua kiến trúc mạng FNN nhiều tầng ẩn ($L \ge 3$) cho bài toán hồi quy được minh họa như sau:

```text
[Tầng đầu vào l=0]      [Tầng ẩn 1 (l=1)]            [Tầng ẩn L-1]          [Tầng đầu ra l=L]
  X = A^[0]       --->  Z^[1] = A^[0]W^[1] + b^[1]  ---> ... --->  Z^[L] = A^[L-1]W^[L] + b^[L]
(m x d, với d=8)        A^[1] = g^[1](Z^[1])         A^[L-1]       y_hat = A^[L] = Z^[L]
                        (Hàm phi tuyến: ReLU)        (m x n_{L-1}) (Hàm tuyến tính, m x 1)
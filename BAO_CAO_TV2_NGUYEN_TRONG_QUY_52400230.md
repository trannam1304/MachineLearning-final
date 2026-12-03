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
```

Để đảm bảo tính nhất quán chặt chẽ giữa cơ sở toán học trong báo cáo và mã nguồn cài đặt bằng thư viện NumPy, các ký hiệu toán học và tên biến trong chương trình được quy ước tại **Bảng 1.1**.

**Bảng 1.1: Quy ước đồng bộ ký hiệu toán học và cấu trúc chiều dữ liệu trong mạng FNN**

| Thành phần | Ký hiệu toán học | Tên biến Python | Kích thước (Shape) | Ý nghĩa học thuật |
|---|---|---|---|---|
| Số lượng mẫu | $m$ (hoặc $N$) | `num_samples` | Số nguyên dương | Số mẫu trong tập dữ liệu hoặc mini-batch |
| Số tầng tính toán | $L$ | `num_layers` | $L \ge 3$ | gồm $L-1 \ge 2$ tầng ẩn và $1$ tầng đầu ra |
| Số nơ-ron tầng $l$ | $n_l$ | `layer_dims[l]` | Số nguyên dương | $n_0 = d$ (đầu vào), $n_L = 1$ (đầu ra hồi quy) |
| Ma trận đầu vào | $X = A^{[0]}$ | `X` | $(m, n_0)$ | Ma trận đặc trưng đầu vào đã chuẩn hóa |
| Nhãn thực tế / Dự đoán | $y, \hat{y}$ | `y`, `y_pred` | $(m, 1)$ | Giá trị mục tiêu thực tế và đầu ra của mạng |
| Ma trận trọng số tầng $l$ | $W^{[l]}$ | `weights[f"W{l}"]` | $(n_{l-1}, n_l)$ | Trọng số kết nối từ tầng $l-1$ sang tầng $l$ |
| Vector bias tầng $l$ | $b^{[l]}$ | `weights[f"b{l}"]` | $(1, n_l)$ | Độ lệch cộng vào tổ hợp tuyến tính tầng $l$ |
| Tổng có trọng số tầng $l$ | $Z^{[l]}$ | `Z` | $(m, n_l)$ | Giá trị tiền kích hoạt (*pre-activation*) tại tầng $l$ |
| Ma trận kích hoạt tầng $l$ | $A^{[l]}$ | `A` | $(m, n_l)$ | Đầu ra sau hàm kích hoạt $A^{[l]} = g^{[l]}(Z^{[l]})$ |
| Tín hiệu sai số tầng $l$ | $\delta^{[l]}$ | `dZ` | $(m, n_l)$ | Đạo hàm riêng của hàm mất mát theo $Z^{[l]}$ |
| Gradient trọng số / bias | $\nabla_{W^{[l]}} \mathcal{L}, \nabla_{b^{[l]}} \mathcal{L}$ | `dW`, `db` | $(n_{l-1}, n_l)$, $(1, n_l)$ | Đạo hàm riêng dùng để cập nhật $W^{[l]}, b^{[l]}$ |

---

### 1.2. Công thức toán học của quá trình Lan truyền tiến (Forward Propagation)

Quá trình lan truyền tiến (*Forward Propagation*) tính toán tuần tự đầu ra của từng tầng từ $l = 1$ đến $l = L$ để ánh xạ ma trận đặc trưng đầu vào $X$ thành vector dự đoán $\hat{y}$.

**a) Biểu diễn trên từng mẫu dữ liệu thứ $i$ ($i = 1, 2, \dots, m$):**  
Đặt vector kích hoạt đầu vào của mẫu thứ $i$ là $a^{[0](i)} = x^{(i)} \in \mathbb{R}^{1 \times n_0}$. Tại mỗi tầng $l \in \{1, 2, \dots, L\}$, giá trị tiền kích hoạt tại nơ-ron thứ $j$ ($j = 1, 2, \dots, n_l$) là tổ hợp tuyến tính của các tín hiệu từ tầng $l-1$:

$$z_j^{[l](i)} = \sum_{k=1}^{n_{l-1}} a_k^{[l-1](i)} W_{k,j}^{[l]} + b_j^{[l]} \quad (1.2)$$

Sau đó, tín hiệu kích hoạt của nơ-ron thứ $j$ tại tầng $l$ được tính qua hàm kích hoạt $g^{[l]}(\cdot)$:

$$a_j^{[l](i)} = g^{[l]}\left(z_j^{[l](i)}\right) \quad (1.3)$$

**b) Biểu diễn ma trận hóa (Vectorized Form) trên toàn bộ $m$ mẫu:**  
Để tận dụng khả năng tính toán song song trên mảng nhiều chiều của NumPy và loại bỏ vòng lặp qua từng mẫu, toàn bộ $m$ mẫu được gom thành ma trận $A^{[0]} = X \in \mathbb{R}^{m \times n_0}$. Với mỗi tầng ẩn $l = 1, 2, \dots, L - 1$:

$$Z^{[l]} = A^{[l-1]} W^{[l]} + \mathbf{1}_m b^{[l]} \in \mathbb{R}^{m \times n_l} \quad (1.4)$$

$$A^{[l]} = g^{[l]}\left(Z^{[l]}\right) \in \mathbb{R}^{m \times n_l} \quad (1.5)$$

trong đó $\mathbf{1}_m \in \mathbb{R}^{m \times 1}$ là vector cột gồm toàn số $1$ biểu diễn cơ chế cộng quảng bá (*broadcasting*) vector hàng $b^{[l]} \in \mathbb{R}^{1 \times n_l}$ vào từng hàng của tích ma trận $A^{[l-1]} W^{[l]}$. Trong cài đặt thực tế cho các tầng ẩn, hàm kích hoạt **ReLU** (*Rectified Linear Unit*) thường được ưu tiên nhờ khả năng giảm thiểu hiện tượng triệt tiêu đạo hàm (*vanishing gradient*) và tốc độ tính toán nhanh:

$$g_{\text{ReLU}}(z) = \max(0, z), \quad g'_{\text{ReLU}}(z) = \begin{cases} 1 & \text{nếu } z > 0 \\ 0 & \text{nếu } z \le 0 \end{cases} \quad (1.6)$$

Bên cạnh ReLU, mạng cũng có thể sử dụng hàm kích hoạt **Tanh** hoặc **Sigmoid** ở tầng ẩn tùy cấu hình:

$$g_{\text{tanh}}(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}, \quad g'_{\text{tanh}}(z) = 1 - \left(g_{\text{tanh}}(z)\right)^2 \quad (1.7a)$$

$$g_{\text{sigmoid}}(z) = \frac{1}{1 + e^{-z}}, \quad g'_{\text{sigmoid}}(z) = g_{\text{sigmoid}}(z)\left(1 - g_{\text{sigmoid}}(z)\right) \quad (1.7b)$$

Tại tầng đầu ra cuối cùng ($l = L$, với $n_L = 1$), do sử dụng hàm kích hoạt tuyến tính $g^{[L]}(z) = z$ (có đạo hàm $g'^{[L]}(z) = 1$ tại mọi điểm), giá trị dự đoán hồi quy $\hat{y}$ của mô hình được xác định bởi:

$$\hat{y} = A^{[L]} = Z^{[L]} = A^{[L-1]} W^{[L]} + \mathbf{1}_m b^{[L]} \in \mathbb{R}^{m \times 1} \quad (1.8)$$

---

### 1.3. Hàm mất mát Mean Squared Error (MSE)

Để đo lường mức độ sai lệch giữa vector giá trị dự đoán $\hat{y} = A^{[L]} \in \mathbb{R}^{m \times 1}$ và vector giá trị mục tiêu thực tế $y \in \mathbb{R}^{m \times 1}$ trong bài toán hồi quy, chỉ số **Trung bình bình phương sai số** (*Mean Squared Error* – MSE) được định nghĩa là:

$$\text{MSE}(y, \hat{y}) = \frac{1}{m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right)^2 = \frac{1}{m} \|\hat{y} - y\|_2^2 \quad (1.9)$$

Trong lý thuyết tối ưu hóa mạng nơ-ron, hàm mất mát huấn luyện $\mathcal{L}_{\text{MSE}}$ thường được nhân thêm hằng số dương $\frac{1}{2}$ (tức hệ số $\frac{1}{2m}$) để triệt tiêu thừa số $2$ sinh ra khi lấy đạo hàm bậc hai, hoặc giữ nguyên hệ số $\frac{1}{m}$ theo đúng định nghĩa thống kê (1.9). Cụ thể:
- **Dạng chuẩn thống kê (Dạng A):**
  $$\mathcal{L}_{\text{MSE}}(W, b) = \frac{1}{m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right)^2 \quad (1.10a)$$
- **Dạng chuẩn hóa đạo hàm $\frac{1}{2m}$ (Dạng B):**
  $$\mathcal{L}_{\text{MSE}}(W, b) = \frac{1}{2m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right)^2 \quad (1.10b)$$

Hai dạng trên hoàn toàn tương đương về mặt cực trị toán học (có cùng điểm cực tiểu toàn cục/cục bộ và chỉ khác nhau một hằng số tỷ lệ $2$ trong tốc độ học $\eta$). Trong mục chứng minh dưới đây, chúng tôi trình bày đầy đủ công thức đạo hàm cho cả hai quy ước hệ số để đảm bảo tính chặt chẽ và khớp trực tiếp với cài đặt trong chương trình.

---

### 1.4. Chứng minh thuật toán Lan truyền ngược (Backpropagation) bằng quy tắc đạo hàm hàm hợp (Chain Rule)

Mục tiêu của thuật toán lan truyền ngược (*Backpropagation*) [2] là tính chính xác các ma trận đạo hàm riêng $\nabla_{W^{[l]}} \mathcal{L}_{\text{MSE}} = \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial W^{[l]}}$ và $\nabla_{b^{[l]}} \mathcal{L}_{\text{MSE}} = \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial b^{[l]}}$ tại mọi tầng $l = L, L-1, \dots, 1$ chỉ bằng một lượt truyền ngược từ tầng đầu ra về tầng đầu vào.

Đặt đại lượng trung gian $\delta^{[l]} \in \mathbb{R}^{m \times n_l}$ là **ma trận tín hiệu sai số cục bộ** (*local error signal*) tại tầng $l$, được định nghĩa là đạo hàm riêng của hàm mất mát $\mathcal{L}_{\text{MSE}}$ theo biến tiền kích hoạt $Z^{[l]}$:

$$\delta^{[l]} \triangleq \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial Z^{[l]}} \in \mathbb{R}^{m \times n_l}, \quad \text{với phần tử } \delta_{i,j}^{[l]} = \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial Z_{i,j}^{[l]}} \quad (1.11)$$

Quá trình chứng minh bằng quy tắc đạo hàm hàm hợp (*Chain Rule*) gồm 4 mệnh đề nối tiếp nhau:

#### Bước 1: Tính tín hiệu sai số tại tầng đầu ra $\delta^{[L]}$ ($l = L$)

Xét mẫu thứ $i$ tại tầng đầu ra $L$. Vì $\hat{y}^{(i)} = A_{i,1}^{[L]} = g^{[L]}\left(Z_{i,1}^{[L]}\right)$, áp dụng quy tắc đạo hàm hàm hợp cho một biến:

$$\delta_{i,1}^{[L]} = \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial Z_{i,1}^{[L]}} = \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial A_{i,1}^{[L]}} \cdot \frac{\partial A_{i,1}^{[L]}}{\partial Z_{i,1}^{[L]}} \quad (1.12)$$

Do tầng đầu ra của bài toán hồi quy dùng hàm kích hoạt tuyến tính $A_{i,1}^{[L]} = Z_{i,1}^{[L]}$ nên $\frac{\partial A_{i,1}^{[L]}}{\partial Z_{i,1}^{[L]}} = g'^{[L]}\left(Z_{i,1}^{[L]}\right) = 1$. Khi lấy đạo hàm của $\mathcal{L}_{\text{MSE}}$ theo $A_{i,1}^{[L]} = \hat{y}^{(i)}$:
- Nếu dùng quy ước $\mathcal{L}_{\text{MSE}} = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)})^2$ (Dạng 1.10a):
  $$\delta_{i,1}^{[L]} = \frac{2}{m}\left(\hat{y}^{(i)} - y^{(i)}\right) \implies \delta^{[L]} = \frac{2}{m}\left(A^{[L]} - y\right) = \frac{2}{m}\left(\hat{y} - y\right) \in \mathbb{R}^{m \times 1} \quad (1.13a)$$
- Nếu dùng quy ước $\mathcal{L}_{\text{MSE}} = \frac{1}{2m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)})^2$ (Dạng 1.10b):
  $$\delta_{i,1}^{[L]} = \frac{1}{m}\left(\hat{y}^{(i)} - y^{(i)}\right) \implies \delta^{[L]} = \frac{1}{m}\left(A^{[L]} - y\right) = \frac{1}{m}\left(\hat{y} - y\right) \in \mathbb{R}^{m \times 1} \quad (1.13b)$$

*(Lưu ý: Từ Bước 2 đến Bước 4 bên dưới, mọi công thức tính qua $\delta^{[l]}$ đều giữ nguyên cấu trúc bất kể $\delta^{[L]}$ ở Bước 1 được khởi tạo theo (1.13a) hay (1.13b)).*

#### Bước 2: Chứng minh công thức truy hồi tín hiệu sai số $\delta^{[l]}$ từ tầng $l + 1$ về tầng $l$ ($l = L - 1, \dots, 1$)

Tại một tầng ẩn $l \in \{1, 2, \dots, L - 1\}$, biến tiền kích hoạt $Z_{i,j}^{[l]}$ của mẫu thứ $i$, nơ-ron thứ $j$ tác động đến hàm mất mát $\mathcal{L}_{\text{MSE}}$ chỉ thông qua kích hoạt $A_{i,j}^{[l]} = g^{[l]}\left(Z_{i,j}^{[l]}\right)$, và từ $A_{i,j}^{[l]}$ truyền đồng thời tới tất cả $n_{l+1}$ nơ-ron $Z_{i,k}^{[l+1]}$ ($k = 1, 2, \dots, n_{l+1}$) của tầng kế tiếp theo phương trình:

$$Z_{i,k}^{[l+1]} = \sum_{p=1}^{n_l} A_{i,p}^{[l]} W_{p,k}^{[l+1]} + b_k^{[l+1]} \quad (1.14)$$

Áp dụng quy tắc đạo hàm hàm hợp đa biến (*Multivariable Chain Rule*):

$$\delta_{i,j}^{[l]} = \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial Z_{i,j}^{[l]}} = \left(\sum_{k=1}^{n_{l+1}} \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial Z_{i,k}^{[l+1]}} \cdot \frac{\partial Z_{i,k}^{[l+1]}}{\partial A_{i,j}^{[l]}}\right) \cdot \frac{\partial A_{i,j}^{[l]}}{\partial Z_{i,j}^{[l]}} \quad (1.15)$$

Từ phương trình (1.14), đạo hàm riêng của $Z_{i,k}^{[l+1]}$ theo $A_{i,j}^{[l]}$ chỉ khác $0$ khi $p = j$, tức là:

$$\frac{\partial Z_{i,k}^{[l+1]}}{\partial A_{i,j}^{[l]}} = W_{j,k}^{[l+1]} \quad (1.16)$$

Mặt khác, theo định nghĩa (1.11) và (1.3), ta có $\frac{\partial \mathcal{L}_{\text{MSE}}}{\partial Z_{i,k}^{[l+1]}} = \delta_{i,k}^{[l+1]}$ và $\frac{\partial A_{i,j}^{[l]}}{\partial Z_{i,j}^{[l]}} = g'^{[l]}\left(Z_{i,j}^{[l]}\right)$. Thay vào (1.15), ta thu được:

$$\delta_{i,j}^{[l]} = \left(\sum_{k=1}^{n_{l+1}} \delta_{i,k}^{[l+1]} W_{j,k}^{[l+1]}\right) \cdot g'^{[l]}\left(Z_{i,j}^{[l]}\right) = \left(\sum_{k=1}^{n_{l+1}} \delta_{i,k}^{[l+1]} \left(W^{[l+1]T}\right)_{k,j}\right) \cdot g'^{[l]}\left(Z_{i,j}^{[l]}\right) \quad (1.17)$$

Tổng $\sum_{k=1}^{n_{l+1}} \delta_{i,k}^{[l+1]} \left(W^{[l+1]T}\right)_{k,j}$ chính là phần tử hàng $i$, cột $j$ của tích hai ma trận $\delta^{[l+1]} \in \mathbb{R}^{m \times n_{l+1}}$ và $\left(W^{[l+1]}\right)^T \in \mathbb{R}^{n_{l+1} \times n_l}$. Do đó, khi gom toàn bộ các phần tử $(i, j)$ thành ma trận, ta chứng minh được công thức truy hồi ngược dạng ma trận:

$$\delta^{[l]} = \left(\delta^{[l+1]} \left(W^{[l+1]}\right)^T\right) \odot g'^{[l]}\left(Z^{[l]}\right) \in \mathbb{R}^{m \times n_l} \quad (1.18)$$

trong đó ký hiệu $\odot$ biểu diễn phép nhân Hadamard (nhân từng phần tử tương ứng giữa hai ma trận cùng kích thước $m \times n_l$).

#### Bước 3: Chứng minh công thức tính Gradient theo ma trận trọng số $W^{[l]}$

Xét phần tử trọng số $W_{p,q}^{[l]}$ nối từ nơ-ron thứ $p$ của tầng $l-1$ ($p \in \{1, \dots, n_{l-1}\}$) đến nơ-ron thứ $q$ của tầng $l$ ($q \in \{1, \dots, n_l\}$). Trọng số $W_{p,q}^{[l]}$ tham gia vào quá trình tính biến tiền kích hoạt $Z_{i,q}^{[l]}$ của tất cả $m$ mẫu dữ liệu ($i = 1, 2, \dots, m$) thông qua hệ thức:

$$Z_{i,q}^{[l]} = \sum_{r=1}^{n_{l-1}} A_{i,r}^{[l-1]} W_{r,q}^{[l]} + b_q^{[l]} \quad (1.19)$$

Áp dụng quy tắc đạo hàm hàm hợp trên toàn bộ $m$ mẫu:

$$\frac{\partial \mathcal{L}_{\text{MSE}}}{\partial W_{p,q}^{[l]}} = \sum_{i=1}^{m} \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial Z_{i,q}^{[l]}} \cdot \frac{\partial Z_{i,q}^{[l]}}{\partial W_{p,q}^{[l]}} \quad (1.20)$$

Từ (1.19), ta có $\frac{\partial Z_{i,q}^{[l]}}{\partial W_{p,q}^{[l]}} = A_{i,p}^{[l-1]}$. Kết hợp với $\frac{\partial \mathcal{L}_{\text{MSE}}}{\partial Z_{i,q}^{[l]}} = \delta_{i,q}^{[l]}$, phương trình (1.20) trở thành:

$$\frac{\partial \mathcal{L}_{\text{MSE}}}{\partial W_{p,q}^{[l]}} = \sum_{i=1}^{m} A_{i,p}^{[l-1]} \delta_{i,q}^{[l]} = \sum_{i=1}^{m} \left(A^{[l-1]T}\right)_{p,i} \delta_{i,q}^{[l]} \quad (1.21)$$

Vế phải của (1.21) chính là định nghĩa phép nhân ma trận giữa ma trận chuyển vị $\left(A^{[l-1]}\right)^T \in \mathbb{R}^{n_{l-1} \times m}$ và ma trận $\delta^{[l]} \in \mathbb{R}^{m \times n_l}$ tại vị trí hàng $p$, cột $q$. Vì vậy, ma trận gradient đối với trọng số tầng $l$ được chứng minh là:

$$\nabla_{W^{[l]}} \mathcal{L}_{\text{MSE}} = \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial W^{[l]}} = \left(A^{[l-1]}\right)^T \delta^{[l]} \in \mathbb{R}^{n_{l-1} \times n_l} \quad (1.22)$$

#### Bước 4: Chứng minh công thức tính Gradient theo vector bias $b^{[l]}$

Xét thành phần độ lệch $b_q^{[l]}$ ($q \in \{1, \dots, n_l\}$) tại tầng $l$. Theo phương trình (1.19), $b_q^{[l]}$ được cộng trực tiếp vào $Z_{i,q}^{[l]}$ của mọi mẫu $i = 1, 2, \dots, m$, nên $\frac{\partial Z_{i,q}^{[l]}}{\partial b_q^{[l]}} = 1$. Áp dụng quy tắc đạo hàm hàm hợp:

$$\frac{\partial \mathcal{L}_{\text{MSE}}}{\partial b_q^{[l]}} = \sum_{i=1}^{m} \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial Z_{i,q}^{[l]}} \cdot \frac{\partial Z_{i,q}^{[l]}}{\partial b_q^{[l]}} = \sum_{i=1}^{m} \delta_{i,q}^{[l]} \cdot 1 = \sum_{i=1}^{m} \delta_{i,q}^{[l]} \quad (1.23)$$

Khi viết dưới dạng vector hàng kích thước $1 \times n_l$ (tương ứng phép lấy tổng dọc theo trục mẫu `np.sum(dZ, axis=0, keepdims=True)` trong NumPy), ta thu được:

$$\nabla_{b^{[l]}} \mathcal{L}_{\text{MSE}} = \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial b^{[l]}} = \mathbf{1}_m^T \delta^{[l]} = \left(\sum_{i=1}^{m} \delta_{i,:}^{[l]}\right) \in \mathbb{R}^{1 \times n_l} \quad (1.24)$$

*(Điều phải chứng minh).*

---

### 1.5. Mã giả (Pseudocode) thuật toán huấn luyện và cập nhật tham số bằng Gradient Descent

Dựa trên toàn bộ hệ phương trình Lan truyền tiến (1.4)–(1.8) và Lan truyền ngược (1.13)–(1.24), quy trình huấn luyện mạng FNN nhiều tầng ẩn bằng thuật toán Hạ độ dốc (*Gradient Descent*) được trình bày dưới dạng mã giả học thuật tại **Thuật toán 1.1**.

```text
================================================================================
THUẬT TOÁN 1.1: HUẤN LUYỆN MẠNG FNN NHIỀU TẦNG ẨN BẰNG GRADIENT DESCENT
================================================================================
Đầu vào (Inputs):
  - Tập dữ liệu huấn luyện (X_train, y_train) kích thước (m_train, d) và (m_train, 1)
  - Tập dữ liệu thẩm định (X_val, y_val) kích thước (m_val, d) và (m_val, 1)
  - Danh sách số nơ-ron các tầng: layer_dims = [n_0, n_1, ..., n_L] (với L >= 3, n_L = 1)
  - Tốc độ học (learning rate): eta > 0
  - Số vòng lặp huấn luyện tối đa: E (epoch)
  - Kích thước lô (batch_size): B (nếu B = m_train thì là Full-Batch Gradient Descent)

Đầu ra (Outputs):
  - Bộ tham số đã huấn luyện: Theta = {W^[l], b^[l]}_{l=1..L}
  - Lịch sử giá trị mất mát: train_loss_history, val_loss_history

BƯỚC 1: KHỞI TẠO THAM SỐ (Initialization)
  Đặt cố định hạt giống ngẫu nhiên RANDOM_SEED = 42.
  For l = 1 to L do:
      Khởi tạo W^[l] kích thước (n_{l-1}, n_l) theo chuẩn He:
          W^[l] ~ Normal(0, sqrt(2 / n_{l-1}))
      Khởi tạo vector bias b^[l] = 0 kích thước (1, n_l)
  End For
  Khởi tạo danh sách rỗng: train_loss_history = [], val_loss_history = []

BƯỚC 2: VÒNG LẶP HUẤN LUYỆN QUA CÁC EPOCH
  For epoch = 1 to E do:
      Chia (X_train, y_train) thành các mini-batch (X_batch, y_batch) cỡ m = B.
      For each (X_batch, y_batch) do:
          // --- 2.1. Lan truyền tiến (Forward Propagation) ---
          A^[0] <- X_batch
          For l = 1 to L - 1 do:
              Z^[l] <- A^[l-1] * W^[l] + 1_m * b^[l]
              A^[l] <- g^[l](Z^[l])                    // Hàm kích hoạt phi tuyến (ReLU)
          End For
          Z^[L] <- A^[L-1] * W^[L] + 1_m * b^[L]
          y_pred <- A^[L] <- Z^[L]                     // Tầng đầu ra tuyến tính (Hồi quy)

          // --- 2.2. Lan truyền ngược (Backpropagation) ---
          delta^[L] <- (2 / m) * (A^[L] - y_batch)     // Hoặc (1 / m) * (A^[L] - y_batch)
          For l = L down to 1 do:
              dW^[l] <- (A^[l-1])^T * delta^[l]
              db^[l] <- sum_{i=1..m}(delta_{i,:}^[l])  // Tổng theo cột kích thước (1, n_l)
              If l > 1 then:
                  delta^[l-1] <- (delta^[l] * (W^[l])^T) (x) g'^[l-1](Z^[l-1])
              End If
          End For

          // --- 2.3. Cập nhật tham số bằng Gradient Descent ---
          For l = 1 to L do:
              W^[l] <- W^[l] - eta * dW^[l]
              b^[l] <- b^[l] - eta * db^[l]
          End For
      End For

      // --- 2.4. Đánh giá lỗi cuối mỗi Epoch ---
      y_train_hat <- Forward(X_train; Theta)
      L_train <- (1 / m_train) * sum((y_train_hat - y_train)^2)
      Append L_train vào train_loss_history

      y_val_hat <- Forward(X_val; Theta)
      L_val <- (1 / m_val) * sum((y_val_hat - y_val)^2)
      Append L_val vào val_loss_history
  End For

  Return Theta, train_loss_history, val_loss_history
================================================================================
```

---

## 1c. Kỹ thuật Early Stopping

### 1.1. Hiện tượng Quá khớp (Overfitting) và nguyên lý hoạt động của Early Stopping

Khi huấn luyện mạng FNN có nhiều tầng ẩn với dung lượng biểu diễn (*model capacity*) lớn trên tập dữ liệu kích thước hữu hạn (như bộ dữ liệu *Concrete Compressive Strength* gồm $1,030$ mẫu), theo chiều tăng của số vòng lặp huấn luyện (*epoch*), quá trình học của mạng thường đi qua hai giai đoạn rõ rệt:
1. **Giai đoạn học quy luật tổng quát ($t \le t^*$):** Cả lỗi huấn luyện $\mathcal{L}_{\text{train}}^{(t)}$ và lỗi thẩm định $\mathcal{L}_{\text{val}}^{(t)}$ đều giảm đều đặn. Mô hình đang học các mối quan hệ vật lý thực sự giữa các thành phần cấp phối bê tông và cường độ chịu nén.
2. **Giai đoạn quá khớp ($t > t^*$):** Sau thời điểm tối ưu $t^*$, lỗi huấn luyện $\mathcal{L}_{\text{train}}^{(t)}$ vẫn tiếp tục giảm tiệm cận về $0$ (mạng bắt đầu "học thuộc lòng" cả nhiễu ngẫu nhiên và điểm dị biệt trong tập Train), nhưng lỗi trên tập thẩm định độc lập $\mathcal{L}_{\text{val}}^{(t)}$ bắt đầu chững lại rồi **tăng ngược trở lên**. Khoảng cách $\mathcal{L}_{\text{val}}^{(t)} - \mathcal{L}_{\text{train}}^{(t)}$ ngày càng giãn rộng, làm suy giảm nghiêm trọng khả năng tổng quát hóa trên tập kiểm thử (Test).

**Early Stopping (Dừng sớm)** [4] là một kỹ thuật chính quy hóa theo thời gian (*temporal regularization*) nhằm tự động nhận diện điểm uốn $t^*$ trên đường cong $\mathcal{L}_{\text{val}}^{(t)}$. Thay vì để mạng chạy hết toàn bộ số epoch tối đa $E$ đã khai báo, thuật toán liên tục giám sát $\mathcal{L}_{\text{val}}^{(t)}$ ở cuối mỗi epoch, lưu lại trạng thái tham số tại thời điểm đạt lỗi thẩm định thấp nhất $\mathcal{L}_{\text{best}}$, và chủ động ngắt vòng lặp huấn luyện ngay khi có bằng chứng thống kê cho thấy $\mathcal{L}_{\text{val}}^{(t)}$ không còn khả năng cải thiện thêm.

---

### 1.2. Vai trò của các siêu tham số `patience` và `min_delta`

Trong thực tế huấn luyện mạng nơ-ron (đặc biệt khi dùng Mini-batch Gradient Descent), đường cong $\mathcal{L}_{\text{val}}^{(t)}$ không giảm đơn điệu tuyệt đối mà luôn có các dao động nhiễu cục bộ giữa các epoch liên tiếp. Nếu dừng huấn luyện ngay tại epoch đầu tiên mà $\mathcal{L}_{\text{val}}^{(t)} \ge \mathcal{L}_{\text{val}}^{(t-1)}$, mô hình sẽ bị dừng quá sớm (*premature stopping*) và rơi vào trạng thái chưa khớp (*underfitting*). Để khắc phục vấn đề này, kỹ thuật Early Stopping sử dụng hai siêu tham số kiểm soát:

1. **Ngưỡng cải thiện tối thiểu `min_delta` ($\delta_{\min} \ge 0$):**
   Định nghĩa mức giảm tối thiểu mà lỗi thẩm định ở epoch hiện tại $t$ phải vượt qua so với kỷ lục tốt nhất trước đó $\mathcal{L}_{\text{best}}$ để được công nhận là một bước cải thiện thực sự:
   $$\mathcal{L}_{\text{val}}^{(t)} < \mathcal{L}_{\text{best}} - \delta_{\min} \quad (1.25)$$
   - **Vai trò:** Khi mô hình đã đi vào vùng bình nguyên (*plateau*) mà ở đó $\mathcal{L}_{\text{val}}^{(t)}$ chỉ giảm những lượng rất nhỏ cỡ $10^{-8}$ do sai số dấu phẩy động (không mang ý nghĩa cải thiện thực tế nhưng làm kéo dài thời gian huấn luyện vô ích), tham số $\delta_{\min}$ (ví dụ $\delta_{\min} = 10^{-4}$) giúp loại bỏ các cải thiện giả tạo này.

2. **Độ kiên nhẫn `patience` ($P \in \mathbb{Z}^+$):**
   Là số lượng epoch liên tiếp tối đa mà thuật toán chấp nhận cho mô hình tiếp tục huấn luyện kể từ lần cuối cùng thỏa mãn điều kiện cải thiện (1.25). Thuật toán duy trì một bộ đếm số epoch không cải thiện $c_t$ (`counter`):
   $$c_t = \begin{cases} 0 & \text{nếu } \mathcal{L}_{\text{val}}^{(t)} < \mathcal{L}_{\text{best}} - \delta_{\min} \\ c_{t-1} + 1 & \text{ngược lại} \end{cases} \quad (1.26)$$
   Quá trình huấn luyện sẽ dừng ngay tại epoch $t_{\text{stop}}$ khi điều kiện sau xảy ra:
   $$c_t \ge P \quad (1.27)$$
   - **Vai trò:** Tham số `patience` đóng vai trò như một bộ lọc thông thấp trên trục thời gian, cho phép mô hình có đủ "độ trễ an toàn" gồm $P$ bước để vượt qua các đỉnh nhiễu tạm thời hoặc thoát khỏi các điểm yên ngựa cục bộ trước khi quyết định dừng hẳn. Nếu chọn $P$ quá nhỏ, mô hình dễ dừng sớm; nếu chọn $P$ quá lớn, thời gian huấn luyện kéo dài và mô hình đi sâu vào vùng overfitting trước khi dừng.

---

### 1.3. Cơ chế lưu trữ bản sao sâu và khôi phục bộ trọng số tốt nhất (`best_weights`)

Một điểm cốt lõi trong cài đặt Early Stopping chuẩn xác là: tại thời điểm thuật toán kích hoạt dừng $t_{\text{stop}}$ (khi $c_t = P$), bộ trọng số hiện tại của mạng $\Theta^{(t_{\text{stop}})}$ **không phải là bộ trọng số tốt nhất**, mà đã bị suy thoái qua đúng $P$ epoch liên tiếp kể từ thời điểm tối ưu $t^* = t_{\text{stop}} - P$ (`best_epoch`).

Nếu chỉ dùng lệnh `break` để thoát vòng lặp mà giữ nguyên trọng số ở epoch $t_{\text{stop}}$, mô hình vẫn chịu ảnh hưởng của $P$ bước overfitting cuối cùng. Do đó, trong module `src/q1_fnn/early_stopping.py`, lớp `EarlyStopping` được thiết kế với cơ chế lưu trữ và khôi phục hai pha:
1. **Pha lưu trữ bản sao sâu (Deep Copy) tại mỗi bước cải thiện:**  
   Mỗi khi $\mathcal{L}_{\text{val}}^{(t)} < \mathcal{L}_{\text{best}} - \delta_{\min}$, bên cạnh việc cập nhật `self.best_loss = val_loss`, `self.best_epoch = epoch` và đặt lại `self.counter = 0`, phương thức `step()` tạo một **bản sao độc lập vùng nhớ** (`np.array(val, copy=True)` cho toàn bộ các mảng $W^{[l]}, b^{[l]}$) lưu vào `self.best_weights`. Việc dùng bản sao sâu là bắt buộc vì trong Python/NumPy, nếu chỉ gán tham chiếu từ điển `self.best_weights = weights`, các phép cập nhật tại chỗ `weights["W1"] -= lr * dW1` ở những epoch tiếp theo sẽ ghi đè làm hỏng bộ trọng số tốt nhất đã lưu.
2. **Pha khôi phục (`restore_best_weights`) sau khi dừng vòng lặp:**  
   Ngay khi `early_stopping.step(...)` trả về `True` (hoặc khi kết thúc vòng lặp huấn luyện), mạng FNN gọi `best_w = early_stopping.restore_best_weights()` và nạp lại vào mô hình qua `model.set_weights(best_w)`, đảm bảo mô hình dùng để đánh giá trên tập Test chính xác là trạng thái tối ưu $\Theta^{(t^*)}$ tại `best_epoch`.

---

### 1.4. Cải tiến chương trình để cài đặt và tích hợp Early Stopping

Trong mã nguồn dự án, kỹ thuật Early Stopping được đóng gói thành lớp `EarlyStopping` độc lập tại module `src/q1_fnn/early_stopping.py` và tích hợp vào phương thức `FeedforwardNN.fit()` theo quy trình tại **Thuật toán 1.2**.

```text
================================================================================
THUẬT TOÁN 1.2: CƠ CHẾ EARLY STOPPING LƯU VÀ KHÔI PHỤC TRỌNG SỐ TỐT NHẤT
================================================================================
Khởi tạo đối tượng EarlyStopping(patience = P, min_delta = delta_min):
  best_loss <- +infinity
  best_epoch <- 0
  counter <- 0
  best_weights <- None

Hàm step(epoch, val_loss, weights) ở cuối mỗi vòng lặp Epoch:
  If val_loss < best_loss - min_delta then:
      best_loss <- val_loss
      best_epoch <- epoch
      counter <- 0
      // Lưu bản sao sâu (deep copy) độc lập vùng nhớ cho mọi W^[l], b^[l]
      best_weights <- {k: copy(v) for (k, v) in weights}
      Return False   // Tiếp tục huấn luyện
  Else:
      counter <- counter + 1
      If counter >= patience then:
          Return True  // Kích hoạt dừng sớm
      End If
      Return False
  End If

Khi vòng lặp Epoch kết thúc (do step() trả về True hoặc đạt tối đa E epoch):
  If best_weights != None then:
      Khôi phục trọng số mạng: model.set_weights(restore_best_weights())
  End If
================================================================================
```

---

## 1d. Kỹ thuật L2 Regularization (Weight Decay)

### 1.1. Nguyên lý hoạt động và cơ sở toán học của L2 Regularization

Nếu như Early Stopping [4] kiểm soát hiện tượng Overfitting theo trục thời gian huấn luyện, thì **L2 Regularization** (còn gọi là *Weight Decay* trong mạng nơ-ron hay *Ridge Penalty* trong hồi quy tuyến tính) [5] kiểm soát trực tiếp **không gian tham số** của mô hình.

Khi mạng FNN bị quá khớp trên dữ liệu huấn luyện có nhiễu, một số phần tử trọng số $W_{j,k}^{[l]}$ thường phát triển tới giá trị tuyệt đối rất lớn để ép mặt cong dự đoán uốn lượn gấp khúc đi qua từng điểm dữ liệu huấn luyện. Khi trọng số lớn, một biến thiên rất nhỏ $\Delta x$ ở đầu vào cũng gây ra dao động lớn ở đầu ra $\Delta \hat{y}$, dẫn đến phương sai (*variance*) của mô hình trên tập dữ liệu mới rất cao.

Để khắc phục, L2 Regularization bổ sung một thành phần phạt tỷ lệ thuận với tổng bình phương độ lớn (chuẩn Frobenius bình phương) của tất cả các ma trận trọng số $W^{[l]}$ ($l = 1, 2, \dots, L$) vào hàm mục tiêu. Chuẩn Frobenius bình phương của ma trận $W^{[l]} \in \mathbb{R}^{n_{l-1} \times n_l}$ được định nghĩa là:

$$\left\|W^{[l]}\right\|_F^2 = \sum_{p=1}^{n_{l-1}} \sum_{q=1}^{n_l} \left(W_{p,q}^{[l]}\right)^2 = \text{Tr}\left(\left(W^{[l]}\right)^T W^{[l]}\right) \quad (1.28)$$

**Lý do chỉ phạt ma trận trọng số $W^{[l]}$ mà không phạt vector độ lệch $b^{[l]}$:**  
Ma trận trọng số $W^{[l]}$ quyết định độ dốc (*slope*) và độ cong của hàm ánh xạ giữa các tầng; việc phạt $W^{[l]}$ buộc mạng phải phân bổ trọng số nhỏ, đều khắp các đặc trưng thay vì phụ thuộc cực đoan vào một vài đặc trưng nhiễu. Ngược lại, vector bias $b^{[l]}$ chỉ đóng vai trò tịnh tiến (*intercept/offset*) ngưỡng kích hoạt của nơ-ron và không nhân trực tiếp với tín hiệu đầu vào. Việc phạt $b^{[l]}$ không giúp làm trơn độ cong của hàm quyết định mà trái lại có thể gây chệch (*high bias/underfitting*) khi biến mục tiêu $y$ có giá trị trung bình khác $0$ lớn (như cường độ nén bê tông có trung bình khoảng $35.8\text{ MPa}$).

---

### 1.2. Xây dựng hàm mục tiêu tổng hợp kết hợp MSE và L2 Regularization

Gọi $\lambda \ge 0$ (`lambda_l2`) là siêu tham số điều chỉnh cường độ chính quy hóa (*regularization strength*). Thành phần phạt L2 chuẩn hóa trên $m = N_{\text{train}}$ mẫu dữ liệu huấn luyện (trong mã nguồn là `num_train = 721`, dùng nhất quán cho cả hàm mục tiêu `compute_objective` và đạo hàm ngược `backward`) được định nghĩa là:

$$\mathcal{L}_{L2}(W) = \frac{\lambda}{2m} \sum_{l=1}^{L} \left\|W^{[l]}\right\|_F^2 = \frac{\lambda}{2m} \sum_{l=1}^{L} \sum_{p=1}^{n_{l-1}} \sum_{q=1}^{n_l} \left(W_{p,q}^{[l]}\right)^2 \quad (1.29)$$

Khi kết hợp hàm mất mát sai số dự đoán $\mathcal{L}_{\text{MSE}}(W, b)$ với thành phần phạt $\mathcal{L}_{L2}(W)$, ta thu được hàm mục tiêu tổng hợp $\mathcal{L}_{\text{total}}(W, b)$ cần cực tiểu hóa:

$$\mathcal{L}_{\text{total}}(W, b) = \mathcal{L}_{\text{MSE}}(W, b) + \mathcal{L}_{L2}(W) = \mathcal{L}_{\text{MSE}}(W, b) + \frac{\lambda}{2m} \sum_{l=1}^{L} \left\|W^{[l]}\right\|_F^2 \quad (1.30)$$

Trong đó:
- Khi $\lambda = 0$: $\mathcal{L}_{\text{total}}(W, b) = \mathcal{L}_{\text{MSE}}(W, b)$, bài toán quay về mạng FNN cơ bản không chính quy hóa.
- Khi $\lambda$ tăng: Mô hình ưu tiên thu nhỏ chuẩn $\left\|W^{[l]}\right\|_F^2$, đánh đổi một lượng nhỏ độ chệch trên tập Train để giảm mạnh phương sai trên tập Validation/Test. Nếu $\lambda \to \infty$, các trọng số $W^{[l]} \to \mathbf{0}$ và mô hình bị underfitting.

---

### 1.3. Chứng minh công thức Gradient của hàm mục tiêu kết hợp L2 Regularization

Ta tiến hành lấy đạo hàm riêng của hàm mục tiêu tổng hợp $\mathcal{L}_{\text{total}}(W, b)$ trong (1.30) theo từng tham số tại tầng $l \in \{1, 2, \dots, L\}$ bất kỳ.

#### a) Chứng minh đạo hàm riêng theo ma trận trọng số $W^{[l]}$
Xét một phần tử trọng số cụ thể $W_{p,q}^{[l]}$ tại hàng $p \in \{1, \dots, n_{l-1}\}$, cột $q \in \{1, \dots, n_l\}$ của tầng $l$. Do tính chất tuyến tính của phép lấy đạo hàm:

$$\frac{\partial \mathcal{L}_{\text{total}}}{\partial W_{p,q}^{[l]}} = \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial W_{p,q}^{[l]}} + \frac{\partial \mathcal{L}_{L2}}{\partial W_{p,q}^{[l]}} \quad (1.31)$$

Xét số hạng thứ hai trong (1.31), ta khai triển tổng trong biểu thức $\mathcal{L}_{L2}(W)$ tại (1.29):

$$\frac{\partial \mathcal{L}_{L2}}{\partial W_{p,q}^{[l]}} = \frac{\partial}{\partial W_{p,q}^{[l]}} \left[\frac{\lambda}{2m} \sum_{r=1}^{L} \sum_{u=1}^{n_{r-1}} \sum_{v=1}^{n_r} \left(W_{u,v}^{[r]}\right)^2\right] \quad (1.32)$$

Trong toàn bộ tổng ba lớp trên, mọi số hạng có $(r, u, v) \ne (l, p, q)$ đều là hằng số độc lập đối với biến $W_{p,q}^{[l]}$ nên có đạo hàm bằng $0$. Chỉ duy nhất số hạng ứng với $r = l, u = p, v = q$ có đạo hàm khác $0$:

$$\frac{\partial \mathcal{L}_{L2}}{\partial W_{p,q}^{[l]}} = \frac{\lambda}{2m} \cdot \frac{\partial}{\partial W_{p,q}^{[l]}} \left[\left(W_{p,q}^{[l]}\right)^2\right] = \frac{\lambda}{2m} \cdot 2 W_{p,q}^{[l]} = \frac{\lambda}{m} W_{p,q}^{[l]} \quad (1.33)$$

Gom toàn bộ các phần tử $(p, q)$ của tầng $l$ về dạng ma trận kích thước $n_{l-1} \times n_l$, ta được thành phần đóng góp gradient của L2 Regularization (khớp chính xác 100% với hàm `compute_l2_grad` trong `src/q1_fnn/regularization.py`):

$$\nabla_{W^{[l]}} \mathcal{L}_{L2} = \frac{\partial \mathcal{L}_{L2}}{\partial W^{[l]}} = \frac{\lambda}{m} W^{[l]} \in \mathbb{R}^{n_{l-1} \times n_l} \quad (1.34)$$

Kết hợp (1.34) với biểu thức $\nabla_{W^{[l]}} \mathcal{L}_{\text{MSE}} = \left(A^{[l-1]}\right)^T \delta^{[l]}$ đã chứng minh ở (1.22), ta suy ra công thức gradient tổng hợp đối với ma trận trọng số $W^{[l]}$:

$$\nabla_{W^{[l]}} \mathcal{L}_{\text{total}} = \nabla_{W^{[l]}} \mathcal{L}_{\text{MSE}} + \frac{\lambda}{m} W^{[l]} = \left(A^{[l-1]}\right)^T \delta^{[l]} + \frac{\lambda}{m} W^{[l]} \quad (1.35)$$

#### b) Chứng minh đạo hàm riêng theo vector bias $b^{[l]}$
Do thành phần phạt $\mathcal{L}_{L2}(W)$ trong (1.29) hoàn toàn không chứa các biến $b_q^{[l]}$, đạo hàm riêng của $\mathcal{L}_{L2}(W)$ theo $b^{[l]}$ bằng vector không:

$$\frac{\partial \mathcal{L}_{L2}}{\partial b^{[l]}} = \mathbf{0}_{1 \times n_l} \implies \nabla_{b^{[l]}} \mathcal{L}_{\text{total}} = \nabla_{b^{[l]}} \mathcal{L}_{\text{MSE}} = \mathbf{1}_m^T \delta^{[l]} \quad (1.36)$$

*(Điều phải chứng minh).*

---

### 1.4. Giải thích bản chất tên gọi Weight Decay trong bước cập nhật Gradient Descent

Khi thay gradient tổng hợp (1.35) vào quy tắc cập nhật tham số của thuật toán Gradient Descent với tốc độ học $\eta > 0$, ta có:

$$W^{[l]} \leftarrow W^{[l]} - \eta \nabla_{W^{[l]}} \mathcal{L}_{\text{total}} = W^{[l]} - \eta \left(\nabla_{W^{[l]}} \mathcal{L}_{\text{MSE}} + \frac{\lambda}{m} W^{[l]}\right) \quad (1.37)$$

Nhóm các số hạng chứa $W^{[l]}$ ở vế phải của (1.37), phương trình cập nhật được viết lại dưới dạng:

$$W^{[l]} \leftarrow \left(1 - \frac{\eta \lambda}{m}\right) W^{[l]} - \eta \nabla_{W^{[l]}} \mathcal{L}_{\text{MSE}} \quad (1.38)$$

Biểu thức (1.38) làm sáng tỏ bản chất vật lý của tên gọi **Weight Decay (Suy giảm trọng số)**: Trước mỗi bước dịch chuyển theo hướng ngược gradient của hàm mất mát MSE, toàn bộ ma trận trọng số $W^{[l]}$ bị nhân co lại bởi một hệ số suy giảm $0 < \left(1 - \frac{\eta \lambda}{m}\right) < 1$. Nếu một kết nối trọng số không đóng góp vào việc giảm sai số dự đoán MSE ($\nabla_{W_{p,q}^{[l]}} \mathcal{L}_{\text{MSE}} \approx 0$), trọng số đó sẽ tự động suy giảm theo cấp số nhân về $0$ qua các vòng lặp, giúp loại bỏ các kết nối dư thừa và tăng khả năng tổng quát hóa của mạng.

---

### 1.5. Cải tiến chương trình để tích hợp L2 Regularization vào quá trình huấn luyện

Để tích hợp L2 Regularization vào mạng FNN một cách mô-đun hóa và không làm thay đổi cấu trúc giao diện của mô hình cơ sở, chương trình được cải tiến thông qua module `src/q1_fnn/regularization.py` với hai hàm chuẩn hóa:

1. **Tích hợp vào bước tính hàm mục tiêu (`compute_l2_loss`):**
   - Duyệt qua từ điển tham số `weights` của mạng FNN, chỉ lọc các khóa bắt đầu bằng ký tự `"W"` (`"W1"`, `"W2"`, ..., `"WL"`) để tính tổng bình phương chuẩn Frobenius $\sum_{l=1}^{L} \sum_{p,q} \left(W_{p,q}^{[l]}\right)^2$ bằng `np.sum(np.square(param))`, sau đó nhân với hệ số $\frac{\lambda}{2m}$.
   - Các vector độ lệch `"b1"`, `"b2"`, ..., `"bL"` được bỏ qua hoàn toàn theo đúng cơ sở lý thuyết ở Mục 1.1.
   - Giá trị trả về từ `compute_l2_loss(weights, lambda_l2, num_samples)` được cộng trực tiếp vào $\mathcal{L}_{\text{MSE}}$ để tạo thành hàm mục tiêu tổng hợp $\mathcal{L}_{\text{total}}$.

2. **Tích hợp vào bước Lan truyền ngược (`compute_l2_grad`):**
   - Trong vòng lặp truyền ngược qua từng tầng $l = L, L-1, \dots, 1$, sau khi tính xong gradient của sai số dự đoán $\nabla_{W^{[l]}} \mathcal{L}_{\text{MSE}} = \left(A^{[l-1]}\right)^T \delta^{[l]}$ (với $\delta^{[L]} = \frac{2}{B}(\hat{y} - y)$ chuẩn hóa theo kích thước mini-batch $B$), chương trình gọi `compute_l2_grad(W[l], lambda_l2, l2_m)` với `l2_m = N_train` (khớp tuyệt đối với $m = N_{\text{train}}$ trong hàm mục tiêu `compute_objective`) để cộng thêm số hạng $\frac{\lambda}{m} W^{[l]}$ vào `dW[l]` trước khi cập nhật Gradient Descent:
     ```python
     dW_l = (A_prev.T @ dZ_l) + compute_l2_grad(W_l, self.lambda_l2, l2_m)
     db_l = np.sum(dZ_l, axis=0, keepdims=True)
     ```
   - Khi cấu hình mạng ở chế độ không dùng L2 (`lambda_l2 = 0.0`), cả hai hàm `compute_l2_loss` và `compute_l2_grad` tự động trả về `0.0` và ma trận không $\mathbf{0}$, cho phép cùng một lớp `FeedforwardNN` chạy liền mạch cả 4 cấu hình thực nghiệm `(i)`, `(ii)`, `(iii)` và `(iv)` ở Mục `1e`.

---

# PHỤ LỤC DÀNH CHO TV2 (MATH & RUBRIC REVIEWER): BẢNG ĐỐI CHIẾU KIỂM TRA CHÉO TRƯỚC KHI GHÉP WORD

Khi ghép phần báo cáo này với phần thực nghiệm Câu 1 của **Nguyễn Anh Hào (TV1)**, cần kiểm tra 3 điểm khớp nối sau:
1. **Khớp hệ số MSE ở Câu 1 (`1a` ↔ `fnn_model.py`):**
   - Trong Mục `1a` đã trình bày tường minh cả hai dạng hệ số: $\delta^{[L]} = \frac{2}{m}(\hat{y} - y)$ (ứng với $\mathcal{L}_{\text{MSE}} = \frac{1}{m}\sum (\hat{y}^{(i)} - y^{(i)})^2$) và $\delta^{[L]} = \frac{1}{m}(\hat{y} - y)$ (ứng với $\mathcal{L}_{\text{MSE}} = \frac{1}{2m}\sum (\hat{y}^{(i)} - y^{(i)})^2$). Khi Hào chốt `fnn_model.py`, giữ lại đúng phương trình khớp với dòng tính `dZ` tầng cuối của Hào.
2. **Khớp tuyệt đối hệ số L2 Regularization (`1d` ↔ `regularization.py`):**
   - Trong cả báo cáo Mục `1d` (Công thức 1.29, 1.34) và code `src/q1_fnn/regularization.py` đều thống nhất:
     $$\mathcal{L}_{L2} = \frac{\lambda}{2m} \sum_{l=1}^{L} \|W^{[l]}\|_F^2 \quad \text{và} \quad \nabla_{W^{[l]}} \mathcal{L}_{L2} = \frac{\lambda}{m} W^{[l]}$$
3. **Khớp giao diện Early Stopping (`1c` ↔ `early_stopping.py`):**
   - Điều kiện cải thiện trong báo cáo (Công thức 1.25: $\mathcal{L}_{\text{val}}^{(t)} < \mathcal{L}_{\text{best}} - \delta_{\min}$) và điều kiện dừng (Công thức 1.27: $c_t \ge P$) khớp 100% với phương thức `EarlyStopping.step()` và `EarlyStopping.restore_best_weights()`.

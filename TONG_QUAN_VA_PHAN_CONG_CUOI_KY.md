# Tổng Quan Yêu Cầu Tiểu Luận Cuối Kỳ & Kế Hoạch Phân Công Nhóm

> **Tài liệu gốc:** `Essay Final HK1-2627.pdf` — Môn **Nhập môn Học máy (Introduction to Machine Learning)**  
> **Thời gian mở cổng nộp (eLearning):** Từ **20/11/2026** đến hết **04/12/2026** *(bài nộp muộn không được chấp nhận)*  
> **Mục tiêu hoàn thành của nhóm:** Hết ngày **30/11/2026 (Thứ Hai)** — **hoàn thành trước hạn nộp chính thức 4 ngày** *(dành 01/12 – 04/12 để kiểm tra chéo, rà soát định dạng, chống đạo văn và nộp sớm).*  
> **Tài liệu kỹ thuật đi kèm:** [CODING_GUIDELINES.md](CODING_GUIDELINES.md) *(quy chuẩn đặt tên, giao diện hàm cho Câu 1 & Câu 2b LSTM, cách ghép file không dùng Git)* · [pyproject.toml](pyproject.toml) · [requirements.txt](requirements.txt)

---

## 0. Thông Tin Nhóm & Phương Án Đã Chốt

| Vai trò | Họ và tên | Mã số sinh viên (MSSV) | Phần phụ trách chính |
|---|---|---|---|
| **Thành viên 1 (TV1)** | **Nguyễn Anh Hào** | `52400186` | `1b`, `1e` + Tiền xử lý dữ liệu + Tích hợp code chung |
| **Thành viên 2 (TV2)** | **Nguyễn Trọng Quý** | `52400230` | `1a`, `1c`, `1d` + Ví dụ/So sánh `2b-a` + Review công thức OMML |
| **Thành viên 3 (TV3)** | **Trần Hữu Nam** | `52400217` | Kiến trúc `2b-a`, Thực nghiệm `2b-b`, Mở rộng `2b-c` + Chủ biên Word/PDF |

- **Câu 2 đã chốt:** `[x]` **Lựa chọn 2b: Long Short-Term Memory (LSTM — Chuỗi thời gian)**
- **Dataset Câu 1 đã chốt:** **Concrete Compressive Strength (UCI Dataset #165)** — https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength *(1,030 mẫu, 8 đặc trưng số liên tục, 1 biến mục tiêu cường độ nén bê tông MPa, không có giá trị khuyết thiếu)*
- **Tên file nộp thống nhất:** `52400217_52400230_52400186.docx`, `52400217_52400230_52400186.pdf` và gói nén `52400217_52400230_52400186.zip`
- **Kênh phối hợp (Không dùng Git):** Google Drive chung (chia 4 thư mục riêng) + trao đổi phiên bản qua Zalo nhóm.

---

## 1. Quy Định Bắt Buộc & Cảnh Báo Quan Trọng

1. **Quy mô nhóm:** Tối đa **3 thành viên**.
2. **Học thuật & Trình bày:**
   - **Đạo văn = 0 điểm** và xử lý theo quy định của khoa.
   - Vi phạm định dạng hoặc trình bày cẩu thả có thể bị **trừ từ 10% đến 50% tổng điểm**.
   - Báo cáo phải tuân thủ quy định trình bày của khoa (**không tính trang bìa, danh mục tài liệu tham khảo và mục lục**).
3. **Hồ sơ nộp bài:**
   - Báo cáo định dạng **Word và PDF** (`.doc`/`.docx` và `.pdf`).
   - Toàn bộ **mã nguồn Python** (tổ chức rõ ràng, chạy tái lập được).
   - Nén tất cả các file thành 1 gói đặt tên theo MSSV nhóm (`52400217_52400230_52400186.zip`).
4. **Lưu ý định dạng báo cáo Word (Khoa CNTT - TDTU):**
   - Khổ A4; lề trái `3.5 cm`, phải `2 cm`, trên `3.5 cm`, dưới `3 cm`; Header/Footer `1.27 cm`.
   - Văn bản thường: `Times New Roman` `13pt`, căn đều 2 bên, dãn dòng `1.5`, `After 6pt`, `Before 0`, thụt đầu dòng `1.27 cm`.
   - Công thức toán học (kể cả ký hiệu biến trong đoạn văn) **bắt buộc dùng Equation chuẩn Word (OMML, Cambria Math)**, không gõ thô kiểu `/` hay `^`.
   - Tên bảng đặt **phía trên** (`Bảng X.Y: ...`), tên hình đặt **phía dưới** (`Hình X.Y: ...`).

---

## 2. Tổng Quan Nội Dung Đề Bài & Rubric Chấm Điểm (10.0 Điểm)

### Câu 1 (5.0 điểm — BẮT BUỘC): Xây dựng & huấn luyện FNN cho bài toán hồi quy

> [!CAUTION]
> **Ràng buộc kỹ thuật sống còn (Quy định Câu 1):**  
> Sinh viên **PHẢI TỰ CÀI ĐẶT** mạng FNN và các thuật toán (Forward, Backpropagation, Gradient Descent, Early Stopping, L2 Regularization) bằng Python.  
> - **Được phép dùng:** `NumPy`, `Pandas`, `Matplotlib`, `Scikit-learn` (**CHỈ** cho tiền xử lý, chia dữ liệu và tính chỉ số đánh giá).  
> - **CẤM TUYỆT ĐỐI:** Dùng thư viện có sẵn (PyTorch, TensorFlow/Keras, `MLPRegressor`, autograd...) để xây dựng, huấn luyện mạng hoặc tự động tính gradient $\rightarrow$ **Vi phạm bị 0 điểm phần 1b.**

| Phần | Điểm | Yêu cầu cốt lõi để đạt 100% Rubric |
|---|---|---|
| **1a. Cơ sở lý thuyết** | **1.0đ** | Trình bày kiến trúc FNN nhiều tầng ẩn; công thức Forward Propagation & hàm mất mát MSE; **chứng minh đúng công thức gradient** cho $W$ và $b$ bằng Chain Rule; viết **mã giả (pseudocode)** thuật toán huấn luyện Gradient Descent. |
| **1b. Cài đặt ứng dụng** | **1.0đ** | Tự cài đặt FNN bằng Python + NumPy với **ít nhất 2 tầng ẩn** ($\ge 2$ hidden layers); sử dụng bộ dữ liệu hồi quy thực tế (Concrete Compressive Strength - UCI); tiền xử lý, chia **Train / Validation / Test**; huấn luyện & đánh giá bằng **MSE, RMSE, MAE**. |
| **1c. Early Stopping** | **1.0đ** | Giải thích nguyên lý & vai trò tham số `patience`, `min_delta`; tự cài đặt Early Stopping theo **Validation Loss**, có chức năng **lưu và khôi phục bộ trọng số tốt nhất** (best weights). |
| **1d. L2 Regularization** | **1.0đ** | Trình bày nguyên lý & cơ sở toán học của L2 Regularization (Weight Decay); xây dựng hàm mục tiêu kết hợp MSE + L2; **chứng minh công thức gradient**; tích hợp vào code huấn luyện. |
| **1e. Thực nghiệm & Đánh giá** | **1.0đ** | Chạy & so sánh **ít nhất 4 cấu hình**: **(i)** FNN cơ bản, **(ii)** FNN + Early Stopping, **(iii)** FNN + L2, **(iv)** FNN + Early Stopping + L2. Vẽ biểu đồ **Training Loss & Validation Loss**; so sánh **MSE, RMSE, MAE trên tập Test**; phân tích ảnh hưởng đến **Overfitting** & khả năng tổng quát hóa. |

---

### Câu 2 (5.0 điểm — Đã chốt Lựa chọn 2b): Long Short-Term Memory (LSTM)

*Lưu ý: Khác với Câu 1, Câu 2 cho phép triển khai hoặc sử dụng thư viện Deep Learning như PyTorch hoặc TensorFlow/Keras.*

| Phần | Điểm | Yêu cầu cốt lõi để đạt 100% Rubric (Lựa chọn 2b — LSTM) |
|---|---|---|
| **2b-a. Trình bày lý thuyết** | **2.0đ** | Mô tả chi tiết cấu trúc LSTM (`cell state`, `input gate`, `forget gate`, `output gate`) kèm **công thức toán học**; giải thích cơ chế lưu trữ và quên thông tin so với **Vanilla RNN**; **minh họa quy trình huấn luyện & dự đoán** với ví dụ dữ liệu chuỗi thời gian (time series); **so sánh** với các mô hình khác (ARIMA, Linear Regression, Random Forest Regression, Vanilla RNN). |
| **2b-b. Thực nghiệm & Phân tích** | **2.0đ** | Triển khai mô hình **LSTM cơ bản** dự đoán giá trị tương lai của 1 chuỗi thời gian thực tế; áp dụng **các kỹ thuật giảm overfitting** (Dropout, Regularization, Early Stopping, tăng kích thước dữ liệu); so sánh kết quả trước & sau khi áp dụng; đánh giá bằng **MSE, RMSE, MAE hoặc $R^2$**, kèm biểu đồ loss curve và đường dự đoán vs thực tế. |
| **2b-c. Nghiên cứu mở rộng** | **1.0đ** | Tìm hiểu & áp dụng **1 cải tiến** cho mô hình (Feature selection / giảm chiều, Hyperparameter tuning, **Stacked LSTM** hoặc **Bidirectional LSTM**); thực nghiệm so sánh trực tiếp với mô hình cơ sở và phân tích rõ hiệu quả đạt được. |

---

## 3. Phân Công Nhiệm Vụ Cho 3 Thành Viên

### Nguyễn Anh Hào (TV1) — Lead Code Câu 1 & Tích Hợp Hệ Thống
- **Code & Thực nghiệm Câu 1:**
  1. Tải & tiền xử lý bộ dữ liệu **Concrete Compressive Strength (UCI)**, chia `Train / Validation / Test`, viết module tính chỉ số `MSE, RMSE, MAE` (**phần 1b**).
  2. Tự cài đặt lõi mạng **FNN ($\ge 2$ tầng ẩn)** bằng NumPy: Forward Propagation, Backpropagation, Gradient Descent + kiểm tra tính đúng của gradient (**phần 1b**).
  3. Tích hợp module `early_stopping.py` & `regularization.py` (do Quý bàn giao) vào FNN; tinh chỉnh siêu tham số và chạy thực nghiệm đầy đủ **4 cấu hình** (**phần 1e**).
  4. Xuất bảng số liệu (MSE, RMSE, MAE) trên Test và biểu đồ `Training Loss` vs `Validation Loss` của 4 cấu hình (**phần 1e**).
- **Viết báo cáo:** Phần **1b** (dữ liệu, tiền xử lý, thiết kế code FNN) và phần **1e** (kết quả thực nghiệm, biểu đồ, phân tích Overfitting).
- **Vai trò chung:** **Code Integrator** — gom code Câu 1 & Câu 2, cố định `RANDOM_SEED = 42`, viết `README.md` hướng dẫn chạy và kiểm tra **không vi phạm lệnh cấm thư viện** ở Câu 1.

### Nguyễn Trọng Quý (TV2) — Lead Toán/Lý Thuyết Câu 1 & Đồng Phụ Trách Lý Thuyết LSTM
- **Toán, Lý thuyết & Cải tiến Câu 1:**
  1. Viết toàn bộ **Cơ sở lý thuyết 1a**: kiến trúc FNN nhiều tầng ẩn, công thức Forward Propagation, MSE, **chứng minh chi tiết Backpropagation bằng Chain Rule**, và **mã giả Gradient Descent**.
  2. Viết lý thuyết và tự cài đặt module `early_stopping.py` (`patience`, `min_delta`, lưu & khôi phục trọng số tốt nhất — **phần 1c**) theo đúng Interface Contract trong `CODING_GUIDELINES.md` để Hào ghép vào FNN.
  3. Viết lý thuyết, **chứng minh công thức gradient L2 Regularization** và cài đặt module `regularization.py` (**phần 1d**) để Hào ghép vào FNN.
- **Đồng phụ trách lý thuyết Câu 2b (giảm tải cho Nam):**
  4. Viết phần **Ví dụ minh họa quy trình huấn luyện & dự đoán trên chuỗi thời gian** và **Bảng/Phần so sánh LSTM với các mô hình khác** (ARIMA, Linear Regression, Random Forest, Vanilla RNN) trong **phần 2b-a**.
- **Vai trò chung:** **Math & Rubric Reviewer** — rà soát toàn bộ công thức toán trong file Word (đảm bảo dùng OMML chuẩn, ký hiệu khớp 100% giữa lý thuyết và code của Hào) và đối chiếu Rubric khi ghép bài.

### Trần Hữu Nam (TV3) — Lead Câu 2b (LSTM) & Chủ Biên Báo Cáo
- **Câu 2b (LSTM — Thực nghiệm & Mở rộng):**
  1. Chọn và tiền xử lý 1 bộ dữ liệu chuỗi thời gian thực tế cho LSTM (lưu ý chia theo thứ tự thời gian, không shuffle ngẫu nhiên).
  2. Viết phần **Cấu trúc LSTM (`cell state`, `input/forget/output gate`), công thức toán học và cơ chế lưu/quên thông tin so với Vanilla RNN** trong **phần 2b-a** *(phần ví dụ & so sánh đa mô hình do Quý đảm nhiệm)*.
  3. Triển khai và huấn luyện **LSTM cơ bản + áp dụng các kỹ thuật giảm Overfitting** (**phần 2b-b**), xuất bảng chỉ số (`MSE`, `RMSE`, `MAE`, $R^2$) và biểu đồ so sánh trước/sau.
  4. Triển khai **Nghiên cứu mở rộng** (**phần 2b-c**: Stacked LSTM / Bidirectional LSTM / Feature selection / Hyperparameter tuning), so sánh trực tiếp với mô hình cơ sở và viết phân tích hiệu quả (**phần 2b-b, 2b-c**).
- **Vai trò chung:** **Report Editor-in-Chief** — dựng file Word mẫu chuẩn Khoa CNTT TDTU; ghép bài của Hào, Quý, Nam vào 1 bản Master duy nhất; hoàn thiện trang bìa, mục lục tự động, danh mục bảng/hình, tài liệu tham khảo và xuất `.pdf`.

### Bảng tóm tắt bàn giao chéo

| Thành viên | Phần phụ trách chính | Sản phẩm bàn giao (Deliverables) | Mốc bàn giao quan trọng |
|---|---|---|---|
| **Hào (TV1)** | `1b`, `1e`, Code Integration | Bộ khung dự án + Data + FNN NumPy + Kết quả & biểu đồ 4 cấu hình + Báo cáo `1b, 1e` | Chờ nhận `early_stopping.py` & `regularization.py` từ Quý vào **tối 27/11** |
| **Quý (TV2)** | `1a`, `1c`, `1d`, 1/2 phần `2b-a`, Review toán | Lý thuyết & chứng minh `1a, 1c, 1d` + 2 file `early_stopping.py` & `regularization.py` + Ví dụ & So sánh `2b-a` | Gửi 2 file code `1c, 1d` cho Hào chậm nhất **22:00 T6 27/11** |
| **Nam (TV3)** | 1/2 phần `2b-a`, `2b-b`, `2b-c`, Biên tập Word/PDF | Template `.docx` + Code & thực nghiệm `2b-b, 2b-c` + Báo cáo `2b` + File `.docx`/`.pdf` hoàn chỉnh | Gửi template `.docx` trước **27/11**; nhận nội dung ghép vào **29/11** |

---

## 4. Lộ Trình Nước Rút & Hạn Làm Chi Tiết (26/11 – 04/12/2026)

- **Lịch thực hiện chính (4 ngày nước rút):** Từ **tối 26/11 (Thứ Năm)** đến **22:00 ngày 30/11/2026 (Thứ Hai)** — **hoàn thành trước hạn nộp chính thức đúng 4 ngày**.
- **Thời gian đệm (Buffer & QA):** **4 ngày** (`01/12/2026` $\rightarrow$ `04/12/2026`), mục tiêu **nộp sớm ngày 03/12/2026**.

| Giai đoạn | Thời gian | Mục tiêu & Đầu việc theo thành viên | Deadline (Mốc kiểm tra) |
|---|---|---|---|
| **GĐ 1: Khởi động, Lõi FNN & Baseline LSTM** | **Tối 26/11 (T5) – 27/11 (T6)** | **- Hào (TV1):** Hoàn thiện bộ khung code chuẩn `CODING_GUIDELINES.md`, xử lý xong dataset Concrete UCI, code xong lõi `FeedforwardNN` ($\ge 2$ tầng ẩn) + gradient check + chạy cấu hình `(i)` *(đang triển khai ngay 26/11)*.<br>**- Quý (TV2):** Viết xong lý thuyết `1a, 1c, 1d` (đủ chứng minh Chain Rule, L2, mã giả); code xong **`early_stopping.py` & `regularization.py`** gửi Hào.<br>**- Nam (TV3):** Tạo xong **template Word chuẩn Khoa CNTT**, chốt bộ dữ liệu chuỗi thời gian và chạy xong **LSTM baseline (`2b-b`)**. | **22:00 T6 27/11/2026**<br>*(Hào nhận đủ code `1c, 1d` của Quý; xong FNN base & LSTM base)* |
| **GĐ 2: Thực nghiệm đầy đủ, Mở rộng & Viết báo cáo** | **28/11 (T7)** *(Trọn ngày Thứ Bảy)* | **- Hào (TV1):** Ghép `early_stopping.py` & `regularization.py` của Quý; tune hyperparameters & chạy đủ **4 cấu hình (`1e`)**, xuất biểu đồ/bảng `.csv`; viết xong báo cáo **`1b, 1e`**.<br>**- Quý (TV2):** Hoàn thiện **ví dụ minh họa & bảng so sánh đa mô hình (`2b-a`)**; soát khớp ký hiệu toán Câu 1 với code của Hào.<br>**- Nam (TV3):** Chạy xong kỹ thuật giảm Overfitting (`2b-b`) + **Nghiên cứu mở rộng (`2b-c`)** + xuất biểu đồ & bảng kết quả; viết xong báo cáo **`2b-a` (cấu trúc/công thức), `2b-b`, `2b-c`**. | **23:00 T7 28/11/2026**<br>*(Chốt toàn bộ số liệu thực nghiệm, biểu đồ & bản nháp nội dung của 3 người)* |
| **GĐ 3: Ghép bài & Hoàn thiện toàn bộ** | **29/11 (CN) – 30/11 (T2)** *(2 ngày)* | **- Ngày 29/11 (CN):** Hào & Quý gửi file báo cáo phần mình cho Nam; Nam ghép toàn bộ vào template `.docx` (bìa, mục lục tự động, bảng, hình, TLTK). Hào gom code Câu 1 + Câu 2 vào 1 bộ thư mục sạch, chạy kiểm thử lại toàn bộ.<br>**- Ngày 30/11 (T2):** Cả nhóm họp **Review tổng thể theo Rubric** (đối chiếu từng tiêu chí 100% điểm cho Câu 1 & Câu 2b); Quý kiểm tra toàn bộ công thức OMML; Nam xuất `.pdf` và đóng gói thử `52400217_52400230_52400186.zip`. | **22:00 T2 30/11/2026**<br>🎯 **HOÀN THÀNH 100% (TRƯỚC HẠN 4 NGÀY)** |
| **GĐ 4: Buffer 4 ngày — QA & Nộp sớm** | **01/12 (T3) – 04/12 (T6)** *(4 ngày đệm)* | **- 01/12 (T3):** Rà soát đạo văn/paraphrase văn phong, kiểm tra lỗi chính tả, kiểm tra định dạng Khoa (lề, font, đánh số hình/bảng, trang không bị ngắt xấu).<br>**- 02/12 (T4):** Quý hoặc Nam chạy kiểm chứng độc lập lại toàn bộ code trên máy khác để đảm bảo 100% reproducible; chốt bản cuối `.docx`, `.pdf`, code và nén `52400217_52400230_52400186.zip`.<br>**- 03/12 (T5):** **Nộp bài chính thức lên eLearning**, tải ngược file đã nộp về mở thử kiểm tra không bị lỗi/hỏng.<br>**- 04/12 (T6):** Ngày dự phòng khẩn cấp cuối cùng trước khi đóng cổng nộp (`23:59`). | **Hoàn tất nộp bài: 03/12/2026**<br>*(Hạn chót hệ thống: hết ngày 04/12/2026)* |

---

## 5. Checklist Nghiệm Thu Trước Khi Nộp (Đối Chiếu Rubric)

### Kiểm tra Câu 1 (5.0 điểm)
- [ ] Mã nguồn Câu 1 chỉ dùng `NumPy`, `Pandas`, `Matplotlib`, `Scikit-learn` (chỉ tiền xử lý, split, metrics); **không** import PyTorch/TensorFlow/Keras/`MLPRegressor` cho phần xây dựng/huấn luyện FNN.
- [ ] Mạng FNN có **từ 2 tầng ẩn trở lên**, chia đủ **3 tập Train / Validation / Test**.
- [ ] Có đủ chứng minh công thức Backpropagation bằng Chain Rule, công thức gradient L2 Regularization, và **mã giả Gradient Descent**.
- [ ] Early Stopping tự cài đặt dựa trên **Validation Loss**, có `patience`, `min_delta`, và **khôi phục được trọng số tốt nhất** (`best_weights`).
- [ ] Có đủ kết quả & biểu đồ Training/Validation Loss cho **cả 4 cấu hình**, bảng so sánh `MSE`, `RMSE`, `MAE` trên tập Test và phần phân tích hiện tượng Overfitting.

### Kiểm tra Câu 2b — LSTM (5.0 điểm)
- [ ] Phần lý thuyết (`2b-a`) có đủ cấu trúc (`cell state`, 3 cổng), **công thức toán học**, cơ chế lưu/quên so với Vanilla RNN, **ví dụ minh họa trên chuỗi thời gian**, và **so sánh với các mô hình khác** (ARIMA, Linear Regression, Random Forest, Vanilla RNN).
- [ ] Dữ liệu chuỗi thời gian chia theo thứ tự thời gian (không shuffle ngẫu nhiên làm rò rỉ dữ liệu tương lai), scaler chỉ fit trên tập Train.
- [ ] Phần thực nghiệm (`2b-b`) áp dụng các kỹ thuật giảm Overfitting, có bảng chỉ số (`MSE`, `RMSE`, `MAE` hoặc $R^2$) & biểu đồ so sánh trước–sau.
- [ ] Phần mở rộng (`2b-c`) có cài đặt thực tế, **so sánh trực tiếp với mô hình LSTM cơ sở** và đánh giá hiệu quả rõ ràng.

### Kiểm tra Định dạng & Hồ sơ nộp
- [ ] Tất cả công thức toán (kể cả ký hiệu biến trong đoạn văn) là Equation OMML chuẩn, không bị ô vuông lỗi font hay chữ thường thay công thức.
- [ ] Tuân thủ định dạng báo cáo của Khoa (khổ A4, lề, font, căn lề, số trang, mục lục, tài liệu tham khảo rõ ràng để tránh bị trừ 10%–50% điểm và tránh lỗi đạo văn).
- [ ] Trong gói nén có đủ: `52400217_52400230_52400186.docx`, `52400217_52400230_52400186.pdf`, và thư mục mã nguồn Python sạch + `README.md` hướng dẫn chạy.
- [ ] Tên gói nén đúng `52400217_52400230_52400186.zip` và đã tải ngược về kiểm tra sau khi upload lên eLearning.

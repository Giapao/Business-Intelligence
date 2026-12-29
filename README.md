# Business Intelligence — BMW Data Analysis & Power BI Dashboard

Repository lưu trữ bài phân tích Business Intelligence (BI) tập trung vào thương hiệu **BMW**, kết hợp giữa **phân tích chuyên sâu / Machine Learning bằng Python** (`BMW_Final.ipynb`) và **báo cáo trực quan tương tác trên Power BI** (`Final_BMW.pbix`).

---

## Cấu trúc repository

| File | Dung lượng | Mô tả |
| :--- | :---: | :--- |
| `BMW_Final.ipynb` | ~820 KB | Jupyter Notebook (Google Colab) phân tích khấu hao xe, sàng lọc mục tiêu thu mua lại (Buy-Back / CPO), dự báo giá bằng Gradient Boosting, mô phỏng lợi nhuận và phân khúc thị trường bằng K-Means. |
| `Final_BMW.pbix` | ~1.37 MB | Báo cáo Power BI Desktop gồm 1 trang tổng quan với 16 thành phần trực quan phân tích doanh số BMW toàn cầu giai đoạn 2010–2024 (dữ liệu đã được nhúng sẵn trong file). |
| `README.md` | — | Tài liệu giới thiệu và hướng dẫn sử dụng repository. |

---

## 1. Phân tích & Machine Learning (`BMW_Final.ipynb`)

Notebook gồm **4 cell code** thực hiện trên bộ dữ liệu xe Đức đã qua sử dụng (`german_cars.xlsx` trên Google Colab), với giả định năm hiện tại **`CURRENT_YEAR = 2024`** để tính tuổi xe (`CarAge = 2024 - year`).

### Quy trình thực hiện

1. **Sàng lọc mục tiêu thu mua lại — Buy-Back / CPO (Cell 0)**
   - Lọc riêng các xe có `Brand == 'BMW'`.
   - **Đường cong khấu hao (Depreciation Curve):** Đánh giá giá trung bình theo tuổi xe (`CarAge`), xác định vùng mua lại tối ưu (**Buy-Back Sweet Spot**) ở độ tuổi **4.5–6.5 năm** (tương đương xe đời **2018–2019**).
   - **Kiểm tra nguồn cung (Supply Check):** Thống kê số lượng xe theo năm sản xuất, làm nổi bật giai đoạn **2018–2019**.
   - **Ma trận sàng lọc mục tiêu (Target Selection):** Vẽ biểu đồ phân tán `mileage` vs `price` và lọc xe đời 2018–2019 thỏa mãn đồng thời:
     - `mileage < median_mileage`
     - `price <= median_price`
   - **Kết quả:** Xác định được **844 xe** đạt chuẩn thu mua; xuất Top 10 ứng viên giá thấp nhất (chủ yếu `1 Series` và `2 Series` đời 2018–2019, giá khoảng **\$14,998 – \$15,990**, số dặm **2,282 – 5,953**).

2. **Xử lý dữ liệu, So sánh thương hiệu, Dự báo giá & Mô phỏng lợi nhuận (Cell 1)**
   - **Tiền xử lý & Feature Engineering:** Chuẩn hóa kiểu số cho `price`, `mileage`, `tax`, `mpg`, `engineSize`, `year`; loại bỏ giá trị thiếu; tạo thêm `CarAge` và `EngineCategory` (`Small (< 2.0L)`, `Medium (2.0L - 2.9L)`, `Large (3.0L+)`); xuất file `german_cars_enriched.csv`.
   - **Phân tích so sánh:** Đường xu hướng mất giá theo tuổi xe (0–15 năm đầu) giữa **BMW và các hãng đối thủ**.
   - **Phân tích vòng đời BMW:** Xác định lại vùng điểm rơi giá tối ưu (đời 2018–2019).
   - **Mô hình dự báo giá (`GradientBoostingRegressor`):**
     - Biến đầu vào: `year`, `mileage`, `tax`, `mpg`, `engineSize`, `Brand`, `transmission`, `fuelType` (one-hot encoding với `pd.get_dummies(..., drop_first=True)`).
     - Chia dữ liệu 80/20 (`test_size=0.2`, `random_state=42`).
     - Tham số: `n_estimators=300`, `learning_rate=0.1`, `max_depth=5`, `random_state=42`.
     - **Đánh giá trên tập kiểm tra:** `R² = 0.9113`, `MAE = $2,081`.
   - **Mô phỏng chiến lược kinh doanh CPO (BMW 2018–2019):**
     - Sử dụng giá dự báo (`Fair_Value`) từ mô hình để ước tính bài toán kinh tế:
       - Giá mua vào (`Buy_Price`): **85%** `Fair_Value` (chiết khấu Trade-in)
       - Chi phí tân trang & Marketing (`COSTS`): **\$1,500 / xe**
       - Giá bán ra (`Sell_Price`): **110%** `Fair_Value` (giá xe CPO chính hãng)
       - `Profit = Sell_Price - Buy_Price - COSTS`
       - `ROI = Profit / (Buy_Price + COSTS) × 100`
     - Lọc các giao dịch tiềm năng có **`ROI > 15%`**:
       - Tổng số xe tiềm năng: **4,321 chiếc**
       - Tổng lợi nhuận dự kiến: **\$25,334,442.70**
     - Trực quan hóa bằng **Bubble Chart** (`Buy_Price` vs `ROI`, mốc mục tiêu ROI 20%) và **Bar Chart Top 5 dòng xe** đóng góp tổng lợi nhuận cao nhất.
     - Xuất danh sách mục tiêu ra `strategy1_target_list.csv`.

   **Top 5 xe có ROI cao nhất trong mô phỏng:**

   | Model | Year | Mileage | Buy Price (\$) | ROI (%) |
   | :--- | :---: | :---: | :---: | :---: |
   | 8 Series | 2019 | 88 | 74,246.27 | 26.85% |
   | M5 | 2019 | 2,269 | 70,371.85 | 26.71% |
   | 8 Series | 2019 | 3,185 | 69,004.66 | 26.66% |
   | M5 | 2019 | 551 | 68,098.84 | 26.62% |
   | M5 | 2019 | 1,501 | 66,456.12 | 26.56% |

3. **Phân khúc thị trường với K-Means (Cell 2)**
   - Chuẩn hóa các đặc trưng `price`, `mpg`, `engineSize`, `mileage` bằng `StandardScaler` và phân cụm bằng `KMeans(n_clusters=3, random_state=42, n_init=10)`.
   - Trực quan hóa phân bố cụm theo `price` và `mpg`.

   **Giá trị trung bình thực tế của từng cụm:**

   | Cluster | Price (\$) | MPG | Engine Size (L) | Mileage | Đặc điểm nhóm |
   | :---: | :---: | :---: | :---: | :---: | :--- |
   | **0** | 24,335.88 | 52.55 | 1.81 | 11,024.80 | Tầm trung, ODO thấp, động cơ nhỏ |
   | **1** | 14,362.65 | 63.71 | 2.00 | 50,363.76 | Phổ thông / xe cũ, ODO cao, tiết kiệm nhiên liệu |
   | **2** | 40,783.89 | 39.36 | 3.12 | 14,738.36 | Cao cấp / hiệu suất cao, động cơ lớn |

4. **Phân phối giá xe theo hãng (Cell 3)**
   - Vẽ **Boxplot** so sánh phân phối `price` giữa các `Brand`, hiển thị kèm giá trị trung bình (`showmeans=True`).

---

## 2. Dashboard Power BI (`Final_BMW.pbix`)

File `Final_BMW.pbix` (định dạng Power BI Desktop, phiên bản Cloud `2025.09`) xây dựng báo cáo tổng quan doanh số **BMW** dựa trên bảng dữ liệu **`BMW`** (nguồn tham chiếu: *BMW sales data 2010–2024*, gồm các trường chính: `Year`, `Region`, `Model`, `Price_USD`, `Sales_Volume`, `Fuel_Type`, `Transmission`, `Color`, và measure **`EV Share (%)`**).

### Các thành phần trên trang báo cáo (`Page 1` — 16 visuals)

- **6 thẻ KPI (Cards):**
  - **First Region** *(Top 1 khu vực theo `Sales_Volume`)*
  - **EV Share (%)** *(tỷ trọng xe điện)*
  - **Total Units Sold** *(`Sum(Sales_Volume)`)*
  - **Top Models by Sales** *(Top 1 dòng xe theo `Sales_Volume`)*
  - **Total Revenue USD** *(`Sum(Price_USD)`)*
  - **AVG Price per Unit USD** *(`Average(Price_USD)`)*
- **Xu hướng theo thời gian:**
  - *Total Sales by USD* (Clustered Column Chart theo `Year`)
  - *Total Sales (USD) & Total Units by Year* (Line and Clustered Column Combo Chart)
- **Cơ cấu doanh thu (Donut Charts):**
  - *Total Sales by Region USD*
  - *Total Sales by Fuel Type USD*
- **Phân tích theo dòng xe (Treemaps):**
  - *Models by Total Sales USD*
  - *Models by Total Units*
- **Tỷ trọng sản lượng theo khu vực (100% Stacked Column Charts):**
  - *Total Units by Region and Fuel Type*
  - *Total Units by Region and Transmission*
  - *Total Units by Region and Colors*
- **Nhận diện thương hiệu:** Logo BMW.

> **Lưu ý:** Hai file phân tích sử dụng hai tập dữ liệu khác nhau — `BMW_Final.ipynb` phân tích dữ liệu xe Đức đã qua sử dụng (`german_cars.xlsx`), trong khi `Final_BMW.pbix` trực quan hóa dữ liệu doanh số BMW toàn cầu giai đoạn 2010–2024 (đã nhúng sẵn trong `.pbix`).

---

## Hướng dẫn sử dụng

### Chạy `BMW_Final.ipynb`
1. Mở file bằng **Google Colab** hoặc **Jupyter Notebook / VS Code**.
2. Cài đặt các thư viện cần thiết (nếu chạy local):
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn openpyxl
   ```
3. Cung cấp file dữ liệu `german_cars.xlsx` (không đính kèm trong repository này) và cập nhật biến `file_path` ở các cell đọc dữ liệu (mặc định đang trỏ tới `/content/drive/MyDrive/german_cars.xlsx`).
4. Chạy tuần tự các cell để tái tạo biểu đồ, mô hình dự báo và xuất file `german_cars_enriched.csv`, `strategy1_target_list.csv`.

### Mở `Final_BMW.pbix`
1. Tải và cài đặt **Microsoft Power BI Desktop**.
2. Mở trực tiếp file `Final_BMW.pbix` để xem và tương tác với các biểu đồ, bộ lọc và KPI.

---

## Lưu ý kỹ thuật khi đọc notebook
- Trong `Cell 2` (K-Means), phần chú thích mô tả giả định nhãn cụm chưa khớp với kết quả trung bình thực tế in ra — bảng giá trị thực tế trong README này đã được đối chiếu trực tiếp từ output của notebook.
- Trong `Cell 1` (mô phỏng lợi nhuận CPO), mô hình `GradientBoostingRegressor` dự báo `Fair_Value` trên toàn bộ tập BMW 2018–2019 (bao gồm cả các mẫu từng nằm trong tập huấn luyện), vì vậy nên xem kết quả mô phỏng như kịch bản minh họa và đánh giá lại trên tập kiểm tra độc lập nếu triển khai thực tế.
- Các cell đầu ra trong notebook có một số cảnh báo `FutureWarning` từ `seaborn` liên quan tới việc truyền `palette` mà chưa gán `hue`; không ảnh hưởng đến kết quả biểu đồ.

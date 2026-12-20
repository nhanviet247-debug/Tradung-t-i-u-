# Ứng dụng Web Tối ưu hóa Danh mục Đầu tư (Streamlit)

Ứng dụng Streamlit được xây dựng từ notebook `RSI_MACD_Top5_MinimumVariance_HOSE_2020_2023.ipynb`, hỗ trợ sàng lọc cổ phiếu theo động lượng **RSI + MACD**, tối ưu tỷ trọng **Minimum Variance (Ledoit–Wolf)** có giới hạn tỷ trọng, tái cân bằng hàng tháng có chi phí giao dịch, kiểm định ngoài mẫu (Out-of-Sample), đối chứng **Equal Weight**, và xuất báo cáo Excel 12 sheets.

## Cấu trúc thư mục gợi ý khi tải lên GitHub

```text
your-repo/
├── app.py
├── requirements.txt
├── README.md
└── HOSE_2020_2023.csv   # (tùy chọn) đặt cùng thư mục để app tự đọc mặc định
```

> Lưu ý: Nếu bạn không đưa `HOSE_2020_2023.csv` lên GitHub (hoặc file dữ liệu riêng tư), ứng dụng vẫn hoạt động bình thường nhờ tính năng **Tải file CSV từ máy** hoặc chế độ **Dữ liệu giả lập (DEMO)**.

## Tính năng chính

- **3 nguồn dữ liệu linh hoạt**: tự động đọc `HOSE_2020_2023.csv` (nếu có), tải file CSV mới từ giao diện web, hoặc chạy chế độ **DEMO**.
- **Hỗ trợ file lịch sử thành viên Universe** (`date, ticker`) tùy chọn để giảm *survivorship bias*.
- **Đúng logic định lượng từ notebook**:
  - Chỉ báo RSI (Wilder EWM) & MACD Histogram chuẩn hóa theo giá `Close`.
  - Xếp hạng percentile rank, lọc động lượng và chọn tối đa Top N mã (mặc định Top 5).
  - Tối ưu **Minimum Variance** với ma trận hiệp phương sai **Ledoit–Wolf shrinkage**, không bán khống, trần tỷ trọng mỗi mã `max_weight`.
  - Khớp lệnh T+1 theo giá `Open`, tính phí giao dịch chính xác bằng `brentq`, xử lý bảo thủ phiên `volume = 0` (hoãn tái cân bằng nếu mã đang giữ không giao dịch; không mua mã mới có `volume = 0`).
  - Chia Training / Test theo ranh giới tháng, Grid Search tối ưu **Sharpe Training sau phí** hoặc chạy nhanh 1 cấu hình tùy chỉnh.
- **Biểu đồ tương tác (Plotly)**: Equity Curve (base 100), Drawdown (%), phân bổ danh mục (Bar/Pie), số mã nắm giữ & tiền mặt, Sharpe vs Volatility và độ nhạy tham số Grid Search.
- **Kiểm định tự động & Xuất Excel**: kiểm tra các ràng buộc tính hợp lệ và tải xuống báo cáo `RSI_MACD_Portfolio_Results.xlsx` (12 sheets).

## Chạy ứng dụng trên máy (Local)

1. Cài đặt thư viện:
   ```bash
   pip install -r requirements.txt
   ```
2. Chạy Streamlit:
   ```bash
   streamlit run app.py
   ```
3. Trình duyệt sẽ tự động mở địa chỉ `http://localhost:8501`.

## Triển khai (Deploy) lên Streamlit Community Cloud

1. Tạo một repository mới trên **GitHub**.
2. Tải lên 3 file `app.py`, `requirements.txt`, `README.md` (và `HOSE_2020_2023.csv` nếu muốn app mở lên có sẵn dữ liệu).
3. Truy cập [https://share.streamlit.io](https://share.streamlit.io) và đăng nhập bằng tài khoản GitHub.
4. Nhấn **New app** → chọn repository, branch (`main`), và Main file path là `app.py`.
5. Nhấn **Deploy** và chờ Streamlit cài đặt thư viện từ `requirements.txt`.

## Định dạng dữ liệu CSV đầu vào

File CSV cần tối thiểu các cột (không phân biệt chữ hoa/thường):

- `date`: ngày giao dịch (mặc định `%m/%d/%Y` giống `HOSE_2020_2023.csv`, có thể đổi trong giao diện).
- `ticker`: mã cổ phiếu.
- `adj_open`, `adj_close` (nếu bật giá điều chỉnh) **hoặc** `open`, `close`.
- `volume` (tùy chọn, dùng cho quy tắc không khớp lệnh ngày `volume = 0`).

## Lưu ý miễn trừ trách nhiệm

Ứng dụng chỉ phục vụ mục đích nghiên cứu, học tập và kiểm thử chiến lược định lượng. Các giả định mô phỏng (lô phân số, không mô phỏng trần/sàn, thuế riêng, chu kỳ thanh toán...) có thể khác biệt so với giao dịch thực tế. **Không sử dụng kết quả giả lập làm khuyến nghị hoặc tín hiệu đầu tư.**

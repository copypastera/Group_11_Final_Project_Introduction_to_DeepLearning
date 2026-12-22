# Hướng dẫn chạy và đối chiếu kết quả

Repo dùng Python 3.11. Tất cả lệnh bên dưới chạy tại thư mục gốc bằng PowerShell. Trong workspace hiện tại, môi trường `.venv` đã có đủ thư viện.

## Xem báo cáo hoặc tạo lại biểu đồ

Bạn có thể mở ngay [báo cáo PDF](../reports/group-report.pdf), [slide](../reports/slides.pptx) và [bảng kết quả theo từng site](../reports/summary.md). Để tạo lại năm biểu đồ và bảng từ các CSV gốc đã chuẩn hóa, chạy lệnh sau.

```powershell
.\.venv\Scripts\python.exe -m driams report
```

Lệnh in ra đường dẫn tới `summary.md`. Các tệp mới nằm trong `runs/`. Có thể chạy trên bản clone sạch sau khi cài thư viện. Không cần dữ liệu mẫu hay checkpoint.

## Cài trên máy mới

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Xác minh dữ liệu và kết quả đã nộp

```powershell
.\.venv\Scripts\python.exe -m driams check --exact
.\.venv\Scripts\python.exe -m driams audit
```

- `check --exact` kiểm tra 8 tệp trong `data/prepared/`, dựng lại các tập từ seed 42 và đối chiếu từng vector với manifest.
- `audit` cần thêm các xác suất gốc trong `runs/original/`. Lệnh tính lại chỉ số từ các xác suất này, không huấn luyện hoặc suy luận. [Danh sách tệp cần có](../results/reference/README.md).
- Git chỉ chứa mã, tài liệu, checksum và kết quả tổng hợp. Nếu chuyển máy, sao chép riêng `data/prepared/` và `runs/original/` từ bản gốc khi có quyền sử dụng. [Hướng dẫn dựng dữ liệu từ DRIAMS](../data/README.md) mô tả cách khác để tạo các tập đầu vào.

## Huấn luyện lại khi cần

```powershell
.\.venv\Scripts\python.exe -m driams run --out runs/full
.\.venv\Scripts\python.exe -m driams replay runs/full
```

`run` huấn luyện và đánh giá trên CPU. Chọn thư mục đầu ra mới cho mỗi lần chạy hoặc bỏ `--out` để tự đặt tên. `replay` chỉ tính lại chỉ số từ xác suất của lần chạy Python đã hoàn tất. Có thể dùng `run --quick` để kiểm tra luồng với một epoch, nhưng không dùng kết quả này trong báo cáo.

Mở `delta_vs_reference.csv` để so sánh trung bình mới trừ trung bình gốc theo phương pháp, site và điểm bất định. Ba thành viên dùng thiết bị và phiên bản thư viện khác nhau nên kết quả huấn luyện có thể lệch. Lần chuyển đổi này chỉ xác minh đầu vào, công thức đánh giá và khả năng dựng lại báo cáo từ kết quả đã lưu.

## Khi trình bày

1. Dùng [biểu đồ khác biệt giữa các site](../reports/figures/shift.png) để giải thích vì sao cần đánh giá ngoài site A. Độ chính xác 92,67% là của bài toán nhận diện site.
2. Dùng [AUROC và FNR](../reports/figures/performance.png) để phân biệt khả năng xếp hạng với lỗi tại ngưỡng phân loại 0,5.
3. Dùng [bảng xếp hạng lỗi](../reports/figures/ranking.png) để so sánh entropy với các chỉ số bất đồng giữa dự đoán.
4. Dùng [biểu đồ chuyển ngưỡng](../reports/figures/transfer.png) và [đường risk–coverage](../reports/figures/curves.png) để giải thích giới hạn của ngưỡng chọn trên A. Với ensemble ở D, 16,12% là tỷ lệ sai trên tất cả mẫu được chấp nhận. 95,04% là tỷ lệ bỏ sót trong nhóm mẫu thực sự kháng đã được chấp nhận.

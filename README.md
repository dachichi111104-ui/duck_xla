# DuckCare AI — Phát hiện vịt lật ngửa (môn Xử lý ảnh & Thị giác máy tính)

YOLOv8n (2 lớp `than`, `chan`) → BoT-SORT → luật hình học chân/thân → bộ đếm thời gian
(nghi vấn ≥ 1,0 s, cảnh báo đỏ ≥ 2,5 s). "Lật ngửa" là kết luận từ luật, không phải lớp của model.

## Cài đặt (Windows, Python 3.11)

```powershell
git clone https://github.com/dachichi111104-ui/duck_xla.git
cd duck_xla
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Chạy

Nhấp đúp `CHAY_APP_DEMO.bat`, hoặc:

```powershell
.venv\Scripts\python.exe app.py
```

Nút **Ma Trận Nhầm Lẫn** hiển thị ma trận từ các video đã chạy phân tích hết ở màn hình chính (video trong `binh_thuong/` hoặc `lat_ngua/` tự có nhãn, video khác gán nhãn ngay trong bảng). Đánh giá hàng loạt bằng dòng lệnh:

```powershell
.venv\Scripts\python.exe evaluation.py D:\du_lieu_danh_gia
```

Ảnh bằng chứng lưu ở `evidence/`, kết quả đánh giá ở `ket_qua_danh_gia/` (cả hai nằm trong thư mục dự án này).

## Cấu trúc

| Tệp | Vai trò |
|---|---|
| `app.py` | Giao diện PyQt6 |
| `detector.py` | Pipeline phát hiện, bám vết, bộ đếm thời gian |
| `evaluation.py`, `confusion_dialog.py` | Ma trận nhầm lẫn mức clip |
| `models/best.pt` | Weights YOLOv8n đang dùng |
| `duckai_package/` | Luật hình học, cấu hình BoT-SORT và công cụ đi kèm |

`duckai_package/` là **bản sao** từ dự án chính. Khi repo này nằm trong dự án chính, ứng dụng ưu tiên
`../duckai_package`; sửa luật ở dự án chính thì nhớ chép lại sang đây.

# 🍅 TOMAI — Nền tảng phân tích bệnh lá cà chua

TOMAI không chỉ là một mô hình trí tuệ nhân tạo nhận diện bệnh trên lá cà chua, mà còn là cầu nối giữa công nghệ và nông nghiệp. Thông qua việc phân tích hình ảnh và dự đoán tình trạng bệnh, TOMAI hướng đến hỗ trợ người nông dân phát hiện sớm nguy cơ, chăm sóc cây trồng hiệu quả và góp phần bảo vệ thành quả lao động.

## Kiến trúc hệ thống (3 giai đoạn)
1. **Phát hiện & khoanh vùng lá (`YOLOv8n`):** Tự động định vị lá cà chua và loại bỏ ảnh không phải lá.
2. **Tách nền thông minh (`rembg u2netp`):** Loại bỏ đất/cành nền phức tạp về phông xám đồng nhất `(128, 128, 128)`.
3. **Phân loại 10 trạng thái lá (`CODE_2 Ensemble`):** Kết hợp **ResNet50 (45%) + EfficientNetB0 (30%) + MobileNetV2_B (25%)**, hỗ trợ **TTA ×4** và bản đồ nhiệt giải thích **Grad-CAM++**.

## Cấu trúc thư mục `TOMAI-FINAL`
```text
TOMAI-FINAL/
├── app.py                     # Ứng dụng web Streamlit chính
├── inference_code2.py         # Lõi suy luận YOLOv8n + rembg + Ensemble + Grad-CAM++
├── disease_info.json          # Dữ liệu 10 trạng thái lá & phác đồ xử lý tiếng Việt
├── requirements.txt           # Thư viện Python (tối ưu CPU cho Streamlit Cloud)
├── packages.txt               # Thư viện hệ thống Linux cho OpenCV/YOLO trên Cloud
├── runtime.txt                # Cố định Python 3.11 cho Streamlit Cloud
├── .streamlit/config.toml     # Cấu hình giao diện & giới hạn tải ảnh 20 MB
├── assets/
│   ├── tomai_logo.jpg
│   └── greenhouse_walk_bg.jpg # Ảnh nền động lối đi vườn cà chua
├── sample_images/             # 30 ảnh đối chứng thực tế cho 10 lớp
└── models/                    # Đặt 4 file .pt vào đây trước khi chạy/push
```

## Chạy thử trên máy tính (Windows)
1. Chép 4 file `.pt` (`resnet50_code2.pt`, `effnetb0_code2.pt`, `mobilenetv2_code2.pt`, `yolo_leaf_wayA_best.pt`) vào thư mục `models/`.
2. Chạy ứng dụng:
```powershell
D:\tomato_venv\Scripts\streamlit.exe run app.py
```

## Đưa lên GitHub Public & Triển khai miễn phí trên Streamlit Community Cloud
1. Tạo 1 repository **Public** mới trên GitHub (ví dụ `TOMAI-FINAL`).
2. Mở Terminal trong thư mục `TOMAI-FINAL` (sau khi đã chép 4 file `.pt` vào `models/`) và đẩy lên GitHub:
```powershell
git init
git add .
git commit -m "Deploy TOMAI-FINAL web app"
git branch -M main
git remote add origin https://github.com/<TEN-GITHUB-CUA-BAN>/TOMAI-FINAL.git
git push -u origin main
```
3. Truy cập `https://share.streamlit.io` → bấm **Create app** → chọn repo `TOMAI-FINAL`, branch `main`, Main file path `app.py` → bấm **Deploy**.

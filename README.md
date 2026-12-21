# phone-rv-aspect-sa: phân tích cảm xúc theo khía cạnh cho review điện thoại tiếng Việt

Đồ án môn Web Mining của nhóm 5. Hệ thống đọc một review điện thoại tiếng Việt và trả về:

- **T1:** polarity của cả review (positive, neutral, negative).
- **T2:** polarity của từng aspect được nhắc tới, trong 10 aspect: SCREEN, CAMERA, FEATURES, BATTERY, PERFORMANCE, STORAGE, DESIGN, PRICE, GENERAL, SER&ACC.

Tám phương pháp, từ M0 (majority class) đến M7 (LLM prompting), chạy trên cùng dữ liệu, cùng tiền xử lý và cùng cách chấm điểm, để mọi chênh lệch điểm số đến từ phương pháp.

**Trạng thái:** mới có khung repo và các script dữ liệu. Code hạ tầng chung (loader, base class, chấm điểm) chưa viết, nên `scripts/evaluate.py` mới có phần dòng lệnh.

## Cấu trúc

```
src/phone_aspect_sa/       package chính
scripts/
  download_data.py        tải UIT-ViSFD vào data/raw/ rồi kiểm tra với manifest
  build_manifest.py       ghi hoặc kiểm tra data/manifest.json
  evaluate.py             chấm một file dự đoán (chưa cài đặt)
data/
  raw/                    dữ liệu gốc, không nằm trong git
  manifest.json           checksum và thống kê của dữ liệu gốc, nằm trong git
  README.md               mô tả dữ liệu
tests/
```

## Bắt đầu

Cần Python 3.10 trở lên và [uv](https://docs.astral.sh/uv/).

```
git clone <url-repo> && cd phone-rv-aspect-sa
uv sync
uv run python scripts/download_data.py
uv run pytest
```

`download_data.py` kết thúc bằng dòng `data/raw/ matches data/manifest.json.` nếu bạn có đúng bản dữ liệu của cả nhóm. Xem [data/README.md](data/README.md) để biết thêm về dữ liệu.

Ai cần thêm thư viện cho phương pháp của mình (ví dụ `torch`, `transformers`) thì thêm bằng `uv add <tên>` trong nhánh của mình, để `uv.lock` đi cùng PR.

## Quy tắc chung

- **Dev để chỉnh, test để chấm.** Chọn tham số, model và prompt chỉ trên dev. Test chấm một lần cho mỗi model cuối.
- **Input chỉ là text.** Không phương pháp nào được dùng `n_star`, trừ luật số sao của M0.
- **Không sửa `data/raw/`.** Mọi tiền xử lý làm trong code.

## Làm việc với git

- Mỗi người làm trên nhánh riêng, đặt tên theo phương pháp, ví dụ `m5-encoders`.
- Gộp vào `main` qua pull request, có ít nhất một người khác review.
- Không commit dữ liệu, checkpoint model, API key hay file `.env`; `.gitignore` đã chặn các loại file này.

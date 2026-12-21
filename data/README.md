# Dữ liệu: UIT-ViSFD

`data/raw/` không nằm trong git. Mỗi người tự tải về bằng:

```
uv run python scripts/download_data.py
```

Script tải `UIT-ViSFD.zip` từ repo của tác giả, lấy ba file `Train.csv`, `Dev.csv`, `Test.csv` vào `data/raw/`, rồi so với `data/manifest.json`. Không sửa các file trong `data/raw/`: mọi tiền xử lý làm trong code, để ai cũng bắt đầu từ cùng một dữ liệu.

- Nguồn: https://github.com/LuongPhan/UIT-ViSFD
- Giấy phép: miễn phí cho mục đích nghiên cứu. Dùng cho mục đích thương mại phải liên hệ tác giả.

## Manifest

`data/manifest.json` nằm trong git và mô tả bản dữ liệu cả nhóm dùng. Với mỗi split, nó ghi SHA-256, kích thước, số dòng, các cột, số cặp aspect và polarity, phân bố polarity, số review theo aspect và phân bố số sao.

```
uv run python scripts/build_manifest.py --check   # data/raw/ có khớp manifest không
uv run python scripts/build_manifest.py           # ghi lại manifest từ data/raw/
```

Chỉ ghi lại manifest khi cả nhóm đồng ý đổi bản dữ liệu. `tests/test_data_manifest.py` kiểm tra manifest vẫn khớp các con số trong proposal:

| Split | Review | Cặp aspect và polarity | Review có nhãn `GENERAL` |
| --- | --- | --- | --- |
| train | 7,786 | 23,872 | 4,866 |
| dev | 1,112 | 3,316 | 689 |
| test | 2,224 | 6,722 | 1,381 |

## Các cột

| Cột | Nội dung |
| --- | --- |
| `index` | Số thứ tự của review trong file |
| `comment` | Nội dung review, là input duy nhất của mọi phương pháp |
| `n_star` | Số sao từ 1 đến 5; chỉ luật số sao của M0 được dùng |
| `date_time` | Thời điểm đăng review |
| `label` | Danh sách cặp aspect và polarity |

Ví dụ một giá trị `label`:

```
{SCREEN#Positive};{FEATURES#Positive};{PERFORMANCE#Positive};{GENERAL#Positive};
```

Mỗi cặp nằm trong `{ASPECT#Polarity}`. Nhãn `{OTHERS}` không có polarity, đánh dấu phần review không đánh giá aspect nào, và có thể đi cùng các cặp khác.

## Trích dẫn

L. L. Phan et al. "SA2SL: From Aspect-Based Sentiment Analysis to Social Listening System for Business Intelligence." KSEM 2021, pp. 647–658. https://doi.org/10.1007/978-3-030-82147-0_53

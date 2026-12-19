# Morphological Processing — Traditional CV

## 1. Mục tiêu và phạm vi

Module này nhận binary mask từ ColorSegmentor và làm sạch vùng foreground (quả chanh) trước khi tách từng vật thể. Không đọc video, không fit ngưỡng HSV, không sử dụng annotation ở runtime, không tìm ID hoặc đếm quả.

- Input: NumPy ndarray, shape (H, W), dtype uint8, chỉ có 0 (background) và 255 (foreground).
- Output: binary mask mới, cùng kích thước và dtype; không sửa input.
- MorphologyService nhận frame BGR, gọi SegmentationService và sau đó MorphologicalProcessor.

## 2. Pipeline

```mermaid
flowchart TD
    A[BGR frame] --> B[Gaussian blur 5x5 and HSV]
    B --> C[ColorSegmentor]
    C --> D[Raw binary mask]
    D --> E[Opening]
    E --> F[Closing - optional]
    F --> G[Connected component area filter]
    G --> H[Hole filling]
    H --> I[Refined binary mask]
    I --> J[Instance separation - future]
```

Thứ tự thực thi trong process(): Opening -> Closing -> Area Filtering -> Hole Filling. Mỗi bước có thể tắt. Baseline hiện tại tắt Closing. Chưa tích hợp Watershed.

## 3. Thuật toán

### 3.1 Erosion / Dilation

Kernel (structuring element) là tập offset lân cận quanh một pixel. Với ảnh nhị phân, erosion đặt pixel thành trắng nếu toàn bộ vị trí hoạt động của kernel là trắng; dilation đặt pixel thành trắng nếu ít nhất một vị trí hoạt động là trắng (theo cách xử lý biên của OpenCV).

- Erosion: thu nhỏ foreground, xóa đường nối mỏng hoặc nhiễu nhỏ.
- Dilation: mở rộng foreground, nối khe nhỏ nhưng có thể nối nhầm hai quả.
- Kernel hỗ trợ rectangle, cross, ellipse; kích thước là số lẻ dương; iterations là số nguyên không âm.

Opening = erosion rồi dilation; loại bỏ các cấu trúc foreground nhỏ/hẹp trong khi phục hồi tương đối kích thước vùng lớn. Closing = dilation rồi erosion; khép các khe/lỗ nhỏ nhưng có thể gộp các quả chanh gần nhau. Dùng cv2.morphologyEx; kernel lớn không đảm bảo khôi phục lỗ lớn và có thể làm mất viền mỏng.

### 3.2 Connected Component Filtering

Lọc vùng trắng theo số pixel, khác với Hole Filling (lấp vùng đen).

1. Dùng cv2.connectedComponentsWithStats để gán nhãn cho từng nhóm pixel trắng liên thông.
2. Lấy CC_STAT_AREA (số pixel trắng) của từng nhãn.
3. Giữ nhãn có diện tích >= min_area; luôn loại label 0 (background).
4. Ánh xạ từng pixel theo bảng keep[labels], tạo lại mask 0/255.

8-connectivity gồm ngang, dọc, chéo; 4-connectivity chỉ ngang/dọc. Không làm co/giãn các component được giữ. Với N = H x W, thời gian và bộ nhớ bổ sung xấp xỉ O(N) với thuật toán gán nhãn của OpenCV; labels là ma trận int32. Không có max component area vì một vùng lớn có thể chứa nhiều quả chanh chạm nhau.

Hạn chế: nhiễu dính vào quả chanh hoặc vùng nền có diện tích lớn có thể vẫn tồn tại. Quả chanh ở xa hoặc bị che/cắt có thể nhỏ hơn ngưỡng và bị mất. Cần đánh giá detection/counting riêng; IoU pixel không bảo đảm giữ từng quả.

### 3.3 Hole Filling (Flood Fill)

Lỗ kín là nhóm pixel đen không liên thông với biên ảnh theo connectivity đã chọn. Không dùng kernel để lấp lỗ.

1. Padding một pixel đen bao quanh mask để (0,0) luôn là background bên ngoài.
2. cv2.floodFill từ (0,0), đổi toàn bộ background liên thông từ 0 thành 255.
3. Đảo mask đã flood để lấy các lỗ đen còn lại dưới dạng foreground trắng.
4. Nếu max_hole_area được đặt, dùng connected components trên mask lỗ và giữ các lỗ có diện tích <= giới hạn.
5. OR các lỗ hợp lệ vào mask gốc và trả về kích thước ban đầu.

Tổng thời gian và bộ nhớ bổ sung xấp xỉ O(N). Có thể lấp lỗ lớn mà không tăng kernel. Lỗ thông ra biên không được lấp; vùng nền bị bao quanh bởi nhiều quả chanh cũng có thể bị lấp nhầm. Background connectivity=8 thận trọng hơn khi có khe chéo.

### 3.4 Tại sao chọn thứ tự này?

Opening loại nhiễu và cầu nối mỏng, sau đó area filter loại vùng trắng nhỏ còn lại, cuối cùng HoleFiller khôi phục vùng đen kín trong các component đã giữ. Lọc diện tích trước lấp lỗ giúp tránh việc một vòng nhiễu nhỏ được lấp thành component lớn đủ vượt ngưỡng. Closing tắt vì thực nghiệm trước không cho thấy lợi ích đủ để dùng trong baseline. Opening đôi khi làm đứt viền mỏng, nên không phải mọi lỗ đều được khôi phục.

## 4. Cấu hình baseline tạm chốt

Định nghĩa ở [configs/traditional/baseline.py](../../../configs/traditional/baseline.py) (không đổi mặc định chung của MorphologyConfig).

| Tham số | Giá trị |
| --- | --- |
| Gaussian blur | 5x5, sigma 0 |
| CLAHE | Tắt |
| HSV lower / upper | (19, 102, 19) / (69, 255, 243) |
| Kernel | Rectangle 7x7 |
| Opening / Closing iterations | 1 / 0 |
| Min component area | 898 pixel |
| Foreground connectivity | 8 |
| Hole filling / background connectivity | Bật / 8 |
| Max hole area | None (không giới hạn) |

Các ngưỡng HSV được sinh từ train (P5-P95, mở rộng H upper theo P99); ứng viên diện tích được khảo sát từ 4.890 polygon train, 898 px xấp xỉ P5 tại độ phân giải 1080x1920. Chọn cấu hình trên validation (25 ảnh), không dùng test để tuning. Không áp dụng mù quáng min_area cố định khi đổi độ phân giải/góc camera.

Kết quả lịch sử từ notebook area experiments do người dùng chạy:

| Phương pháp | IoU | Precision | Recall |
| --- | ---: | ---: | ---: |
| Expanded HSV + Opening + Hole Filling | 83.87% | 88.95% | 93.62% |
| Thêm Area Filtering, 898 px (baseline chọn) | 85.00% | 90.48% | 93.34% |
| Thêm Area Filtering, 1196 px (IoU cao nhất trong sweep) | 85.14% | 90.79% | 93.19% |

Chọn 898 thay vì 1196 để bảo thủ hơn với vật thể nhỏ, chấp nhận giảm 0.14 điểm phần trăm IoU. Đây chưa phải cấu hình được xác nhận tối ưu cho đếm. Thời gian 64.20 ms/frame của cấu hình 898 là timing lịch sử trong sweep (HSV thresholding và refinement, không gồm preprocessing, metrics, I/O hay tracking/counting); không phải FPS end-to-end. Chưa xác nhận lại trên dataset thực sau khi tích hợp class.

## 5. Cách sử dụng

Từ repository root:

```python
from src.traditional.morphology.morphology_service import MorphologyService

service = MorphologyService.from_baseline()
mask = service.process(frame_bgr)
```

Khởi tạo service một lần, tái sử dụng cho các frame tiếp theo. Không calibration mỗi frame. Để xử lý mask có sẵn:

```python
from configs.traditional.baseline import BASELINE_MORPHOLOGY
from src.traditional.morphology import MorphologicalProcessor

processor = MorphologicalProcessor(BASELINE_MORPHOLOGY)
refined = processor.process(raw_mask)
```

Có thể cấu hình riêng với MorphologyConfig; min_component_area=None tắt area filtering, fill_holes=False tắt Hole Filling, iterations=0 bỏ qua bước kernel tương ứng. Các class HoleFiller và ConnectedComponentFilter cũng dùng độc lập.

## 6. Cấu trúc và kiểm thử

| File | Trách nhiệm |
| --- | --- |
| morphological_processor.py | Erosion/Dilation/Opening/Closing, điều phối xử lý mask |
| connected_component_filter.py | Lọc foreground theo diện tích pixel |
| hole_filler.py | Flood Fill và giới hạn diện tích lỗ tùy chọn |
| morphology_service.py | Tích hợp segmentation với refinement |
| configs/traditional/morphology.py | Validation tham số và bật/tắt bước |
| configs/traditional/baseline.py | Cấu hình baseline cố định |

```powershell
python -m pytest tests/traditional -v
```

Notebook [04_foreground_baseline.ipynb](../../../notebooks/traditional/foreground/04_foreground_baseline.ipynb) kiểm tra runtime tích hợp, so sánh mask raw/refined và tính micro IoU, Dice, Precision, Recall, FPR trên validation. Không mở test. Notebook không chạy fit hay sweep, nhằm xác nhận cấu hình đã chốt. Các notebook thực nghiệm trước vẫn giữ riêng.

## 7. Bước tiếp theo

Refined mask là foreground chung, chưa có nhãn instance. Watershed/Distance Transform sẽ thử tách các quả chanh dính nhau, sau đó detection, tracking và counting. Cần đánh giá object recall, counting error và FPS end-to-end, không chỉ IoU pixel. Không tiếp tục tinh chỉnh trên test.

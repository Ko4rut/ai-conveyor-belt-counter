# Instance Separation — Traditional Computer Vision Baseline

## 1. Mục tiêu và phương án

Module Instance Separation nhận binary mask đã được làm sạch bởi MorphologyService và phân chia foreground thành các vùng có nhãn riêng biệt. Trong bài toán đếm chanh trên băng chuyền, nhiều quả có thể tiếp xúc nhau và tạo thành một vùng liên thông. Nếu chỉ sử dụng Connected Components trên binary mask, một cụm nhiều quả có thể bị xem là một vật thể.

Phương án được chọn là **Distance Transform → Basic Local Maxima → Marker-controlled Watershed**:

- Distance Transform biểu diễn độ sâu hình học của từng pixel bên trong foreground.
- Marker Extraction tìm các vùng cực đại cục bộ làm hạt giống (seed) cho các vật thể tiềm năng.
- Watershed mở rộng các vùng từ seed dựa trên địa hình của Distance Map để phân chia foreground.

Đây là baseline đơn giản, không có bước học mô hình hoặc tinh chỉnh marker. Mục tiêu là hoàn thành pipeline có thể tái lập trước khi cải tiến độ chính xác và tốc độ. Module không sửa Foreground Baseline, không nhận diện lớp vật thể và chưa thực hiện tracking hay counting.

## 2. Luồng xử lý

```mermaid
flowchart TD
    A["Refined Binary Mask (uint8, 0/255)"] --> B["Distance Transform"]
    B --> C["Distance Map (float32)"]
    C --> D["Marker Extraction: Local Maxima + Connected Components"]
    D --> E["Marker Label Map (int32)"]
    A --> F["Marker-controlled Watershed"]
    C --> F
    E --> F
    F --> G["Instance Label Map (int32)"]
    G --> H["Object Detection / Extraction"]
```

Ba bước xử lý được tích hợp trong `InstanceSeparationService`. Object Detection là module downstream, nằm ngoài phạm vi Instance Separation.

## 3. Thuật toán

### 3.1. Distance Transform

**Ý tưởng:** pixel nằm sâu bên trong vật thể thường có khoảng cách đến background lớn hơn pixel ở gần biên. Với các vật thể có hình dạng tương đối tròn như quả chanh, vùng có khoảng cách lớn là ứng viên cho vùng tâm. Hai quả tiếp xúc nhau vẫn có thể tạo ra hai đỉnh khác nhau trên Distance Map.

Cho $B$ là tập pixel background, khoảng cách Euclidean tại pixel $p=(x,y)$ được xác định bởi:

$$
D(x,y)=\min_{(u,v)\in B}\sqrt{(x-u)^2+(y-v)^2}
$$

**Các bước:**

1. Kiểm tra input là mảng 2D không rỗng, dtype `uint8`, chỉ chứa 0 và 255.
2. Padding thêm một pixel background (0) quanh bốn biên ảnh.
3. Sử dụng `cv2.distanceTransform` với `cv2.DIST_L2` và `mask_size=0` (exact Euclidean Distance Transform).
4. Cắt bỏ padding, trả về Distance Map có cùng kích thước với input.

```python
padded = cv2.copyMakeBorder(
    mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
)
distances = cv2.distanceTransform(padded, cv2.DIST_L2, 0)
distance_map = distances[1:-1, 1:-1].copy()
```

**Input:** refined binary mask, `uint8`, shape `(H, W)`.

**Output:** Distance Map, `float32`, shape `(H, W)`, đơn vị pixel. Background bằng 0, foreground có giá trị dương. Không normalize Distance Map trong runtime.

Padding giúp khoảng cách hữu hạn cả khi foreground phủ toàn bộ ảnh. Tuy nhiên, xem bên ngoài ảnh là background có thể làm lệch hoặc làm yếu cực đại của vật thể bị cắt ở biên.

### 3.2. Marker Extraction — Basic Local Maxima

**Ý tưởng:** một pixel không cần có khoảng cách lớn nhất toàn ảnh mà chỉ cần đạt cực đại trong vùng lân cận. Cách này tránh phụ thuộc vào giá trị cực đại của quả lớn nhất, vốn có thể khiến quả nhỏ ở xa camera bị bỏ sót nếu dùng Global Threshold.

Gọi $N_3(p)$ là cửa sổ vuông 3×3 chứa pixel $p$. Pixel được giữ lại khi:

$$
P(p)=\begin{cases}
1 & D(p)>0\ \text{và}\ D(p)=\max_{q\in N_3(p)}D(q)\\
0 & \text{ngược lại}
\end{cases}
$$

**Các bước:**

1. Kiểm tra Distance Map là mảng 2D `float32`, không rỗng, có giá trị hữu hạn và không âm.
2. Dùng grayscale dilation với kernel 3×3 toàn số 1 để tính giá trị lớn nhất trong vùng lân cận.
3. So sánh Distance Map với kết quả dilation, chỉ giữ các pixel có giá trị bằng cực đại lân cận và lớn hơn 0.
4. Dùng Connected Components với 8-connectivity để gộp các pixel cực đại liền kề và gán ID riêng cho từng vùng seed.

```python
kernel = np.ones((3, 3), dtype=np.uint8)
local_max = cv2.dilate(distance_map, kernel)
peaks = ((distance_map == local_max) & (distance_map > 0)).astype(np.uint8)
_, markers = cv2.connectedComponents(peaks, connectivity=8)
```

**Input:** Distance Map, `float32`, shape `(H, W)`.

**Output:** Marker Label Map, `int32`, shape `(H, W)`. Giá trị 0 là pixel không thuộc seed; giá trị dương là ID vùng seed.

| Trường hợp | Cách xử lý của baseline |
| --- | --- |
| Một cực đại | Tạo một vùng marker |
| Hai cực đại tách biệt trong cùng một foreground component | Giữ cả hai vùng marker để Watershed phân chia |
| Nhiều pixel cực đại liền kề (plateau) | Gộp thành một vùng marker theo 8-connectivity |
| Một quả có nhiều cực đại giả | Vẫn giữ các vùng marker; chấp nhận nguy cơ over-segmentation |
| Không có foreground | Không tạo marker |

Không random chọn tâm, không đặt ngưỡng khoảng cách theo cực đại toàn ảnh, không lọc peak height/distance, không smoothing hay H-Maxima. Marker là một vùng seed, không nhất thiết là một điểm centroid.

Lưu ý: phép so sánh bằng với dilation là detector cực đại cục bộ cơ bản, không phải bộ phát hiện regional maxima hoàn chỉnh. Nó có thể giữ cả những đoạn bằng phẳng trên sườn đỉnh (flat shoulders) và tạo nhiều marker giả.

### 3.3. Marker-controlled Watershed

**Ý tưởng:** xem Distance Map như bản đồ địa hình. Giá trị khoảng cách lớn thường nằm sâu trong vật thể. Đảo dấu Distance Map để biến những vùng cao này thành các vùng trũng:

$$
T(p)=-D(p)
$$

Watershed thực hiện flooding từ các marker đã biết, ưu tiên địa hình thấp và chỉ lan truyền bên trong foreground. Khi nhiều vùng seed cạnh tranh, thuật toán phân chia pixel giữa các vùng, tạo ranh giới theo sự thay đổi nhãn.

**Các bước:**

1. Kiểm tra shape, dtype, tính hợp lệ của mask, Distance Map và Marker Label Map. Vùng Distance Map dương phải đúng bằng foreground; marker phải không âm và nằm trong foreground.
2. Nếu không có marker, trả về Label Map toàn số 0.
3. Gọi `skimage.segmentation.watershed` trên negative Distance Map, với mask foreground, 8-connectivity và `watershed_line=False`.
4. Trả về Instance Label Map kiểu `int32`, giữ nguyên ID của các seed.

```python
from skimage.segmentation import watershed

instance_labels = watershed(
    -distance_map,
    markers=markers,
    mask=refined_mask > 0,
    connectivity=2,      # 8-connectivity trong Scikit-image 2D
    watershed_line=False,
).astype(np.int32, copy=False)
```

**Input:** Refined Mask (`uint8`), Distance Map (`float32`), Marker Label Map (`int32`), cùng shape `(H, W)`.

**Output:** Instance Label Map, `int32`, shape `(H, W)`.

- 0: background hoặc vùng foreground không thể tiếp cận từ seed theo connectivity.
- ID dương: vùng phân đoạn ứng với marker có cùng ID.
- Không sinh đường biên nhãn -1 hoặc đường biên 0 riêng giữa các instance; hai vùng tiếp xúc trực tiếp nhưng khác ID.

Chọn `watershed_line=False` để không chủ động bỏ thêm pixel foreground tại ranh giới. Thuật toán không tự gộp hoặc loại bỏ marker thừa. Nếu một quả có nhiều seed khác ID, nó có thể bị chia thành nhiều instance. Nếu nhiều quả chỉ có một seed, chúng có thể bị gộp.

## 4. Cấu hình baseline

Các dataclass cấu hình nằm tại [configs/traditional/instance_separation.py](../../../configs/traditional/instance_separation.py).

| Module | Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- | --- |
| Distance Transform | `mask_size` | 0 | Exact L2; cho phép 3 hoặc 5 để thử phép xấp xỉ chamfer sau này |
| Marker Extraction | `neighborhood_size` | 3 | Kernel vuông; số nguyên lẻ từ 3 trở lên |
| Marker Extraction | `connectivity` | 8 | Cho phép 4 hoặc 8 |
| Watershed | `connectivity` | 8 | Cho phép 4 hoặc 8; ánh xạ thành 1 hoặc 2 trong Scikit-image |
| Watershed | `watershed_line` | False | Giá trị cố định trong implementation |

Không có tham số ngẫu nhiên. Các giá trị mặc định là cấu hình baseline, chưa phải bộ tham số được tối ưu.

## 5. Cấu trúc và cách sử dụng

```text
src/traditional/instance_separation/
├── __init__.py
├── distance_transform.py
├── marker_extractor.py
├── watershed_segmentor.py
├── instance_separation_service.py
└── README.md
```

| Class | Trách nhiệm |
| --- | --- |
| `DistanceTransform` | Tính khoảng cách tới background |
| `MarkerExtractor` | Xác định và đánh nhãn các vùng seed |
| `WatershedSegmentor` | Phân đoạn foreground theo seed và Distance Map |
| `InstanceSeparationService` | Điều phối ba bước, hỗ trợ truyền các stage instance từ bên ngoài |

Sử dụng service cho từng frame:

```python
from src.traditional.morphology.morphology_service import MorphologyService
from src.traditional.instance_separation import InstanceSeparationService
from src.traditional.object_detection import ObjectDetector

foreground = MorphologyService.from_baseline()
separator = InstanceSeparationService()
detector = ObjectDetector()

# frame: ảnh BGR từ video reader
refined_mask = foreground.process(frame)
instance_labels = separator.process(refined_mask)
detections = detector.process(instance_labels)
```

Có thể chạy từng bước để quan sát intermediate output:

```python
from src.traditional.instance_separation import (
    DistanceTransform,
    MarkerExtractor,
    WatershedSegmentor,
)

distance_map = DistanceTransform().process(refined_mask)
markers = MarkerExtractor().process(distance_map)
instance_labels = WatershedSegmentor().process(
    refined_mask, distance_map, markers
)
```

Service chỉ nhận mask, không nhận trực tiếp BGR frame. Các module không sửa dữ liệu đầu vào. Instance ID chỉ có ý nghĩa trong frame hiện tại, không phải Track ID. Số ID dương là số instance dự đoán, chưa phải số quả chanh đã đi qua đường đếm.

## 6. Kiểm thử và thực nghiệm

Chạy từ thư mục gốc repository:

```bash
python -m pytest tests/traditional/unit/test_distance_transform.py tests/traditional/unit/test_marker_extractor.py tests/traditional/unit/test_watershed_segmentor.py -v
```

Các notebook thực nghiệm:

| Notebook | Nội dung kiểm tra |
| --- | --- |
| [05_distance_transform.ipynb](../../../notebooks/traditional/instance_separation/05_distance_transform.ipynb) | Distance Map, hình tròn tiếp xúc, thời gian xử lý |
| [06_marker_extraction.ipynb](../../../notebooks/traditional/instance_separation/06_marker_extraction.ipynb) | Marker trên ảnh thực tế, polygon coverage, marker thừa/thiếu và thời gian xử lý |
| [07_watershed_segmentation.ipynb](../../../notebooks/traditional/instance_separation/07_watershed_segmentation.ipynb) | Instance Label Map, ghép cặp một-một tại IoU ≥ 0.5, Precision/Recall/F1, Count MAE và thời gian từng bước |

Các notebook sử dụng validation set, không tuning trên test set. Polygon coverage trong notebook 06 là chỉ số chẩn đoán seed, không đồng nghĩa với instance recall. Count MAE đo số lượng instance trên từng frame, không phải sai số đếm qua đường đếm trong video. Kết quả thời gian cần so sánh trong cùng điều kiện benchmark.

## 7. Hạn chế và hướng cải tiến

Baseline chủ động giữ thuật toán đơn giản. Những hạn chế sau cần được ghi nhận khi đánh giá:

| Hạn chế | Nguyên nhân / hướng cải tiến |
| --- | --- |
| Over-segmentation | Local Maxima 3×3 có thể sinh nhiều seed trên một quả; nghiên cứu H-Maxima, peak prominence, minimum peak distance hoặc neighborhood thích nghi |
| Under-segmentation | Quả tiếp xúc mạnh có thể không tạo đủ cực đại; cải thiện seed extraction |
| Foreground bị khuyết hoặc sai | Watershed không khôi phục pixel nằm ngoài mask; cải thiện segmentation, morphology hoặc ROI |
| Vật thể thay đổi kích thước theo phối cảnh | Cân nhắc tham số phụ thuộc vị trí/kích thước, tránh ngưỡng toàn ảnh thiếu cơ sở |
| Chi phí xử lý | Profile từng bước với cấu hình và điều kiện chạy cố định; đánh giá exact/approximate Distance Transform và cách thực hiện Watershed |

Các phương án trên **chưa được triển khai trong baseline này**. Sau khi hoàn thành Object Detection, Tracking và Counting, có thể dùng baseline hiện tại làm đối chứng để đo tác động của từng cải tiến.

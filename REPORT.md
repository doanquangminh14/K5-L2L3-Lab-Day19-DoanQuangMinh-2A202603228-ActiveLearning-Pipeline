# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định cho cả baseline và 3 lần train, cấu hình `epochs=50`, `imgsz=640`, `batch=8`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh từ 3 đoạn ghi (`R04`, `R05`, `R06`, mỗi đoạn 10 ảnh), tổng cộng **98 box** gồm `car`: **84**, `truck`: **5**, `pedestrian`: **9** (trong đó có 3 ảnh không có vật đạt tiêu chí là `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Tôi chạy `python tools/al.py init --seed 42` và giữ nguyên danh sách 20 ảnh được gợi ý trong `selections/round0.txt`. Cách này lấy rải đều trên cả 7 đoạn ghi trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh) và buộc các ảnh cùng đoạn cách nhau ít nhất 3 giây, giúp tập train ban đầu phủ nhiều góc đường và điều kiện ánh sáng khác nhau mà không bị trùng khung hình liên tiếp.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Xe RV / motorhome đỗ hai bên đường (ví dụ trong `d19_272.jpg`) không gán vào `car` hay `truck` vì là xe nhà ở, không thuộc nhóm xe con hay xe chở hàng/chuyên dụng thông thường.
  - Xe bị che gần hết sau xe phía trước hoặc chỉ ló một phần nhỏ không rõ thân xe (như xe ở phía sau bên trái trong `d19_272.jpg`) thì bỏ qua.
  - Xe bán tải đã lắp thùng chuyên dụng hoặc hộp dụng cụ cao hơn cabin (như xe `SVS` trong `d19_070.jpg` và xe tải nhỏ ở `d19_025.jpg`) gán thống nhất là `truck`, còn pickup thùng thấp hoặc có giá nóc vẫn gán `car`.
  - Người đang ngồi đạp xe (như ở mép phải ảnh `d19_253.jpg`) không gán `pedestrian` theo đúng guideline.
  - Những ảnh đường trống chỉ có chấm xe rất xa dưới ngưỡng 16 px (`d19_068.jpg`, `d19_057.jpg`, `d19_061.jpg`) không vẽ box và vẫn đánh dấu đã duyệt.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.627 | 0.786 | 0.786 | 0.786 | 0.854 | 0.382 | 0.645 |
| round0 | 20 | 0.664 | 0.837 | 0.837 | 0.837 | 0.906 | 0.664 | 0.422 |
| round1 | 35 | 0.719 | 0.849 | 0.806 | 0.827 | 0.924 | 0.775 | 0.459 |
| round2 | 50 | 0.724 | 0.838 | 0.847 | 0.843 | 0.903 | 0.781 | 0.487 |

*(Đo bằng `results/summary.md`, IoU = 0,50 trên cùng 30 ảnh test.)*

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 49 / 7 / 1 / 6 / 12 | `d19_086.jpg` (bất định 0.9246, 8 box ở conf 0.05): ảnh ngược sáng lúc chiều, bóng đổ dài, dãy xe đỗ bên trái xếp sát nhau (nhãn có 5 `car`, trong đó xe van trắng cũng được gán `car`, không có `truck`/`pedestrian`; bên phải cạnh cột đèn có một người đứng trong bóng tối mà lúc duyệt tôi đã bỏ sót chưa gán) nên model ra nhiều box tin cậy lưng chừng. Ngoài ra `d19_025.jpg` (0.8798) model đoán xe tải nhỏ thành `car` nên tôi phải đổi sang `truck` và kéo gọn box. |
| round2 | 15 / 15 | 39 / 2 / 0 / 4 / 1 | `d19_153.jpg` (bất định 0.7559, 9 box ở conf 0.05): cảnh ngã tư có nhiều xe đỗ/chạy cắt ngang (5 box `car`) và 1 người đi bộ đứng sát cột đèn bên phải (`pedestrian`). Phía xa bên phải có phần đầu xe trắng kéo sàn phẳng nằm sau hàng xe nhưng kích thước nhỏ và bị che bớt nên nhãn không có box `truck` nào, dễ làm model phân vân ở cụm xe chồng lấn đó. Vòng này model cũng chọn 2 ảnh 0 box (`d19_057.jpg`, `d19_061.jpg`, điểm 0.5000) do không có dự đoán nào trên nền đường thoáng. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** `mAP50` tăng từ **0.627** (baseline) lên **0.664** (`round0`), **0.719** (`round1`) và đạt **0.724** ở `round2` (+0.097 so với baseline). Tuy nhiên mức tăng không đều giữa các lớp: `car` tăng từ 0.854 lên 0.924 ở `round1` rồi giữ 0.903 ở `round2`, `truck` tăng mạnh từ 0.382 lên 0.781, trong khi `pedestrian` lại giảm từ 0.645 xuống 0.422 ngay sau `round0` và chỉ nhích lại lên 0.487 ở `round2`.
- **Lớp cải thiện nhiều nhất, lớp kém nhất và vì sao:**
  - Cải thiện nhiều nhất là **`truck`** (AP50 tăng từ **0.382** lên **0.781**). Baseline COCO hay nhận nhầm các xe khác hoặc vật ven đường thành `truck` (11 FP, precision chỉ đạt 0.267). Sau khi học thêm nhãn đúng theo guideline, số FP của `truck` giảm xuống còn 3 ở cả `round1` và `round2`, kéo precision lên 0.500–0.571. Dù vậy, bộ test chỉ có đúng 5 box `truck` nên chỉ cần thay đổi 1 box là AP50 biến động rất mạnh.
  - Kém nhất là **`pedestrian`** (AP50 ở `round2` là **0.487**, vẫn thấp hơn baseline **0.645**). Nguyên nhân có thể do dữ liệu train có quá ít mẫu người: 20 ảnh vòng 0 chỉ có 6 box `pedestrian`, vòng 1 thêm 2 box và vòng 2 thêm 4 box (tổng cả 50 ảnh chỉ có 12 box `pedestrian` so với 141 box `car`+`truck`, gồm 133 `car` và 8 `truck`). Khi chỉ fine-tune đầu phát hiện (`freeze=23`) trên tập dữ liệu lệch mạnh như vậy, đầu dự đoán có thể bị kéo lệch về lớp `car` và giảm nhạy với lớp `pedestrian` so với trọng số COCO gốc, khiến recall của `pedestrian` tụt từ 0.556 (baseline) xuống 0.333–0.444.
- **Lỗi theo ID ảnh (ở `round2`):**
  - **Bỏ sót (FN):** `d19_042.jpg` — model bỏ sót cả 4 đối tượng ở đoạn đường cong phía xa, gồm 2 `car`, 1 `truck` và 1 `pedestrian` (`[369, 131, 380, 163]`). Giả thuyết: các đối tượng nằm ở tầm xa với chiều cao sát ngưỡng 16–32 px, đặc biệt người đi bộ đứng trong vùng tối dưới tán cây bên cạnh biển STOP nên độ tương phản rất thấp, dễ bị hòa vào nền khi ảnh resize về 640.
  - **Nhận nhầm (FP):** `d19_253.jpg` — model dự đoán `pedestrian` (`conf = 0.6295`, `[439.7, 121.1, 466.3, 183.6]`) ở sát mép phải cho một người đang đạp xe đạp, trong khi theo guideline người đang đạp xe không được gán `pedestrian`. Giả thuyết: backbone giữ nguyên trọng số COCO vốn quen gán cả người đi xe đạp thành `person`, còn trong 50 ảnh train hầu như chưa có đủ ví dụ người đi xe đạp để model học cách loại trừ. (Ngoài ra ở `d19_070.jpg`, chiếc xe bán tải lắp thùng chuyên dụng bên phải bị model đoán là `car` với `conf = 0.6827` thay vì `truck`, gây đồng thời 1 FP `car` và 1 FN `truck`.)
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ở vòng 0, cách lấy đều theo đoạn ghi chọn phải 4 ảnh trống hoàn toàn 0 box (`d19_039.jpg`, `d19_155.jpg`, `d19_195.jpg`, `d19_278.jpg`), trung bình chỉ có **2,25 box/ảnh** (45 box / 20 ảnh).
  - Sang vòng 1, model ưu tiên các khung hình phức tạp, nhiều xe chồng lấn hoặc ánh sáng gắt (6/15 ảnh từ `R07`), cho tới **4,20 box/ảnh** (63 box / 15 ảnh). Đây cũng là vòng tốn công sửa pre-label nhất vì model còn non (phải xóa 12 box thừa, sửa 7 box, thêm 6 box và đổi lớp 1 box).
  - Đến vòng 2, độ bất định cao nhất giảm từ 0.9246 xuống 0.7559; model tiếp tục gom nhiều ảnh ở giao lộ đông (`R08` 6 ảnh, `R03` 4 ảnh, trung bình 3,00 box/ảnh) kèm 2 ảnh trống để kiểm tra nền, nhưng pre-label đã sạch hơn hẳn nên tôi chỉ phải chỉnh 2 box, thêm 4 box và xóa 1 box.

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ 3 đoạn ghi:** 30 ảnh chỉ lấy từ `R04`, `R05`, `R06` nên bối cảnh đường, thời tiết và góc camera lặp lại khá nhiều, chưa đại diện hết cho các tình huống thực tế khác. Nghiêm trọng hơn là mất cân bằng lớp ngay trong tập test (`car`: 84, `pedestrian`: 9, `truck`: 5): chỉ cần model đoán đúng hay sai thêm 1 chiếc `truck` hoặc 1 người đi bộ là AP50 của lớp đó nhảy 10–20%, kéo theo mAP50 dao động mạnh (ví dụ ở `round2`, recall `truck` giảm từ 0.80 xuống 0.60 nhưng AP50 `truck` vẫn nhích từ 0.775 lên 0.781). Vì vậy không nên chỉ nhìn mỗi con số mAP50 tăng nhẹ mà kết luận model chắc chắn tốt hơn trên mọi lớp.
- **Dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ:** Tôi dừng ở **round2** (50 ảnh train) vì đã hoàn thành đủ 2 vòng Active Learning theo yêu cầu chính của lab và độ cải thiện mAP50 từ `round1` (0.719) sang `round2` (0.724) bắt đầu chậm lại khi chỉ train phần head (`freeze=23`). Nếu có thêm 2 giờ, tôi sẽ làm tiếp vòng 3 trên danh sách `selections/round3.txt` sẵn có, đồng thời rà bổ sung thêm các ảnh trong pool có `pedestrian` và `truck` (cũng như ảnh có người đi xe đạp) để khắc phục tình trạng thiếu mẫu ở hai lớp yếu, rồi thử mở khóa thêm một phần backbone (`freeze` thấp hơn 23) trên một nhánh thí nghiệm riêng để model thích nghi tốt hơn với quy ước phân biệt `truck` chuyên dụng và loại bỏ người đi xe đạp.

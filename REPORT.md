# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603256
Link fork GitHub: https://github.com/maawong-design/K5-L2-DAY18-MaiVanPhong-2A202603256-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): máy cá nhân, Intel Core i7-8565U, CPU

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Tôi rà ảnh bằng bảng ảnh có khung và đối chiếu ảnh gốc. Ở 24 ảnh test giữ 141 box, chỉnh 0, thêm 0, xóa 2; ở 30 ảnh train giữ 149 box, chỉnh 0, thêm 0, xóa 28. Lỗi rõ nhất của nhãn tự động là nhận nắp xe của camera thành `car` sát mép dưới: r019.jpg, r030.jpg, r045.jpg và r047.jpg. Tôi xóa các khung này rồi xuất lại nhãn YOLO. Trường hợp khó là ô tô ở sát mép phải của r015.jpg: chỉ thấy một phần thân xe nhưng phần nhìn thấy đủ lớn, nên tôi giữ khung car theo quy tắc gán phần nhìn thấy.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 63.9

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 51.6 | 61.1 | 42.1 | 79.0 |
| synth_only | 35.9 | 44.7 | 27.1 | 99.8 |

`synth_only` đạt 99,8 AP50 trên ảnh mô phỏng nhưng chỉ 35,9 trên ảnh thật, tạo gap 63,9 điểm. Ở r028.jpg, nhiều xe ở xa và phần xe gần mép phải có khung đỏ trong `results/synth_only_misses.jpg`; r011.jpg còn bỏ sót xe tải và người đi bộ nhỏ. Ảnh thật có bóng cây, lóe sáng và vật bị che một phần, trong khi ảnh mô phỏng có bề mặt và ánh sáng đều hơn. Chênh lệch này ủng hộ việc trộn ảnh thật khi train, nhưng riêng 24 ảnh thật chưa đủ để khái quát cho mọi điều kiện đường phố.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tôi giữ seed 0, 400 bước, imgsz 480 và freeze 10 ở mọi lượt. Hai baseline cho thấy chỉ dùng ảnh synthetic gây gap lớn, nên tôi thử trộn ảnh thật với ảnh synthetic. Từ `data/synth.csv`, tôi lọc `night=0`, còn 224 ảnh ứng viên ban ngày; thứ tự chọn ảnh do seed cố định quyết định. `datasets/mix200/train.txt` có 30 ảnh thật và 200 ảnh synthetic; `datasets/mix100/train.txt` có 30 ảnh thật và 100 ảnh synthetic, trong đó 100 ảnh là tập con của 200 ảnh. Không ảnh `test_real` nào được đưa vào train.

1. `mix200`: giả thuyết thêm ảnh synthetic ban ngày vào 30 ảnh thật sẽ tăng độ đa dạng và AP50 thật. Tôi dùng 200 ảnh, không augmentation; AP50 thật đạt 59,8, tăng 8,2 so với `real_only` 51,6. `mix200_batch.jpg` cho thấy box car và person còn bám vật thể; cảnh synthetic vẫn có sương và xe buýt không gán nhãn. Quyết định tiếp theo: giảm xuống 100 ảnh để đo ảnh hưởng lượng synthetic.
2. `mix100`: chỉ giảm số synthetic từ 200 xuống 100. Giả thuyết giảm tỷ lệ miền mô phỏng sẽ bớt lấn át ảnh thật; AP50 thật đạt 56,0, thấp hơn `mix200` 3,8 nhưng vẫn hơn `real_only` 4,4. Vì kết quả giảm, tôi giữ lượt này làm mốc để thử riêng lật ngang, chưa kết luận 100 ảnh là lượng tốt nhất.
3. `mix100_flip`: giữ 100 ảnh và bật `fliplr=0.5`. Giả thuyết lật ngang giúp model bớt lệ thuộc vị trí vật thể; AP50 thật đạt 57,7, hơn `mix100` 1,7. Car tăng 66,0 lên 71,4 nhưng person giảm 45,9 xuống 44,0, nên lợi ích không đồng đều. `mix100_flip_batch.jpg` cho thấy xe, người và box vẫn khớp sau lật. Quyết định tiếp theo: thêm mosaic để kiểm tra liệu ghép cảnh có giúp người nhỏ và bị che.
4. `mix100_mosaic`: giữ lật ngang và thêm `mosaic=0.5`, không đổi dữ liệu. Giả thuyết ghép nhiều cảnh tăng đa dạng bố cục; AP50 thật đạt 69,9, hơn `mix100_flip` 12,2 và hơn `real_only` 18,3. Person đạt 68,1, car 71,7. `mix100_mosaic_batch.jpg` có mảnh ảnh ghép rõ, các box hiển thị theo vật thể nhưng vài vật bị cắt tại đường ghép. Tôi chọn lượt này để kết luận; cần kiểm thêm seed và tập ảnh độc lập trước khi khẳng định hiệu quả rộng hơn.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 51.6 | 61.1 | 42.1 | 50.4 | 74.7 | 79.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 35.9 | 44.7 | 27.1 | 27.0 | 95.0 | 99.8 |
| mix100_mosaic | 30+100+0 | 400 | 480 | 10 | 69.9 | 71.7 | 68.1 | 58.2 | 81.2 | 99.7 |
| mix200 | 30+200+0 | 400 | 480 | 10 | 59.8 | 69.8 | 49.7 | 56.7 | 79.2 | 99.6 |
| mix100_flip | 30+100+0 | 400 | 480 | 10 | 57.7 | 71.4 | 44.0 | 54.6 | 82.8 | 99.7 |
| mix100 | 30+100+0 | 400 | 480 | 10 | 56.0 | 66.0 | 45.9 | 50.4 | 85.5 | 99.8 |

Tôi chọn `mix100_mosaic` vì AP50 thật 69,9 là cao nhất trong sáu lượt, tăng 18,3 điểm so với `real_only` 51,6. Mức tăng chủ yếu nổi bật ở person (42,1 lên 68,1), còn car tăng 61,1 lên 71,7. Tuy vậy, các cấu hình được so và chọn trên cùng 24 ảnh thật nên kết quả có nguy cơ khớp riêng tập này; chỉ có một seed và các cảnh thật phần lớn là ban ngày. Ảnh `mix100_mosaic_misses.jpg` vẫn còn xe nhỏ bị bỏ sót ở r028.jpg. Kết quả này chưa thay cho phép đo trên tập chấm độc lập của Coach.

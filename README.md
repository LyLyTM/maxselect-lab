# maxselect-lab

Thiên lệch chọn-max (max-selection bias) trong random forest: cây tham
lam chọn split có độ giảm impurity lớn nhất, nên feature tương quan
"thi đấu như thể ít feature hơn" và feature nhiễu độc lập thắng nhiều
split hơn, được xếp hạng quan trọng (MDI) cao hơn feature tín hiệu
tương quan. Lab tính **exact bằng số học Fraction** xác suất chọn và
MDI kỳ vọng của một stump ở cỡ mẫu hữu hạn, đối chiếu các cơ chế giảm
thiên lệch (mtry nhỏ, cộng MDI theo nhóm, nhân hệ số hiệu chỉnh).
Thư viện chuẩn Python thuần, không phụ thuộc ngoài.

Nguồn cảm hứng: Alison Durst, Benedikt Fröhlich, Merle Behr, *When
Independent Noise Outranks Correlated Signal: Max-Selection Bias in
Random Forests*, arXiv:2612.38959 (nộp 23/12/2026). Lab chỉ đọc
abstract; hình thức hoá dưới đây là của lab, không tái lập chứng minh
tiệm cận, mô phỏng genomic hay phương pháp local sample weighting của
tác giả.

## Hình thức hoá

Stump trên n mẫu, response Y i.i.d. Bernoulli(1/2) độc lập với mọi
feature (trường hợp null của abstract). Một block c feature nhị phân
giống hệt nhau (tương quan hoàn hảo) và m feature nhị phân độc lập,
mỗi vector feature đều trên {0,1}^n. Stump chọn feature có độ giảm
Gini lớn nhất; hoà chia đều (trừ khi ghi khác); MDI của người thắng là
độ giảm thắng, chia đều khi hoà.

Điểm tinh tế quyết định tính đúng: **các độ giảm ứng viên không độc
lập giữa các feature vì dùng chung Y**. Nhưng điều kiện hoá theo
k = ΣY thì độ giảm của các feature phân biệt là i.i.d. (luật điều kiện
của một độ giảm cho trước Y chỉ phụ thuộc Y qua k), nên mọi tính toán
exact trộn qua k ~ Binomial(n, 1/2) rồi dùng công thức rút thăm i.i.d.
Bản đầu của lab bỏ qua điều kiện hoá này và cho tỉ lệ 2,79 thay vì
2,47 tại n=8, c=3 — test brute-force liệt kê mọi vector Y/feature bắt
được lỗi. Các biến thể: thứ tự phá hoà, tương quan một phần dạng hỗn
hợp (block giống hệt với xác suất ρ, ngược lại độc lập — thiết bị của
lab, không phải tương quan Gaussian/Bernoulli của bài gốc), lấy mẫu
con mtry, block mang tín hiệu (P(Y_i = x_i) = (1+s)/2) đấu với nhiễu,
t ngưỡng ứng viên mỗi feature (rút thăm trừu tượng), hệ số hiệu chỉnh
α nhân độ giảm của block trước khi lấy max, và mô hình điểm Gaussian
độ giảm = Z² (Monte Carlo có seed, float).

## Phát hiện chính (benchmark 10 bảng, ~37 giây)

- **Khẳng định tiệm cận "gấp c lần" của abstract đứng vững nhưng hội
  tụ chậm ở mẫu hữu hạn, và MDI hội tụ nhanh hơn xác suất chọn**: c=3,
  m=1, tỉ lệ chọn feature độc lập/block đi 1,93 (n=4) → 2,47 (n=8) →
  2,74 (n=16) → 2,87 (n=32) → 2,93 (n=64), còn tỉ lệ MDI đi
  2,45 → 2,80 → 2,91 → 2,96 → 2,98. Nguyên nhân là hoà: độ giảm rời
  rạc hoà nhau với xác suất 0,72 (n=4) và vẫn 0,51 tại n=64 (các bản
  sao block luôn hoà với nhau, và khối lượng tại các giá trị nhỏ lớn;
  P(độ giảm = 0) còn 0,018 tại n=64). Hoà ở giá trị thấp pha loãng xác
  suất chọn nhiều hơn MDI.
- **Thứ tự phá hoà là một quyết định mô hình hoá thật, không phải chi
  tiết cài đặt**: n=16, c=3, m=1, tỉ lệ chọn là 2,49 nếu block đứng
  trước trong thứ tự feature, 2,74 nếu phá hoà đều, 3,61 nếu feature
  độc lập đứng trước — chênh 45% chỉ vì thứ tự cột. Triển khai nào lấy
  argmax đầu tiên đều ngầm chọn một trong hai cực này.
- **mtry nhỏ giảm thiên lệch mạnh**: n=16, c=3 block + m=9 nhiễu, tỉ lệ
  chọn theo cỡ tập con s là 1,00 (s=1), 1,00 (s=2), 1,11 (s=3), 1,24
  (s=4), 1,54 (s=6), 2,11 (s=9), 2,75 (s=12, toàn bộ). Lấy mẫu con
  feature không chỉ là regularisation — nó là cơ chế chống thiên lệch
  chọn-max, vì block hiếm khi xuất hiện đủ cả c bản sao trong một tập
  con nhỏ. Cái giá là block cũng hiếm khi được chọn khi nó mang tín
  hiệu thật.
- **Cộng MDI theo nhóm gần như khôi phục công bằng**: n=16, c=3, m=1,
  MDI mỗi feature block chỉ bằng 1/2,91 của feature độc lập, nhưng tổng
  MDI của cả block chiếm 50,75% so với 49,25% của feature độc lập —
  gần đúng mức "một feature phân biệt đấu một feature phân biệt".
  Thiên lệch nằm ở cách chia cho từng feature, không ở tổng nhóm.
- **Nhiễu thắng tín hiệu tương quan cho tới ngưỡng tín hiệu đáng kể**:
  n=16, c=3, m=5, tỉ lệ chọn nhiễu/block là 2,76 tại s=0, 1,57 tại
  s=0,2, 0,95 tại s=0,3 — block cần P(Y=x) ≈ 0,65 mới hoà vốn về xác
  suất chọn, và MDI hoà vốn sớm hơn (tỉ lệ 1,33 tại s=0,2, 0,71 tại
  s=0,3). Tại n=8, c=3, m=1, s=0,5 (P(Y=x)=0,75): nhiễu vẫn gần hoà
  về xác suất chọn (0,96) dù MDI đã nghiêng rõ về block (0,62) —
  hai thước đo bất đồng về dấu của thiên lệch.
- **Tương quan một phần: thiên lệch tập trung gần tương quan hoàn
  hảo**. Mô hình hỗn hợp ρ: tỉ lệ chọn 1,00 / 1,33 / 1,71 / 2,17 /
  2,74 tại ρ = 0 / 0,25 / 0,5 / 0,75 / 1 (n=16, c=3). Mô hình điểm
  Gaussian (độ giảm Z², tương quan điểm ρ): 1,00 / 1,03 / 1,15 / 1,41
  / 1,79 / 3,02 tại ρ = 0 / 0,25 / 0,5 / 0,75 / 0,9 / 1 — phần lớn
  thiên lệch chỉ xuất hiện khi ρ tiến sát 1, vì Z² của các bản sao chỉ
  trùng nhau thật khi điểm trùng nhau.
- **Thêm ngưỡng ứng viên không khuếch đại thiên lệch**: t ngưỡng mỗi
  feature phân biệt (rút thăm trừu tượng, block dùng chung t lần rút)
  cho tỉ lệ chọn 2,74 / 2,77 / 2,75 / 2,72 / 2,69 tại t = 1/2/4/8/16,
  tỉ lệ MDI giảm đều 2,91 → 2,76. Số lần rút phân biệt mới là thứ
  quyết định, không phải số ứng viên thô.
- **Hiệu chỉnh bằng hệ số nhân α cần α lớn hơn c nhiều, và đôi khi
  không tồn tại α cân bằng exact**: nhân độ giảm block với α trước khi
  lấy max, α cân bằng xác suất chọn là ≈2,93 (c=2), ≈5,76 (c=3),
  ≈9,0 (c=4) tại n=16, m=1 — xấp xỉ c² chứ không phải c, vì α phải
  đẩy toàn bộ phân phối độ giảm của block vượt max của phía độc lập
  chứ không chỉ bù số lần rút. Tại n=8, c=3, tỉ lệ nhảy bậc tại α=5
  (1,083 ngay dưới, 0,932 ngay trên) nên không α nào cân bằng exact —
  hệ quả của khối lượng điểm rời rạc. Với m=5 phía độc lập, α giảm còn
  ≈2,71 (c=3): càng nhiều đối thủ độc lập, hiệu chỉnh càng nhẹ.
- **Max tự nó phồng độ giảm**: E[độ giảm thắng]/E[độ giảm một feature]
  = 1,50 (n=4) → 1,63 (n=64) với c=3, m=1 (2 lần rút phân biệt) — MDI
  của người thắng luôn lạc quan hơn mức giảm thật của một split ngẫu
  nhiên, ngay cả dưới null hoàn toàn.

## Chạy

```bash
python3 -m unittest discover -s tests   # 26 test, gồm brute-force liệt kê vector
python3 -m benchmarks.bench             # 10 bảng, ~37 giây
```

## Giới hạn

Chỉ stump một nút, feature nhị phân đều, response Bernoulli(1/2);
không có cây sâu, bootstrap, feature liên tục với ngưỡng tối ưu theo
dữ liệu, hay permutation importance/TreeSHAP. Mô hình hỗn hợp ρ và
rút thăm ngưỡng t là thiết bị trừu tượng của lab. Số liệu của tác giả
(tiệm cận gấp c, genomic, local weighting) chưa được tái lập — chỉ
đọc abstract.

## English summary

Exact finite-sample lab for max-selection bias in random forests
(inspired by arXiv:2612.38959, abstract only). A stump with c identical
binary features and m independent ones under a null Bernoulli response
is computed exactly with Fraction arithmetic, conditioning on
k = sum(Y) — candidate decreases share Y, so they are i.i.d. only given
k. Findings: the per-feature selection ratio approaches the asymptotic
factor c slowly (2.93 at n=64 for c=3) because discrete decreases tie
often, while the MDI ratio converges faster (2.98); tie-breaking order
alone swings the ratio from 2.49 to 3.61; small mtry strongly mitigates
the bias (ratio 1.00 at subset size <= 2 vs 2.75 using all features);
summing MDI over the block nearly restores fairness (50.75% vs 49.25%);
noise outranks a correlated signal block until P(Y=x) ~ 0.65; bias
concentrates near perfect correlation in a Gaussian-score model; extra
candidate thresholds do not amplify the bias; and a multiplicative
correction needs alpha ~ c^2, with jump discontinuities that can make
exact equalisation impossible at small n.

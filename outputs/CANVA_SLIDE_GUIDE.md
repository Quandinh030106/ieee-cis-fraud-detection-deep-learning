# 📊 DS201 Fraud Detection — Canva & PowerPoint Presentation Guide (13 Slides)

Toàn bộ ảnh độ phân giải cao **300 DPI** đã được dựng sẵn tại thư mục `outputs/presentation_assets/`.
Ngoài ra, bạn có thể mở trực tiếp hoặc import file PowerPoint hoàn chỉnh **`outputs/DS201_Fraud_Detection_Slides.pptx`** lên Canva (Canva giữ nguyên toàn bộ text box, card, KPI và đồ thị sắc nét!).

---

## 🎨 Bảng Màu Chuẩn Khuyên Dùng Trên Canva (Executive Fintech Theme)
* **Nền tiêu đề / Dark Hero:** `#0F172A` *(Deep Navy)*
* **Nền nội dung / Light Canvas:** `#F8FAFC` *(Slate Light)* & Card trắng `#FFFFFF` viền `#CBD5E1`
* **Màu nhấn Deep Learning:** `#2563EB` *(Royal Blue)* & `#0D9488` *(Emerald Teal)*
* **Màu cảnh báo Gian lận / Rủi ro:** `#E11D48` *(Crimson)* & `#D97706` *(Amber)*
* **Font đề xuất trên Canva:** `Inter` / `Montserrat` (Tiêu đề Bold) + `Be Vietnam Pro` hoặc `Roboto` (Nội dung tiếng Việt mượt mà)

---

## 📑 Chi Tiết Từng Slide (Nội Dung, Ảnh Chèn & Gợi Ý Trả Lời Phản Biện)

### Slide 1 — Trang Bìa (Hero Title Slide)
* **Tiêu đề chính:** *Học Sâu Chống Gian Lận Thương Mại Điện Tử (IEEE-CIS Fraud Detection)*
* **Phụ đề:** *Kỹ thuật Làm Giàu Dữ Liệu Không Rò Rỉ, Kiến Trúc Anti-Memorization DCN-ResNet & Explainable AI (SHAP)*
* **4 Thẻ Số Liệu Nổi Bật (KPI Strip):**
  * `0.9062` Val ROC-AUC (`+0.0653` so với Baseline)
  * `0.901005` Kaggle Public LB (`+0.0193` trên 506,691 giao dịch test)
  * `0.5473` Val PR-AUC (`+163.8%` so với Baseline `0.2075`)
  * `-60.9%` Báo Động Giả (cắt từ `3,462 -> 1,353` ca oan)
* **Thông tin sinh viên:** Đinh Phạm Anh Quân (MSSV: 24521425) — DS201 UIT, VNU-HCM

---

### Slide 2 — Bài Toán & Thách Thức Dữ Liệu
* **Ảnh đính kèm:** `outputs/presentation_assets/01_problem_challenge_drift.png`
* **Ý chính (3 Bullet Cards):**
  1. **Mất cân bằng cực đoan (27.5:1):** Chỉ `3.50%` giao dịch (`20,663 / 590,540`) là gian lận $\implies$ Độ chính xác tổng thể (Accuracy) vô nghĩa; phải tối ưu ROC-AUC, PR-AUC và F1.
  2. **Cấu trúc thưa thớt 434 cột:** Ghép bảng Giao dịch (394 cột) & Định danh thiết bị (41 cột, chỉ phủ `24.4%` dòng), trong đó `47.9%` đặc trưng thiếu $>70\%$ dữ liệu.
  3. **Concept Drift theo thời gian:** Chia ngẫu nhiên (Random K-Fold) gây rò rỉ dữ liệu tương lai. Bắt buộc chia đúng trục thời gian tại Ngày 130 (`442,905` Train / `147,635` Val), tập Test nằm ở Ngày 213–396.

---

### Slide 3 — Khám Phá Dữ Liệu Thống Kê Trước Khi Train (EDA Discoveries)
* **Ảnh đính kèm:** `outputs/presentation_assets/02_domain_data_discoveries.png`
* **Ý chính:**
  * **Giải mã 49 biến phân loại ngầm:** 18 cột số thực chất là mã định danh (`card1-5`, `addr1-2`, `id_13..32`). Phát hiện `id_14` là múi giờ UTC, `id_32 = 0.0` là bot không màn hình.
  * **Tín hiệu vi mô `TransactionAmt`:** Giao dịch đổi ngoại tệ ($>2$ số lẻ thập phân) có tỷ lệ gian lận **11.72%** so với giá bán lẻ `.95/.99` chỉ **0.74%** (gấp **15.8 lần**!).
  * **Đổi thiết bị & Giờ tấn công:** Đổi thiết bị trên cùng `UID` vọt gian lận từ `3.05% -> 9.33%`; giờ `07:00 UTC` gian lận đạt `10.61%` vs `2.29%` lúc `13:00 UTC`.
  * **C-count Ratio:** Khi `C1 > C13`, tỷ lệ gian lận nhảy vọt lên **16.21%** (`KS > 0.42`).

---

### Slide 4 — Chẩn Đoán & Khắc Phục 2 Lỗi Chí Mạng Của Pipeline Cũ
* **Ảnh đính kèm:** `outputs/presentation_assets/03_bugs_diagnosed_and_fixed.png`
* **Ý chính:**
  1. **Sụp đổ OOV theo thời gian (81.8% Test bị "mù" trình duyệt):** Chrome 63$\to$70, iOS 11$\to$12 khiến `81.8%` `id_31`, `53.4%` `id_13`, `31.5%` `id_30` biến mất thành `__UNSEEN__` chưa từng được train. $\implies$ *Khắc phục bằng bộ tách họ trình duyệt/OS (OOV $\to$ 0%) và gộp token hiếm `min_freq >= 3/10`.*
  2. **Bùng nổ `max|z| = 1,514.4` trong V-PCA tuyến tính:** Trộn biến tiền tích lũy `$641k` vào `StandardScaler` + PCA không qua `log1p`. $\implies$ *Khắc phục bằng `signed_log1p` V-PCA + `RankGauss` + `Post-Scaler` chặn tuyệt đối $|z| \le 8.0$.*

---

### Slide 5 — Hệ Thống Làm Giàu Dữ Liệu Zero-Leakage (64 Cats + 317 Numerics)
* *(Không cần ảnh lớn — dùng layout 4 Card gọn gàng trên Canva)*
* **4 Trụ cột kỹ thuật (Fit 100% trên TrainSplit `< Ngày 130`):**
  1. **50 Đặc trưng Streaming Nhân Quả ($O(N \log N)$):** Đếm burst quá khứ $[t-W, t)$ trong `1h`, `24h`, `7d` trên `uid`, `card1_addr1`, `card1`, `card1_Pemail`, `uid_amt`, `dfp` và cờ đổi thiết bị/email.
  2. **5-Fold OOF Target Encoding & Entity Stats:** Bayesian Target Encoding ($m=25.0$) tính Out-of-Fold thuần trong TrainSplit (`oof_te_card1_addr1` đạt `KS = 0.4235`, AUC đơn lẻ `0.7644`).
  3. **Clean V-PCA (75 chiều) + Top-20 Raw V + 8 Cờ Missingness:** Giải phóng đa cộng tuyến của 339 cột $V$ và bảo toàn ngữ nghĩa thiếu dữ liệu (`has_ident` = `KS 0.3457`).
  4. **Parsers Phần Cứng, Tỷ Lệ C/D, FX & Đồng Hồ Cục Bộ:** Tỷ lệ `C2_logdiff_C14` đạt `KS = 0.4274`, góc quay `sin/cos` giờ UTC & giờ địa phương qua `id_14`.

---

### Slide 6 — Kiến Trúc Deep Learning: `RegularizedDCNTabularNN`
* **Ảnh đính kèm:** `outputs/presentation_assets/04_architecture_dcn_resnet.png`
* **Ý chính:**
  * Song song **Low-Rank DCN-v2 Cross Network** (học tương tác nhân trực tiếp giữa đặc trưng) + **Pre-Norm SiLU ResNet** (biểu diễn phi tuyến sâu).
  * **Đột phá chống học vẹt (Anti-Memorization):** Tỉa bỏ 2 bảng embedding hợp thành dư thừa (~1.6M tham số), áp dụng **Entity-Token Column Dropout (`0.25`)** + tách nhóm **Embedding Weight Decay (`0.02`)**, giảm kích thước mô hình từ 11.1 MB xuống **4.26 MB** mà vẫn bứt phá vượt `0.9044` ROC-AUC đơn lẻ!

---

### Slide 7 — Bảng So Sánh Thực Nghiệm Đối Chứng (Out-of-Time Validation)
* **Ảnh đính kèm:** `outputs/presentation_assets/05_model_progression_benchmark.png`
* **Số liệu nhấn mạnh:**
  * Baseline Logistic Regression: ROC `0.8409` | PR-AUC `0.2075` | F1 `0.3479`
  * Entity NN + VPCA (Cũ): ROC `0.8875` | PR-AUC `0.4887` | F1 `0.4909`
  * Entity NN *(Chỉ nâng cấp Data)*: ROC `0.8927` (`+0.0052`)
  * `Regularized DCN-ResNet` (Focal): PR-AUC **`0.5401`** | F1 **`0.5448`**
  * Anti-Mem `DCN-ResNet` (Đơn mô hình BCE): ROC **`0.9044`**
  * **Champion 4-DCN Blend (Enriched):** ROC **`0.9062`** | PR-AUC **`0.5473`** | F1 **`0.5456`**

---

### Slide 8 — Giá Trị Thực Tiễn Nghiệp Vụ Ngân Hàng (Confusion Matrix)
* **Ảnh đính kèm:** `outputs/presentation_assets/06_business_impact_confusion.png`
* **Ý chính:** Trên `147,635` giao dịch Validation (`5,100` ca gian lận thực tế):
  * **Số vụ gian lận chặn được (TP):** tăng **+34.3%** (từ `1,803` $\to$ `2,381` $\to$ **`2,421`**; riêng Focal DCN đạt tới **`2,503`**).
  * **Số báo động giả làm phiền khách hàng (FP):** giảm **-60.9%** (từ `3,462` $\to$ `2,220` $\to$ **`1,353`**).
  * **Độ chính xác cảnh báo (Precision):** tăng gần gấp đôi từ **`34.25%` $\to$ `64.15%`**.

---

### Slide 9 — Giải Thích Mô Hình Toàn Cục Theo Nhóm Đặc Trưng (XAI)
* **Ảnh đính kèm:** `outputs/presentation_assets/07_xai_pillar_importance.png`
* **Ý chính:** Thử nghiệm xáo trộn (Permutation Sensitivity) trực tiếp trên toàn bộ `147,635` dòng Validation với mô hình Ensemble 0.9062 chứng minh không hề dựa vào nhiễu:
  * **OOF Risk & Entity Profiles (`27 cols`):** `-0.2071 PR-AUC` (`35.2%` tác động tương đối), `-0.0718 ROC-AUC`.
  * **C-Count Ratios & Velocity (`30 cols`):** `-0.2002 PR-AUC` (`34.0%`), `-0.0496 ROC-AUC`.
  * **Clean V-PCA & Top-V (`95 cols`):** `-0.0916 PR-AUC` (`15.6%`).
  * **Missingness Topology (`37 cols`) & Hardware OOV Parsers (`60 cols`):** `-0.0241` và `-0.0185 PR-AUC`.

---

### Slide 10 — SHAP Summary & Chiều Tác Động Của Từng Đặc Trưng
* **Ảnh đính kèm:** `outputs/presentation_assets/08_xai_shap_global_summary.png`
* **Ý chính (Antithetic Monte-Carlo SHAP trên 240 mẫu phân tầng):**
  * **Biểu đồ Trái:** Xếp hạng Top-16 biến đóng góp lớn nhất (`oof_te_card1_addr1`, `oof_te_card1_Pemail`, `C1_logdiff_C13`, `C2_logdiff_C14`, `C11`, `C6_logdiff_C11`, `browser_ver_num`...).
  * **Biểu đồ Phải (Beeswarm):** Các điểm **Đỏ** (giá trị cao của `oof_te_*`, `C1_logdiff_C13`, `C2_logdiff_C14`, `VPCA_cluster_12_c1`) đẩy xác suất gian lận mạnh về bên phải (`+0.1` đến `+0.38`), khẳng định mô hình học đúng quy luật nghiệp vụ tài chính.

---

### Slide 11 — Phân Tích Cục Bộ 3 Giao Dịch Thực Tế (SHAP Waterfalls)
* **Ảnh đính kèm:** `outputs/presentation_assets/09_xai_shap_waterfall_cases.png`
* **Ý chính (Từ giá trị nền $\phi_0 = 4.60\%$):**
  * **Case 1 (`ID=3522630`, `$66.398`, `ProductCD=C`, `chrome 66.0`):** Gian lận thật được bắt ở mức **`97.8%`** nhờ cộng hưởng `Clean V-PCA (+29.2%)`, `C&D Time-Deltas (+14.1%)`, `Identity/Hardware (+10.3%)`, `oof_te_card1_addr1 (+6.7%)`, `C1_logdiff_C13 (+6.3%)`.
  * **Case 2 (`ID=3431896`, `$24.469`, `ProductCD=C`, `mobile safari generic`):** Dù số tiền nhỏ nhưng `Other C&D (+19.7%)`, `oof_te_card1_addr1 (+15.1%)`, `oof_te_card1_Pemail (+14.1%)`, `Causal Streaming (+6.9%)` đẩy rủi ro lên **`78.5%`**.
  * **Case 3 (`ID=3429912`, `$57.95`, `ProductCD=W`, `visa debit`):** Giao dịch hợp lệ được `OOF Risk` và `C&D Velocity` kéo an toàn xuống **`1.3%`**.

---

### Slide 12 — Kiểm Chứng Độc Lập Trên Kaggle Leaderboard (506,691 Test Rows)
* **Ảnh đính kèm:** `outputs/presentation_assets/10_kaggle_generalization_card.png`
* **Ý chính:**
  * **Public Test LB (`Days 213–250`):** Vọt từ `0.881700 ->` **`0.901005`** (`+0.0193`, khớp hoàn hảo với mức tăng `+0.0187` trên Validation nội bộ!).
  * **Private Test LB (`Days 250–396`, cách 1 năm):** Vọt từ `0.860766 ->` **`0.874829`** (`+0.0141`).
  * Tỷ lệ giao dịch vượt ngưỡng `0.3167` trên Test đạt `2.47%` (gần như trùng khớp `2.55%` trên Validation).

---

### Slide 13 — Kết Luận & Bộ Câu Hỏi Phản Biện Thường Gặp (Q&A Cheat Sheet)
* **Câu hỏi 1: *"Tại sao điểm ROC-AUC không cao như mấy bài 0.96 trên mạng?"***
  * *Trả lời:* Nhiều bài trên mạng dùng Random K-Fold (lấy tương lai đoán quá khứ nên bị data leakage, ra thực tế sụp đổ). Nhóm chia đúng trục thời gian Out-of-Time và đã chứng minh bằng Kaggle Test thật: Public Score `0.901005` khớp sát với Local Val `0.9062`!
* **Câu hỏi 2: *"Vì sao dùng Deep Learning cho dữ liệu bảng thay vì chỉ dùng LightGBM?"***
  * *Trả lời:* Đề tài môn DS201 tập trung vào học sâu. Nhóm đã giải quyết 3 điểm yếu kinh điển của NN trên tabular data (OOV embedding chưa train, ngoại lai `z=1514`, và học vẹt ID) bằng `RankGauss`, `DCN-v2 Cross`, `Entity-Token ColDrop`, đạt hiệu năng cao vượt ngưỡng `0.90+` trên Kaggle và minh bạch hóa hoàn toàn bằng Game-Theoretic SHAP.
* **Câu hỏi 3: *"Target Encoding có bị rò rỉ nhãn của tập Validation/Test không?"***
  * *Trả lời:* Tuyệt đối không. Toàn bộ bảng Target Encoding dùng 5-Fold Out-of-Fold thuần túy bên trong `TrainSplit` (trước Ngày 130) với làm mượt Bayesian ($m=25.0$); tập Validation và Test chỉ tra cứu bảng đã khóa từ TrainSplit.

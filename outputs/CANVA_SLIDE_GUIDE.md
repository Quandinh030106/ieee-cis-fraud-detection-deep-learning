# 📊 DS201 Fraud Detection — Canva & PowerPoint Presentation Guide (16 Slides)

Toàn bộ **11 ảnh độ phân giải cao 300 DPI** (sử dụng font **`Segoe UI`** đồng bộ với PowerPoint) đã được dựng tại `outputs/presentation_assets/`.
File PowerPoint hoàn chỉnh **`outputs/DS201_Fraud_Detection_Slides.pptx`** đã được nâng cấp lên **16 slide tỷ lệ 16:9**, dùng cặp kiểu chữ **`Bahnschrift` (Tiêu đề / KPI) + `Segoe UI` (Nội dung)**, cỡ chữ lớn dễ đọc (`13.2–17 pt` cho thẻ nội dung, `25–38 pt` cho tiêu đề, `30–32 pt` cho thẻ KPI) và **bổ sung 4 slide chuyên biệt giải thích LÝ DO tại sao phải điều chỉnh dữ liệu** (Slide 4–7).

---

## 🎨 Hệ Thống Kiểu Chữ & Bảng Màu Chuẩn (Executive Fintech Theme)
* **Font trong PowerPoint (có sẵn trên Windows):**
  * **Tiêu đề Slide / Card Heading / Con số KPI:** `Bahnschrift` Bold (`25–38 pt` tiêu đề, `16–17 pt` thẻ)
  * **Nội dung Bullet / Phụ đề / Chú thích:** `Segoe UI` (`13.2–14.5 pt`, giãn dòng `1.22`, từ khóa chính in đậm)
* **Font đề xuất tương đương nếu thiết kế tay trên Canva:** `DIN Next / Oswald / Montserrat` (Tiêu đề) + `Inter / Be Vietnam Pro` (Nội dung)
* **Bảng màu:** Deep Navy `#0F172A` | Slate Light Canvas `#F8FAFC` | Royal Blue `#2563EB` | Emerald Teal `#0D9488` | Crimson `#E11D48` | Amber `#D97706` | Purple `#7C3AED`

---

## 📑 Chi Tiết 16 Slide (Nội Dung, Ảnh Đính Kèm & Lý Do Điều Chỉnh Dữ Liệu)

### Slide 1 — Trang Bìa (Dark Hero Cover)
* **Tiêu đề (`38 pt`):** *Leakage-Free Deep Tabular Learning & Game-Theoretic XAI for Fraud Detection*
* **4 KPI Banner (`32 pt`):** `0.9062` Val ROC-AUC | `0.901005` Kaggle Public LB | `0.5473` Val PR-AUC | `-60.9%` False Alerts Cut
* **Tác giả:** Đinh Phạm Anh Quân (MSSV: 24521425) — DS201 UIT, VNU-HCM

---

### Slide 2 — Bài Toán & Thách Thức Dữ Liệu
* **Ảnh:** `outputs/presentation_assets/01_problem_challenge_drift.png`
* **Bố cục:** Đồ thị bên trái + 1 thẻ tóm tắt chia tập dữ liệu bên dưới (`Train < Ngày 130 -> Val -> Test Ngày 213–396`); 3 thẻ phân tích bên phải (`27.5:1 Skew`, `434 Sparse Cols`, `Temporal Drift`).

---

### Slide 3 — Khám Phá Dữ Liệu Thống Kê Trước Khi Train (EDA)
* **Ảnh:** `outputs/presentation_assets/02_domain_data_discoveries.png`
* **Nội dung:** `49 Semantic Categoricals` (18 ID ngầm + bot `id_32 = 0.0` + múi giờ `id_14`), `FX Decimals` (`11.72%` vs `0.74%`), `C1 > C13` (`16.21%`), `UID Device Switch` (`9.33%`) & khung giờ tấn công `07:00 UTC` (`10.61%`).

---

### Slide 4 — [LÝ DO ĐIỀU CHỈNH DATA 1] Vì Sao Dữ Liệu Thô Gây Lỗi Cho Deep Learning?
* *(Sơ đồ 3 luồng: Bẫy dữ liệu thô $\to$ Lý do mạng Nơ-ron thất bại $\to$ Cách ta điều chỉnh)*
  1. **18 Cột ID lưu dạng số (`card1–5, addr1–2, id_13..32`):** *Tại sao lỗi?* Lớp tuyến tính tưởng `card1 = 18000` lớn gấp đôi `9000`. $\implies$ *Điều chỉnh:* Tách **49 biến phân loại** vào bảng **Entity Embedding**.
  2. **47.9% Cột thưa & Missing có nghĩa (`24.4%` Identity phủ `7.85%` fraud):** *Tại sao lỗi?* Xóa cột thiếu hoặc điền median *trước* scaling làm hỏng phân phối. $\implies$ *Điều chỉnh:* Giữ **8 cờ thiếu dữ liệu**, điền `0.0` **sau** `RankGauss`.
  3. **Trục thời gian 12 tháng (`TransactionDT`):** *Tại sao lỗi?* Random K-Fold làm rò rỉ dữ liệu tương lai. $\implies$ *Điều chỉnh:* Khóa chặt chia tại **Ngày 130**, toàn bộ scaler/PCA/OOF fit thuần trên TrainSplit.

---

### Slide 5 — [LÝ DO ĐIỀU CHỈNH DATA 2] Toàn Cảnh Quy Trình Điều Chỉnh & Tác Động Thực Nghiệm
* **Ảnh:** `outputs/presentation_assets/11_why_adjust_data_flow.png` *(Toàn khung rõ nét)*
* Đối chiếu trực diện 4 bước điều chỉnh dữ liệu lớn: *(1) 18 numeric IDs $\to$ Entity Embeddings (`+0.0447 ROC`)*; *(2) 339 V-cols & `z=1,514` $\to$ Log1p PCA + RankGauss*; *(3) 81.8% OOV Drift $\to$ 0% Family Parsers*; *(4) Stateless + 1.6M IDs $\to$ Causal Velocity + OOF TE + Pruning (`0.9044 ROC`)*.

---

### Slide 6 — [LÝ DO ĐIỀU CHỈNH DATA 3] Khắc Phục Sụp Đổ `81.8%` OOV & Bùng Nổ `z = 1,514`
* **Ảnh:** `outputs/presentation_assets/03_bugs_diagnosed_and_fixed.png`
* Giải thích rõ:
  * **Lỗi 1 (OOV Collapse):** Trình duyệt nâng cấp (`Chrome 63 -> 70`, `iOS 11 -> 12`) biến `81.8%` `id_31` ở Test thành `__UNSEEN__` chưa từng được train. $\implies$ Tách họ trình duyệt/OS (`0%` OOV) + lọc ngưỡng `min_freq >= 3/10`.
  * **Lỗi 2 (Ngoại lai PCA `z=1,514`):** 339 cột $V$ đa cộng tuyến + đuôi nặng làm nổ BatchNorm. $\implies$ `signed_log1p` V-PCA (75 chiều, $\ge 90\%$ phương sai) + `RankGauss` + `Post-Scaler` chặn `|z| <= 8.0`.

---

### Slide 7 — [LÝ DO ĐIỀU CHỈNH DATA 4] Tại Sao Cần Làm Giàu Hành Vi & Tỉa Bớt Embedding?
* *(Bố cục 2x2 gọn gàng, chữ `13.8 pt`)*
  1. **50 Đặc trưng Causal Streaming `[t-W, t)`:** Dòng đơn lẻ không thấy spam giao dịch dồn dập $\to$ cửa sổ quá khứ `1h/24h/7d` ($O(N \log N)$).
  2. **5-Fold TrainSplit OOF Target Encoding (`m=25`):** Gom xác suất rủi ro thực tế theo nhóm thực thể mà không học vẹt (`oof_te_card1_addr1` đạt `KS = 0.4235`).
  3. **Bất biến Domain (C-Ratios, FX, Clock):** `C2_logdiff_C14` (`KS = 0.4274`), số lẻ FX không bị trôi theo phiên bản phần mềm.
  4. **Tỉa 1.6M tham số ID ghép (`card1_addr1_cat`, `Pemail_cat`):** Chặn học vẹt ở epoch 2 (Train 0.99 vs Val 0.87) $\to$ giảm `60%` dung lượng (`4.26 MB`), vọt lên **`0.9044`** đơn mô hình.

---

### Slide 8 — Kiến Trúc Deep Learning: `RegularizedDCNTabularNN`
* **Ảnh:** `outputs/presentation_assets/04_architecture_dcn_resnet.png`
* Song song Low-Rank `DCN-v2 Cross` + `Pre-Norm SiLU ResNet`, kết hợp `Entity-Token Column Dropout (0.25)` + `EmbWD (0.02)`.

---

### Slide 9 — Bảng So Sánh Thực Nghiệm Đối Chứng (Ablation Study)
* **Ảnh:** `outputs/presentation_assets/05_model_progression_benchmark.png`
* 4 KPI Card (`30 pt`): `0.8409` Logistic $\to$ `0.8875` Old VPCA NN $\to$ `0.9044` Anti-Mem DCN $\to$ **`0.9062`** Champion Blend (`PR-AUC 0.5473`).

---

### Slide 10 — Giá Trị Nghiệp Vụ Ngân Hàng (Confusion Matrix trên 147,635 Val)
* **Ảnh:** `outputs/presentation_assets/06_business_impact_confusion.png`
* **3 thẻ gọn:** Chặn thêm `+34.3%` gian lận (`2,421` TP / `2,503` Focal DCN), cắt **`-60.9%` báo động giả** (`3,462 -> 1,353` FP), nâng **Precision gần gấp đôi (`34.25% -> 64.15%`)**.

---

### Slide 11 — Giải Thích Toàn Cục Theo 9 Nhóm Đặc Trưng (XAI)
* **Ảnh:** `outputs/presentation_assets/07_xai_pillar_importance.png`
* Kiểm chứng hoán vị trên toàn bộ `147,635` dòng Val: `OOF Risk Profiles` (`35.2%`), `C-Count Ratios` (`34.0%`), `Clean V-PCA` (`15.6%`).

---

### Slide 12 — Game-Theoretic SHAP Global Summary & Beeswarm (`N=240`)
* **Ảnh:** `outputs/presentation_assets/08_xai_shap_global_summary.png`
* Xếp hạng Top-16 (`oof_te_card1_addr1`, `oof_te_card1_Pemail`, `C1_logdiff_C13`, `C2_logdiff_C14`) và chiều tác động đơn điệu tăng rủi ro khi giá trị tăng cao.

---

### Slide 13 — Giải Thích Cục Bộ 3 Giao Dịch Thực Tế (SHAP Waterfalls)
* **Ảnh:** `outputs/presentation_assets/09_xai_shap_waterfall_cases.png`
* Bắt đầu từ $\phi_0 = 4.60\%$: **Case 1** (`ID 3522630`, `97.8%`), **Case 2** (`ID 3431896`, `78.5%`) và **Case 3** hợp lệ (`ID 3429912`, `1.3%`).

---

### Slide 14 — Kiểm Chứng Độc Lập Trên Kaggle Leaderboard (`506,691` Test Rows)
* **Ảnh:** `outputs/presentation_assets/10_kaggle_generalization_card.png`
* Public LB **`0.901005`** (`+0.0193`), Private LB **`0.874829`** (`+0.0141`, cách ~1 năm), tỷ lệ cảnh báo Test `2.47%` khớp sát `2.55%` trên Val.

---

### Slide 15 — Tổng Kết & Tài Nguyên Tái Lập (Reproducibility)
* Tổng hợp 4 đóng góp chính: Điều chỉnh Data có nguyên lý $\to$ DCN-ResNet chống học vẹt $\to$ XAI 3 tầng minh bạch $\to$ Mã nguồn, 11 đồ họa & báo cáo LaTeX công khai.

---

### Slide 16 — Bộ Câu Hỏi Phản Biện Thường Gặp (Committee Q&A Prep)
1. **Q1:** Tại sao `0.906` thay vì `0.96+` như một số notebook trên Kaggle? $\to$ Do notebook `0.96` dùng Random K-Fold gây rò rỉ tương lai; chia thời gian thực tế cho độ khớp 1:1 giữa Local Val (`0.9062`) và Kaggle Public (`0.901005`).
2. **Q2:** Vì sao chọn Deep Learning thay vì chỉ chạy LightGBM? $\to$ Mục tiêu môn học DS201 và nhóm đã giải quyết triệt để 3 điểm yếu của NN (OOV `81.8%`, `z=1,514` qua `RankGauss`, và học vẹt ID qua `ColDrop 0.25`).
3. **Q3:** Target Encoding có rò rỉ nhãn của Val/Test không? $\to$ Không; tính 5-Fold OOF thuần trong `TrainSplit` (`< Ngày 130`, `m=25.0`), tập Val/Test chỉ tra cứu bảng đã khóa.

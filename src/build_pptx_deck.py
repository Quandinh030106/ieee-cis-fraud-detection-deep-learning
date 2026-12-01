import json
from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import OUTPUTS_DIR

ASSETS_DIR = OUTPUTS_DIR / "presentation_assets"
PPTX_OUT = OUTPUTS_DIR / "DS201_Fraud_Detection_Slides.pptx"

# Cohesive Executive Color Palette
C_NAVY = RGBColor(15, 23, 42)       # #0F172A
C_DARK_BLUE = RGBColor(30, 58, 138) # #1E3A8A
C_BLUE = RGBColor(37, 99, 235)      # #2563EB
C_TEAL = RGBColor(13, 148, 136)     # #0D9488
C_GREEN = RGBColor(5, 150, 105)     # #059669
C_CORAL = RGBColor(225, 29, 72)     # #E11D48
C_AMBER = RGBColor(217, 119, 6)     # #D97706
C_PURPLE = RGBColor(124, 58, 237)   # #7C3AED
C_SLATE = RGBColor(51, 65, 85)      # #334155
C_MUTED = RGBColor(100, 116, 139)   # #64748B
C_BG = RGBColor(248, 250, 252)      # #F8FAFC
C_WHITE = RGBColor(255, 255, 255)
C_BORDER = RGBColor(203, 213, 225)  # #CBD5E1


def _set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, tag, title, page_num):
    # Subtle light background
    _set_bg(slide, C_BG)

    # Top thin accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_BLUE
    bar.line.fill.background()

    # Tag pill
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(0.24), Inches(2.6), Inches(0.32))
    pill.fill.solid()
    pill.fill.fore_color.rgb = RGBColor(219, 234, 254)
    pill.line.fill.background()
    tf_p = pill.text_frame
    tf_p.margin_left = tf_p.margin_right = Inches(0.1)
    tf_p.margin_top = tf_p.margin_bottom = Inches(0.02)
    p = tf_p.paragraphs[0]
    p.text = tag.upper()
    p.alignment = PP_ALIGN.CENTER
    p.font.size = Pt(10)
    p.font.bold = True
    p.font.color.rgb = C_DARK_BLUE

    # Title
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.60), Inches(11.8), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = 0
    p_t = tf.paragraphs[0]
    p_t.text = title
    p_t.font.size = Pt(24)
    p_t.font.bold = True
    p_t.font.color.rgb = C_NAVY

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(10.0), Inches(0.28))
    p_f = ft.text_frame.paragraphs[0]
    p_f.text = "DS201 - Deep Learning in Data Science (UIT, VNU-HCM)  |  IEEE-CIS Fraud Detection"
    p_f.font.size = Pt(9.5)
    p_f.font.color.rgb = C_MUTED

    pg = slide.shapes.add_textbox(Inches(12.0), Inches(7.12), Inches(0.8), Inches(0.28))
    p_pg = pg.text_frame.paragraphs[0]
    p_pg.text = f"{page_num} / 13"
    p_pg.alignment = PP_ALIGN.RIGHT
    p_pg.font.size = Pt(9.5)
    p_pg.font.bold = True
    p_pg.font.color.rgb = C_MUTED


def _add_card(slide, x, y, w, h, accent_color, heading, bullets, heading_size=13, body_size=10.5):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.fill.solid()
    card.fill.fore_color.rgb = C_WHITE
    card.line.color.rgb = C_BORDER
    card.line.width = Pt(1.0)

    # Left accent stripe inside card
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + 0.08), Inches(0.08), Inches(h - 0.16))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent_color
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.22), Inches(y + 0.12), Inches(w - 0.34), Inches(h - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.size = Pt(heading_size)
    p0.font.bold = True
    p0.font.color.rgb = accent_color
    p0.space_after = Pt(5)

    for b_txt in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b_txt}"
        p.font.size = Pt(body_size)
        p.font.color.rgb = C_SLATE
        p.space_after = Pt(4)


def _add_kpi_box(slide, x, y, w, h, value, label, sublabel, color):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = C_WHITE
    box.line.color.rgb = color
    box.line.width = Pt(1.5)

    tb = slide.shapes.add_textbox(Inches(x + 0.1), Inches(y + 0.12), Inches(w - 0.2), Inches(h - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_top = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    p1.text = value
    p1.alignment = PP_ALIGN.CENTER
    p1.font.size = Pt(24)
    p1.font.bold = True
    p1.font.color.rgb = color

    p2 = tf.add_paragraph()
    p2.text = label
    p2.alignment = PP_ALIGN.CENTER
    p2.font.size = Pt(10.5)
    p2.font.bold = True
    p2.font.color.rgb = C_NAVY
    p2.space_before = Pt(3)

    p3 = tf.add_paragraph()
    p3.text = sublabel
    p3.alignment = PP_ALIGN.CENTER
    p3.font.size = Pt(9)
    p3.font.color.rgb = C_MUTED


def _add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def build_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # -------------------------------------------------------------------------
    # SLIDE 1: TITLE SLIDE (DARK HERO THEME)
    # -------------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, C_NAVY)

    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.25), Inches(1.2), Inches(0.08))
    accent.fill.solid()
    accent.fill.fore_color.rgb = C_TEAL
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.6), Inches(2.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p_kicker = tf.paragraphs[0]
    p_kicker.text = "DS201 — DEEP LEARNING IN DATA SCIENCE  |  UIT, VNU-HCM"
    p_kicker.font.size = Pt(13)
    p_kicker.font.bold = True
    p_kicker.font.color.rgb = RGBColor(45, 212, 191)
    p_kicker.space_after = Pt(12)

    p_title = tf.add_paragraph()
    p_title.text = "Leakage-Free Deep Tabular Learning &\nGame-Theoretic XAI for E-Commerce Fraud Detection"
    p_title.font.size = Pt(34)
    p_title.font.bold = True
    p_title.font.color.rgb = C_WHITE
    p_title.space_after = Pt(14)

    p_sub = tf.add_paragraph()
    p_sub.text = "Empirical Reverse-Engineering, Causal Streaming Velocity, Anti-Memorization DCN-ResNet & SHAP Attribution on IEEE-CIS (1.097M Transactions)"
    p_sub.font.size = Pt(15)
    p_sub.font.color.rgb = RGBColor(203, 213, 225)

    # 4 Hero KPI Cards
    kpis = [
        ("0.9062", "Out-of-Time Val ROC-AUC", "+0.0653 vs Baseline LR", RGBColor(56, 189, 248)),
        ("0.901005", "Kaggle Public Test LB", "+0.0193 over initial DL", RGBColor(52, 211, 153)),
        ("0.5473", "Validation PR-AUC", "+163.8% over Baseline", RGBColor(167, 139, 250)),
        ("-60.9%", "False Alarms Reduced", "3,462 -> 1,353 FP cases", RGBColor(251, 113, 133)),
    ]
    for i, (val, lbl, sub, col) in enumerate(kpis):
        x = 0.8 + i * 3.0
        box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.5), Inches(2.75), Inches(1.45))
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(30, 41, 59)
        box.line.color.rgb = col
        box.line.width = Pt(1.5)
        t_k = s1.shapes.add_textbox(Inches(x + 0.12), Inches(4.62), Inches(2.5), Inches(1.2))
        tf_k = t_k.text_frame
        tf_k.word_wrap = True
        pk1 = tf_k.paragraphs[0]
        pk1.text = val
        pk1.alignment = PP_ALIGN.CENTER
        pk1.font.size = Pt(24)
        pk1.font.bold = True
        pk1.font.color.rgb = col
        pk2 = tf_k.add_paragraph()
        pk2.text = lbl
        pk2.alignment = PP_ALIGN.CENTER
        pk2.font.size = Pt(11)
        pk2.font.bold = True
        pk2.font.color.rgb = C_WHITE
        pk3 = tf_k.add_paragraph()
        pk3.text = sub
        pk3.alignment = PP_ALIGN.CENTER
        pk3.font.size = Pt(9.5)
        pk3.font.color.rgb = RGBColor(148, 163, 184)

    auth = s1.shapes.add_textbox(Inches(0.8), Inches(6.45), Inches(11.6), Inches(0.5))
    pa = auth.text_frame.paragraphs[0]
    pa.text = "Author: Dinh Pham Anh Quan (MSSV: 24521425)  |  Faculty of Information Science and Engineering  |  github.com/Quandinh030106/ieee-cis-fraud-detection-deep-learning"
    pa.font.size = Pt(11)
    pa.font.color.rgb = RGBColor(148, 163, 184)
    _add_notes(s1, "Welcome to our DS201 final project presentation. We tackle financial fraud detection on the IEEE-CIS benchmark (1.097M transactions total) using strict chronological anti-leakage deep tabular learning, pushing Validation ROC-AUC to 0.9062 and verified Kaggle Public LB to 0.901005.")

    # -------------------------------------------------------------------------
    # SLIDE 2: PROBLEM STATEMENT & CONCEPT DRIFT
    # -------------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "01 | Problem & Data Topology", "High-Dimensional Financial Fraud: Extreme Imbalance & Temporal Drift", 2)
    s2.shapes.add_picture(str(ASSETS_DIR / "01_problem_challenge_drift.png"), Inches(0.55), Inches(1.25), width=Inches(8.5))
    _add_card(s2, 9.25, 1.25, 3.55, 1.8, C_CORAL, "Extreme Class Skew (27.5:1)", [
        "Only 3.50% (20,663 / 590,540) are fraudulent.",
        "Standard accuracy is meaningless; PR-AUC & ROC-AUC are vital."
    ])
    _add_card(s2, 9.25, 3.20, 3.55, 1.85, C_BLUE, "434 Heterogeneous Features", [
        "Left join of Transaction (394 cols) + Identity (41 cols, 24.4% coverage).",
        "47.9% of features suffer >70% structural missingness."
    ])
    _add_card(s2, 9.25, 5.20, 3.55, 1.75, C_AMBER, "Strict Chronological Split", [
        "Random K-Fold leaks future fraud rings into past training.",
        "Split strictly at Day 130 (442k Train / 147k Val) -> Test at Day 213-396."
    ])
    _add_notes(s2, "Explain why Random K-Fold creates fake 0.95+ AUC that fails in production, and why our strict Day-130 temporal split matches real-world deployment.")

    # -------------------------------------------------------------------------
    # SLIDE 3: EMPIRICAL DATA DISCOVERIES
    # -------------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "02 | Exploratory Data Mining", "Empirical Signals Reverse-Engineered From Raw IEEE-CIS Data", 3)
    s3.shapes.add_picture(str(ASSETS_DIR / "02_domain_data_discoveries.png"), Inches(0.55), Inches(1.22), width=Inches(8.6))
    _add_card(s3, 9.35, 1.22, 3.45, 1.75, C_BLUE, "49 Semantic Categoricals", [
        "18 IDs (card1-5, addr1-2, id_13..32) are stored as ints/floats.",
        "Also exposed id_14 UTC offsets & id_32=0.0 headless bots."
    ])
    _add_card(s3, 9.35, 3.12, 3.45, 1.85, C_CORAL, "Micro-Signals & C-Ratios", [
        ">2 decimal TransactionAmt (FX) jumps to 11.72% vs 0.74% (.95/.99).",
        "C1 > C13 triggers 16.21% fraud (KS > 0.42)."
    ])
    _add_card(s3, 9.35, 5.12, 3.45, 1.82, C_TEAL, "Behavioral Switch & Clock", [
        "UID device switch -> 9.33% fraud (3.06x baseline).",
        "Peak attack window 07:00 UTC hits 10.61% vs 2.29% at 13:00 UTC."
    ])
    _add_notes(s3, "Highlight how statistical audit uncovered domain meanings before fitting models: 18 disguised categoricals, FX decimals, device switching, and 07:00 UTC attack windows.")

    # -------------------------------------------------------------------------
    # SLIDE 4: TWO SILENT FAILURES FIXED
    # -------------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "03 | Root-Cause Audit", "Diagnosing & Fixing Two Silent Pipeline Failures Before Enrichment", 4)
    s4.shapes.add_picture(str(ASSETS_DIR / "03_bugs_diagnosed_and_fixed.png"), Inches(0.55), Inches(1.25), width=Inches(12.2))
    _add_card(s4, 0.55, 5.20, 5.95, 1.75, C_CORAL, "Problem Solved #1: Temporal OOV Collapse (81.8% Blind Test Rows)", [
        "Chrome 63->70 & iOS 11->12 made 81.8% of id_31 & 53.4% of id_13 unseen in Test.",
        "Because Train had 0 __UNSEEN__ rows, embeddings hit untrained random Xavier vectors!",
        "Fix: Zero-OOV family/brand parsers + numeric ID copies + min_freq filtering so __UNSEEN__ trains cleanly."
    ], body_size=9.8)
    _add_card(s4, 6.75, 5.20, 6.05, 1.75, C_BLUE, "Problem Solved #2: z = 1,514 Gradient Explosions in Naive PCA", [
        "Mixing $641k V-sums with small counts without log1p drove Test |z| to 1,514.4.",
        "Severe BatchNorm variance explosion & Val covariate drift (+0.85 mean shift).",
        "Fix: TrainSplit-only signed_log1p V-PCA (90% var) + non-NaN RankGauss + Post-Scaler (capped |z| <= 8.0)."
    ], body_size=9.8)
    _add_notes(s4, "These two root-cause fixes explain why standard neural networks often lose badly to GBDTs on IEEE-CIS: untrained OOV embeddings and explosive continuous tails.")

    # -------------------------------------------------------------------------
    # SLIDE 5: FEATURE ENRICHMENT SUITE
    # -------------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "04 | Zero-Leakage Feature Enrichment", "Engineering 64 Categoricals + 317 Bounded Numerics (Strict Chronology)", 5)
    _add_card(s5, 0.55, 1.35, 5.95, 2.7, C_CORAL, "Pillar 1: 50 Causal Streaming Features (O(N log N))", [
        "Strictly trailing [t - W, t) windows (1h, 24h, 7d) sorted by (TransactionDT, TransactionID).",
        "Entities: UID (card1+addr1+D1n), card1_addr1, card1, card1_Pemail, uid_amt & device fingerprint.",
        "Captures burst counts, time-since-last-tx (log1p dt_prev), amt ratios, and entity switches."
    ], body_size=10.5)
    _add_card(s5, 6.75, 1.35, 6.05, 2.7, C_BLUE, "Pillar 2: 5-Fold TrainSplit OOF TE & Entity Profiles", [
        "Stratified 5-fold OOF Bayesian smoothed target encoding (m=25.0) fit ONLY inside TrainSplit.",
        "oof_te_card1_addr1 achieves standalone Val KS = 0.4235 & AUC = 0.7644.",
        "TrainSplit smoothed group mean/std amt_zscore & logratio per ProductCD/card1/email."
    ], body_size=10.5)
    _add_card(s5, 0.55, 4.25, 5.95, 2.65, C_TEAL, "Pillar 3: Clean Signed-Log1p V-PCA + Top-20 Raw V", [
        "Decomposed 339 collinear V-cols into 15 null-mask clusters -> 75 orthogonal components (>=90% var).",
        "Preserved Top-20 TrainSplit KS raw V signals (V258 KS=0.462, V257, V265) + 8 block missing flags.",
        "Transformed via non-NaN RankGauss + Post-StandardScaler (Train max|mean| = 0.031, max|z| = 8.0)."
    ], body_size=10.5)
    _add_card(s5, 6.75, 4.25, 6.05, 2.65, C_PURPLE, "Pillar 4: Parsers, C/D Invariants & FX/Clock Cues", [
        "Browser/OS families & numeric versions + Screen resolution pixel area & aspect ratio.",
        "Explicit C-ratios (C2_logdiff_C14 KS=0.4274, C1_div_C13 KS=0.4195) & D-differences.",
        "FX decimal (>2 dec), .95/.99 safety flag, cyclical UTC & local hours, and D9 clock mismatch."
    ], body_size=10.5)
    _add_notes(s5, "Emphasize that every stateful encoder, PCA, RankGauss quantile map, and target encoding map is strictly fit on TrainSplit < Day 130, and streaming windows only look backward.")

    # -------------------------------------------------------------------------
    # SLIDE 6: ARCHITECTURE & ANTI-MEMORIZATION REGULARIZATION
    # -------------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "05 | Deep Tabular Architecture", "RegularizedDCNTabularNN: Cross-Interaction + Entity-Token Dropout", 6)
    s6.shapes.add_picture(str(ASSETS_DIR / "04_architecture_dcn_resnet.png"), Inches(0.45), Inches(1.25), width=Inches(12.4))
    _add_card(s6, 0.55, 5.60, 12.25, 1.35, C_PURPLE, "Why Anti-Memorization Regularization Unlocked > 0.904 Single-Model ROC-AUC", [
        "Naive Entity NNs memorized raw card1 IDs in 2 epochs (Train AUC 0.99 vs Val AUC 0.87). Pruning 1.6M redundant compound ID embeddings (already captured by OOF TE) + adding Entity-Token Column Dropout (0.25) + Decoupled Embedding Weight Decay (0.02) forced the network to learn true cross-feature interactions via DCN-v2 + Pre-Norm ResNet."
    ], body_size=10)
    _add_notes(s6, "Explain the dual DCN-v2 + Pre-Norm SiLU ResNet architecture and the crucial discovery that standard dropout on embedding coordinates fails unless you mask entire entity columns (ColDrop=0.25) and apply decoupled weight decay (0.02).")

    # -------------------------------------------------------------------------
    # SLIDE 7: EXPERIMENTAL ABLATION BENCHMARK
    # -------------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "06 | Controlled Ablation Study", "Cumulative Gains: Data Enrichment (+0.0052) + DCN-ResNet + Anti-Mem (+0.0187)", 7)
    s7.shapes.add_picture(str(ASSETS_DIR / "05_model_progression_benchmark.png"), Inches(0.55), Inches(1.22), width=Inches(12.2))

    # Compact Milestone KPI Strip at bottom
    _add_kpi_box(s7, 0.55, 5.55, 2.85, 1.35, "0.8409", "Logistic Baseline", "PR-AUC: 0.2075 | F1: 0.3479", C_AMBER)
    _add_kpi_box(s7, 3.68, 5.55, 2.85, 1.35, "0.8875", "Old Best (VPCA NN)", "PR-AUC: 0.4887 | F1: 0.4909", C_SLATE)
    _add_kpi_box(s7, 6.81, 5.55, 2.85, 1.35, "0.9044", "Single Anti-Mem DCN", "62 Cats | Only 4.26 MB", C_PURPLE)
    _add_kpi_box(s7, 9.95, 5.55, 2.85, 1.35, "0.9062", "Champion 4-DCN Blend", "PR-AUC: 0.5473 | F1: 0.5456", C_GREEN)
    _add_notes(s7, "Walk through the clean ablation ladder proving each contribution separately: data alone improves old NN, DCN-v2 surges PR-AUC to 0.5401, Anti-Mem pushes single model to 0.9044, and the 4-DCN ensemble achieves 0.9062 ROC-AUC / 0.5473 PR-AUC.")

    # -------------------------------------------------------------------------
    # SLIDE 8: BUSINESS IMPACT & CONFUSION MATRIX
    # -------------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "07 | Financial Risk Impact", "Operational Trade-Off on 147,635 Val Transactions: Double Precision, -61% Alerts", 8)
    s8.shapes.add_picture(str(ASSETS_DIR / "06_business_impact_confusion.png"), Inches(0.55), Inches(1.25), width=Inches(12.2))
    _add_card(s8, 0.55, 5.55, 4.0, 1.38, C_TEAL, "More Fraud Prevented (+34.3%)", [
        "Baseline caught 1,803 frauds vs Champion's 2,421 (or 2,503 w/ Focal DCN).",
        "Higher recall without loosening risk precision."
    ], body_size=9.5)
    _add_card(s8, 4.70, 5.55, 4.0, 1.38, C_CORAL, "False Alerts Cut by 60.9%", [
        "False alarms dropped from 3,462 (LR) and 2,220 (VPCA NN) to just 1,353.",
        "Massive savings in manual ops review & customer friction."
    ], body_size=9.5)
    _add_card(s8, 8.85, 5.55, 3.95, 1.38, C_BLUE, "Precision Doubled (34% -> 64%)", [
        "Precision jumped 34.25% -> 51.75% -> 64.15% (@ opt threshold 0.3167).",
        "Near 2 out of 3 fraud alerts are genuine hits!"
    ], body_size=9.5)
    _add_notes(s8, "Translate AUC metrics into bank operations language: cutting false alarms by nearly 61% while catching 618 more fraud cases.")

    # -------------------------------------------------------------------------
    # SLIDE 9: XAI DOMAIN PILLAR PERMUTATION IMPORTANCE
    # -------------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "08 | Explainable AI (Global Audit)", "Domain-Pillar Sensitivity Across All 147,635 Out-of-Time Validation Rows", 9)
    s9.shapes.add_picture(str(ASSETS_DIR / "07_xai_pillar_importance.png"), Inches(0.55), Inches(1.22), width=Inches(12.2))
    _add_card(s9, 0.55, 5.55, 12.25, 1.35, C_BLUE, "Fidelity Proof: Engineered Data Pillars Dominate Real Predictive Power", [
        "Permuting OOF Risk & Entity Profiles (-0.2071 PR-AUC, -0.0718 ROC-AUC) and C-Count Ratios & Velocity (-0.2002 PR-AUC, -0.0496 ROC-AUC) causes the steepest performance drops, followed by Clean Log1p V-PCA (-0.0916 PR-AUC), Structural Missingness (-0.0241 PR-AUC), and OOV-Free Hardware Parsers (-0.0185 PR-AUC)."
    ], body_size=10)
    _add_notes(s9, "This full-validation permutation sensitivity audit directly proves that the 4-model Deep Ensemble relies genuinely on our engineered domain pillars rather than spurious artifacts.")

    # -------------------------------------------------------------------------
    # SLIDE 10: XAI GLOBAL SHAP BEESWARM
    # -------------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, "09 | Game-Theoretic SHAP Summary", "Antithetic Monte-Carlo Shapley Attribution on 4-Model Ensemble (N=240 Stratified)", 10)
    s10.shapes.add_picture(str(ASSETS_DIR / "08_xai_shap_global_summary.png"), Inches(0.45), Inches(1.22), width=Inches(12.4))
    _add_notes(s10, "Explain the dual SHAP summary: on the left, mean |SHAP| ranks exact individual feature contributions; on the right, red vs blue beeswarm points show clear monotonic risk directionality (e.g. high oof_te_card1_addr1 and C2_logdiff_C14 push fraud probability strongly upward).")

    # -------------------------------------------------------------------------
    # SLIDE 11: XAI LOCAL WATERFALL CASE STUDIES
    # -------------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    _add_header(s11, "10 | Local Case Explanations", "SHAP Waterfalls: Auditing Specific Fraud Captures & Safe Transactions", 11)
    s11.shapes.add_picture(str(ASSETS_DIR / "09_xai_shap_waterfall_cases.png"), Inches(0.35), Inches(1.22), width=Inches(12.6))
    _add_card(s11, 0.55, 5.82, 12.25, 1.15, C_TEAL, "Why Banking Compliance Accepts Deep Learning With SHAP Waterfalls", [
        "Every alert begins at the empirical base risk E[f(X)] (~5.5%) and cleanly decomposes exact probability contributions from each signal (satisfies Shapley efficiency additivity) so human fraud analysts immediately verify why a transaction was flagged or cleared."
    ], body_size=9.8)
    _add_notes(s11, "Walk through the 3 real validation transactions side by side: how Case 1 & Case 2 combine entity risk, FX decimals, and velocity ratios to cross the fraud threshold, while Case 3 safely lowers probability far below 1%.")

    # -------------------------------------------------------------------------
    # SLIDE 12: INDEPENDENT KAGGLE VERIFICATION
    # -------------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    _add_header(s12, "11 | Independent Competition Benchmark", "Kaggle Leaderboard Verification Across 506,691 Unseen Test Transactions", 12)
    s12.shapes.add_picture(str(ASSETS_DIR / "10_kaggle_generalization_card.png"), Inches(0.55), Inches(1.25), width=Inches(8.55))
    _add_card(s12, 9.25, 1.25, 3.55, 1.75, C_GREEN, "Public LB: 0.901005 (+0.0193)", [
        "Local Val gain (+0.0187) transferred 1:1 to Kaggle Public LB (+0.0193).",
        "Crosses 0.90+ purely with PyTorch NNs."
    ])
    _add_card(s12, 9.25, 3.15, 3.55, 1.85, C_BLUE, "Private LB: 0.874829 (+0.0141)", [
        "Covers far-future months (Days 250-396, nearly 1 year post-Day 1).",
        "Proves OOV parsers & RankGauss resist long-term drift."
    ])
    _add_card(s12, 9.25, 5.15, 3.55, 1.75, C_SLATE, "Zero-Leakage Guarantee", [
        "Predicted positive ratio (>0.3167): 2.47% on Test vs 2.55% on Val.",
        "No transductive future peeking or threshold shakeup."
    ])
    _add_notes(s12, "Emphasize that Kaggle's hidden test leaderboard confirms our local validation gains are real, reproducible, and resilient even 1 year forward on the Private leaderboard.")

    # -------------------------------------------------------------------------
    # SLIDE 13: CONCLUSION & REPRODUCIBILITY
    # -------------------------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    _add_header(s13, "12 | Conclusion & Contributions", "Summary of Technical Breakthroughs & Reproducible Repository", 13)
    _add_card(s13, 0.55, 1.35, 6.0, 2.65, C_BLUE, "1. Rigorous Data-Centric Engineering", [
        "Reverse-engineered 49 semantic categoricals, FX decimals, clock mismatches, and 15 null-pattern V-clusters.",
        "Diagnosed & eliminated 81.8% OOV collapse and z=1,514 PCA explosions.",
        "Built 50 zero-leakage causal streaming & 5-fold OOF features."
    ], body_size=10.5)
    _add_card(s13, 6.75, 1.35, 6.0, 2.65, C_PURPLE, "2. Deep Learning Tabular Innovation", [
        "RegularizedDCNTabularNN unites DCN-v2 feature crosses with Pre-Norm SiLU ResNet.",
        "Entity-Token Column Dropout (0.25) & decoupled EmbWD (0.02) crushed rare-ID overfitting.",
        "Surged Val ROC-AUC to 0.9062 (Kaggle Public 0.901005) & PR-AUC to 0.5473."
    ], body_size=10.5)
    _add_card(s13, 0.55, 4.20, 6.0, 2.65, C_TEAL, "3. Transparent Explainable AI (XAI)", [
        "Verified pillar importance across all 147,635 Val rows + Embedding Integrated Gradients across 379 features.",
        "Delivered true Antithetic Monte-Carlo SHAP Beeswarm & local transaction waterfalls for compliance audit."
    ], body_size=10.5)
    _add_card(s13, 6.75, 4.20, 6.0, 2.65, C_GREEN, "4. Complete Reproducibility & Artifacts", [
        "Full PyTorch & Parquet codebase, 10 high-res visual assets, IEEE LaTeX manuscript (report/main.tex), and submissions.",
        "GitHub: github.com/Quandinh030106/ieee-cis-fraud-detection-deep-learning",
        "Thank you for listening! Ready for Committee Q&A."
    ], body_size=10.5)
    _add_notes(s13, "Summarize the 4 core pillars: data-centric engineering, anti-memorization DCN-ResNet, transparent SHAP XAI, and independent Kaggle verification. Open for Q&A.")

    prs.save(PPTX_OUT)
    print(f"[SUCCESS] Generated 13-slide 16:9 PowerPoint presentation at: {PPTX_OUT}")


if __name__ == "__main__":
    build_deck()

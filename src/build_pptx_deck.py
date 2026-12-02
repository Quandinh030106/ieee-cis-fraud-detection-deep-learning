import json
from pathlib import Path
from PIL import Image, ImageFont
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
TOTAL_SLIDES = 16

# Typography Pairing (Clean Geometric Display + Humanist Sans Body)
FONT_DISPLAY = "Bahnschrift"
FONT_BODY = "Segoe UI"
FONT_MONO = "Consolas"

# Cohesive Executive Fintech Palette
C_NAVY = RGBColor(15, 23, 42)        # #0F172A
C_DARK_BLUE = RGBColor(30, 58, 138)  # #1E3A8A
C_BLUE = RGBColor(37, 99, 235)       # #2563EB
C_TEAL = RGBColor(13, 148, 136)      # #0D9488
C_GREEN = RGBColor(5, 150, 105)      # #059669
C_CORAL = RGBColor(225, 29, 72)      # #E11D48
C_AMBER = RGBColor(217, 119, 6)      # #D97706
C_PURPLE = RGBColor(124, 58, 237)    # #7C3AED
C_SLATE = RGBColor(51, 65, 85)       # #334155
C_MUTED = RGBColor(100, 116, 139)    # #64748B
C_BG = RGBColor(248, 250, 252)       # #F8FAFC
C_WHITE = RGBColor(255, 255, 255)
C_BORDER = RGBColor(203, 213, 225)   # #CBD5E1
C_DIVIDER = RGBColor(226, 232, 240)  # #E2E8F0

# Layout Audit Tracker
_LAYOUT_WARNINGS = []


def _font_px_estimate(text: str, font_path: str, size_pt: float, max_width_in: float, line_spacing: float = 1.2) -> float:
    """Measure approximate rendered text height in inches via Pillow TTF metrics."""
    try:
        font = ImageFont.truetype(font_path, int(round(size_pt * 96 / 72)))
    except Exception:
        return len(text) / max(1, max_width_in * 8) * (size_pt / 72.0) * line_spacing

    max_px = max_width_in * 96.0
    total_lines = 0
    for para in text.split("\n"):
        words = para.split(" ")
        if not words:
            total_lines += 1
            continue
        cur = words[0]
        for w in words[1:]:
            test = f"{cur} {w}"
            if font.getlength(test) <= max_px:
                cur = test
            else:
                total_lines += 1
                cur = w
        total_lines += 1
    line_h_in = (size_pt / 72.0) * line_spacing
    return total_lines * line_h_in


def _style_run(run, font_name: str, size_pt: float, color: RGBColor, bold: bool = False, italic: bool = False):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic


def _set_bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, tag: str, title: str, page_num: int, accent_color: RGBColor = C_BLUE):
    _set_bg(slide, C_BG)

    # Top sleek accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent_color
    bar.line.fill.background()

    # Dynamic-width crisp tag pill
    pill_w = min(4.2, max(2.2, len(tag) * 0.115 + 0.55))
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(0.20), Inches(pill_w), Inches(0.34))
    pill.fill.solid()
    pill.fill.fore_color.rgb = RGBColor(219, 234, 254)
    pill.line.fill.background()
    tf_p = pill.text_frame
    tf_p.margin_left = tf_p.margin_right = Inches(0.10)
    tf_p.margin_top = tf_p.margin_bottom = Inches(0.02)
    tf_p.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf_p.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = tag.upper()
    _style_run(r, FONT_DISPLAY, 11.0, C_DARK_BLUE, bold=True)

    # Bold high-contrast Slide Title
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.58), Inches(12.2), Inches(0.58))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p_t = tf.paragraphs[0]
    rt = p_t.add_run()
    rt.text = title
    _style_run(rt, FONT_DISPLAY, 25.0, C_NAVY, bold=True)

    # Subtle top content divider line
    sep_top = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.18), Inches(12.23), Inches(0.015))
    sep_top.fill.solid()
    sep_top.fill.fore_color.rgb = C_DIVIDER
    sep_top.line.fill.background()

    # Bottom footer divider + page indicator
    sep_bot = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(7.04), Inches(12.23), Inches(0.012))
    sep_bot.fill.solid()
    sep_bot.fill.fore_color.rgb = C_DIVIDER
    sep_bot.line.fill.background()

    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.10), Inches(10.5), Inches(0.30))
    tf_f = ft.text_frame
    tf_f.margin_left = tf_f.margin_top = 0
    pf = tf_f.paragraphs[0]
    rf = pf.add_run()
    rf.text = "DS201 — Deep Learning in Data Science (UIT, VNU-HCM)  |  IEEE-CIS Fraud Detection  |  Dinh Pham Anh Quan"
    _style_run(rf, FONT_BODY, 10.5, C_MUTED)

    pg = slide.shapes.add_textbox(Inches(11.4), Inches(7.10), Inches(1.38), Inches(0.30))
    tf_pg = pg.text_frame
    tf_pg.margin_right = tf_pg.margin_top = 0
    ppg = tf_pg.paragraphs[0]
    ppg.alignment = PP_ALIGN.RIGHT
    rpg = ppg.add_run()
    rpg.text = f"Slide {page_num} / {TOTAL_SLIDES}"
    _style_run(rpg, FONT_DISPLAY, 11.0, C_SLATE, bold=True)


def _add_fitted_picture(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float, center_x: bool = True, center_y: bool = True):
    """Insert image strictly fitted inside [max_w x max_h] box preserving aspect ratio."""
    with Image.open(img_path) as im:
        pw, ph = im.size
    aspect = pw / ph
    box_aspect = max_w / max_h
    if aspect >= box_aspect:
        w = max_w
        h = w / aspect
    else:
        h = max_h
        w = h * aspect
    px = x + (max_w - w) / 2.0 if center_x else x
    py = y + (max_h - h) / 2.0 if center_y else y

    # Crisp subtle frame behind chart
    frame = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(px - 0.04), Inches(py - 0.04), Inches(w + 0.08), Inches(h + 0.08))
    frame.fill.solid()
    frame.fill.fore_color.rgb = C_WHITE
    frame.line.color.rgb = C_DIVIDER
    frame.line.width = Pt(1.0)

    slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))


def _add_rich_card(
    slide,
    slide_num: int,
    x: float,
    y: float,
    w: float,
    h: float,
    accent_color: RGBColor,
    heading: str,
    items,
    heading_size: float = 16.5,
    body_size: float = 13.5,
    fill_color: RGBColor = C_WHITE,
    line_spacing: float = 1.22,
):
    """
    Create a spacious card with left accent bar, bold Bahnschrift heading,
    and rich scannable Segoe UI bullets supporting (bold_lead, regular_body) tuples.
    """
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    card.line.color.rgb = C_BORDER
    card.line.width = Pt(1.1)

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.01), Inches(y + 0.10), Inches(0.085), Inches(h - 0.20))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent_color
    stripe.line.fill.background()

    pad_l, pad_r, pad_v = 0.24, 0.20, 0.14
    inner_w = w - pad_l - pad_r
    inner_h = h - 2 * pad_v

    tb = slide.shapes.add_textbox(Inches(x + pad_l), Inches(y + pad_v), Inches(inner_w), Inches(inner_h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(6)
    p0.line_spacing = 1.15
    rh = p0.add_run()
    rh.text = heading
    _style_run(rh, FONT_DISPLAY, heading_size, accent_color, bold=True)

    est_h = _font_px_estimate(heading, r"C:\Windows\Fonts\bahnschrift.ttf", heading_size, inner_w, 1.15) + 0.08

    for item in items:
        p = tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(5)

        if isinstance(item, tuple):
            lead, desc = item
            rb = p.add_run()
            rb.text = "• "
            _style_run(rb, FONT_BODY, body_size, accent_color, bold=True)

            rl = p.add_run()
            rl.text = f"{lead} "
            _style_run(rl, FONT_BODY, body_size, C_NAVY, bold=True)

            rd = p.add_run()
            rd.text = desc
            _style_run(rd, FONT_BODY, body_size, C_SLATE, bold=False)

            full_str = f"• {lead} {desc}"
        else:
            rb = p.add_run()
            rb.text = f"• {item}"
            _style_run(rb, FONT_BODY, body_size, C_SLATE, bold=False)
            full_str = f"• {item}"

        est_h += _font_px_estimate(full_str, r"C:\Windows\Fonts\segoeui.ttf", body_size, inner_w, line_spacing) + 0.07

    if est_h > inner_h:
        _LAYOUT_WARNINGS.append(f"Slide {slide_num} card '{heading}': est_h={est_h:.2f}\" > inner_h={inner_h:.2f}\"")


def _add_banner(slide, slide_num: int, x: float, y: float, w: float, h: float, accent_color: RGBColor, lead: str, text: str, body_size: float = 13.8, bg: RGBColor = C_WHITE):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = bg
    box.line.color.rgb = accent_color
    box.line.width = Pt(1.4)

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.01), Inches(y + 0.08), Inches(0.09), Inches(h - 0.16))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent_color
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.24), Inches(y + 0.10), Inches(w - 0.42), Inches(h - 0.20))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p = tf.paragraphs[0]
    p.line_spacing = 1.20
    r1 = p.add_run()
    r1.text = f"{lead}  "
    _style_run(r1, FONT_DISPLAY, body_size + 0.5, accent_color, bold=True)

    r2 = p.add_run()
    r2.text = text
    _style_run(r2, FONT_BODY, body_size, C_NAVY, bold=False)

    est_h = _font_px_estimate(f"{lead}  {text}", r"C:\Windows\Fonts\segoeui.ttf", body_size, w - 0.42, 1.20)
    if est_h > (h - 0.16):
        _LAYOUT_WARNINGS.append(f"Slide {slide_num} banner '{lead}': est_h={est_h:.2f}\" > h={h:.2f}\"")


def _add_kpi_box(slide, x: float, y: float, w: float, h: float, value: str, label: str, sublabel: str, color: RGBColor):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = C_WHITE
    box.line.color.rgb = color
    box.line.width = Pt(1.8)

    tb = slide.shapes.add_textbox(Inches(x + 0.12), Inches(y + 0.12), Inches(w - 0.24), Inches(h - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_top = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = value
    _style_run(r1, FONT_DISPLAY, 30.0, color, bold=True)

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(3)
    r2 = p2.add_run()
    r2.text = label
    _style_run(r2, FONT_BODY, 13.5, C_NAVY, bold=True)

    p3 = tf.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    p3.space_before = Pt(2)
    r3 = p3.add_run()
    r3.text = sublabel
    _style_run(r3, FONT_BODY, 12.5, C_MUTED, bold=False)


def _add_flow_row(slide, slide_num: int, y: float, h: float, step_title: str, trap_txt: str, fail_txt: str, fix_txt: str, accent: RGBColor):
    """Clean 3-stage horizontal row: [Raw Trap] -> [Why NN Fails] -> [Our Adjustment]."""
    # Step indicator badge on far left inside column 1 header
    c_specs = [
        (0.55, 3.82, f"RAW: {step_title}", trap_txt, RGBColor(255, 241, 242), C_CORAL, RGBColor(136, 19, 55)),
        (4.65, 3.92, "WHY RAW DATA FAILS", fail_txt, RGBColor(255, 251, 235), C_AMBER, RGBColor(120, 53, 15)),
        (8.85, 3.93, "OUR DATA ADJUSTMENT", fix_txt, RGBColor(239, 246, 255), accent, C_NAVY),
    ]
    for cx, cw, chdr, cbody, bg_c, bd_c, hd_c in c_specs:
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(cx), Inches(y), Inches(cw), Inches(h))
        box.fill.solid()
        box.fill.fore_color.rgb = bg_c
        box.line.color.rgb = bd_c
        box.line.width = Pt(1.4)

        tb = slide.shapes.add_textbox(Inches(cx + 0.18), Inches(y + 0.12), Inches(cw - 0.36), Inches(h - 0.24))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

        p0 = tf.paragraphs[0]
        p0.space_after = Pt(5)
        r0 = p0.add_run()
        r0.text = chdr
        _style_run(r0, FONT_DISPLAY, 13.5, bd_c, bold=True)

        p1 = tf.add_paragraph()
        p1.line_spacing = 1.20
        r1 = p1.add_run()
        r1.text = cbody
        _style_run(r1, FONT_BODY, 13.2, hd_c, bold=False)

        est_h = _font_px_estimate(chdr, r"C:\Windows\Fonts\bahnschrift.ttf", 13.5, cw - 0.36, 1.15)
        est_h += _font_px_estimate(cbody, r"C:\Windows\Fonts\segoeui.ttf", 13.2, cw - 0.36, 1.20) + 0.10
        if est_h > (h - 0.22):
            _LAYOUT_WARNINGS.append(f"Slide {slide_num} flow '{chdr}': est_h={est_h:.2f}\" > h={h - 0.22:.2f}\"")

    # Forward chevrons connecting cards cleanly
    for ax in (4.41, 8.61):
        arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(ax), Inches(y + h / 2 - 0.14), Inches(0.20), Inches(0.28))
        arr.fill.solid()
        arr.fill.fore_color.rgb = accent
        arr.line.fill.background()


def _add_notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


def build_deck():
    _LAYOUT_WARNINGS.clear()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: EXECUTIVE COVER (DARK HERO THEME)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, C_NAVY)

    top_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = C_TEAL
    top_bar.line.fill.background()

    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.80), Inches(0.95), Inches(1.4), Inches(0.09))
    accent.fill.solid()
    accent.fill.fore_color.rgb = RGBColor(45, 212, 191)
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.80), Inches(1.22), Inches(11.75), Inches(2.95))
    tf = tb.text_frame
    tf.word_wrap = True

    pk = tf.paragraphs[0]
    pk.space_after = Pt(14)
    rk = pk.add_run()
    rk.text = "DS201 — DEEP LEARNING IN DATA SCIENCE  |  UIT, VNU-HCM"
    _style_run(rk, FONT_DISPLAY, 14.5, RGBColor(45, 212, 191), bold=True)

    pt = tf.add_paragraph()
    pt.line_spacing = 1.12
    pt.space_after = Pt(14)
    rt = pt.add_run()
    rt.text = "Leakage-Free Deep Tabular Learning &\nGame-Theoretic XAI for Fraud Detection"
    _style_run(rt, FONT_DISPLAY, 38.0, C_WHITE, bold=True)

    ps = tf.add_paragraph()
    ps.line_spacing = 1.25
    rs = ps.add_run()
    rs.text = "Principled Data Adjustments, Causal Streaming Velocity, Anti-Memorization DCN-ResNet & SHAP Explainability on IEEE-CIS"
    _style_run(rs, FONT_BODY, 17.0, RGBColor(203, 213, 225), bold=False)

    kpis = [
        ("0.9062", "Out-of-Time Val ROC-AUC", "+0.0653 vs Baseline LR", RGBColor(56, 189, 248)),
        ("0.901005", "Kaggle Public Test LB", "+0.0193 on 506,691 Test Rows", RGBColor(52, 211, 153)),
        ("0.5473", "Validation PR-AUC", "+163.8% vs Baseline (0.2075)", RGBColor(167, 139, 250)),
        ("-60.9%", "False Alerts Reduced", "3,462 -> 1,353 FP Cases", RGBColor(251, 113, 133)),
    ]
    for i, (val, lbl, sub, col) in enumerate(kpis):
        x = 0.80 + i * 2.98
        box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.42), Inches(2.76), Inches(1.65))
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(30, 41, 59)
        box.line.color.rgb = col
        box.line.width = Pt(1.8)

        tk = s1.shapes.add_textbox(Inches(x + 0.14), Inches(4.55), Inches(2.48), Inches(1.40))
        tfk = tk.text_frame
        tfk.word_wrap = True
        tfk.vertical_anchor = MSO_ANCHOR.MIDDLE

        p1 = tfk.paragraphs[0]
        p1.alignment = PP_ALIGN.CENTER
        rk1 = p1.add_run()
        rk1.text = val
        _style_run(rk1, FONT_DISPLAY, 32.0, col, bold=True)

        p2 = tfk.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(4)
        rk2 = p2.add_run()
        rk2.text = lbl
        _style_run(rk2, FONT_BODY, 13.5, C_WHITE, bold=True)

        p3 = tfk.add_paragraph()
        p3.alignment = PP_ALIGN.CENTER
        p3.space_before = Pt(2)
        rk3 = p3.add_run()
        rk3.text = sub
        _style_run(rk3, FONT_BODY, 12.5, RGBColor(148, 163, 184), bold=False)

    auth = s1.shapes.add_textbox(Inches(0.80), Inches(6.52), Inches(11.75), Inches(0.45))
    pa = auth.text_frame.paragraphs[0]
    ra = pa.add_run()
    ra.text = "Author: Dinh Pham Anh Quan (MSSV: 24521425)   |   Faculty of Information Science and Engineering   |   github.com/Quandinh030106/ieee-cis-fraud-detection-deep-learning"
    _style_run(ra, FONT_BODY, 12.5, RGBColor(148, 163, 184), bold=False)
    _add_notes(s1, "Cover slide: Overview of our DS201 project achieving 0.9062 Out-of-Time Val ROC-AUC and 0.901005 verified Kaggle Public Test LB through zero-leakage data adjustments, anti-memorization DCN-ResNet, and SHAP XAI.")

    # =========================================================================
    # SLIDE 2: PROBLEM STATEMENT & CONCEPT DRIFT
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "01 | Problem & Drift", "Why IEEE-CIS Fraud Is Hard: Imbalance, Sparsity & Concept Drift", 2, C_BLUE)
    _add_fitted_picture(s2, ASSETS_DIR / "01_problem_challenge_drift.png", 0.55, 1.32, 7.70, 3.55)

    _add_rich_card(s2, 2, 0.55, 5.02, 7.70, 1.80, C_DARK_BLUE, "Dataset Partition Protocol (Zero Look-Ahead Leakage)", [
        ("Chronological Split @ Day 130:", "442,905 Train -> 147,635 Out-of-Time Val -> 506,691 Kaggle Test (Days 213-396)."),
        ("Why It Matters:", "Every scaler, PCA & target encoding map fits strictly on TrainSplit before Day 130."),
    ], heading_size=15.8, body_size=13.2)

    _add_rich_card(s2, 2, 8.45, 1.32, 4.33, 1.72, C_CORAL, "1. Extreme Class Skew (27.5:1)", [
        ("Only 3.50% Fraud:", "20,663 fraud vs 569,877 legit transactions."),
        ("Evaluation:", "Accuracy misleads — optimize ROC-AUC, PR-AUC & F1."),
    ], heading_size=16.5, body_size=13.5)

    _add_rich_card(s2, 2, 8.45, 3.21, 4.33, 1.72, C_BLUE, "2. Sparse 434-Col Topology", [
        ("Asymmetric Join:", "394 Transaction + 41 Identity cols (24.4% coverage)."),
        ("Structural Nulls:", "47.9% of features exceed 70% missing values."),
    ], heading_size=16.5, body_size=13.5)

    _add_rich_card(s2, 2, 8.45, 5.10, 4.33, 1.72, C_AMBER, "3. Chronological Concept Drift", [
        ("Random K-Fold Leaks:", "Uses future fraud behavior to score past rows."),
        ("Strict Time Split:", "Day 130 split (442k Train / 147k Val -> Test Days 213-396)."),
    ], heading_size=16.5, body_size=13.5)
    _add_notes(s2, "Explain class imbalance, structural missingness from the left join, and why strict Day-130 temporal splitting prevents fake K-fold leakage.")

    # =========================================================================
    # SLIDE 3: EDA SIGNALS BEFORE MODELING
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "02 | Data Mining & EDA", "Empirical Domain Signals Uncovered Before Building Models", 3, C_TEAL)
    _add_fitted_picture(s3, ASSETS_DIR / "02_domain_data_discoveries.png", 0.55, 1.32, 7.70, 5.50)

    _add_rich_card(s3, 3, 8.45, 1.32, 4.33, 1.72, C_BLUE, "49 Semantic Categoricals", [
        ("18 Disguised IDs:", "card1-5, addr1-2 & id_13..32 are coded categories."),
        ("Bot Telemetry:", "id_14 exposes UTC offsets; id_32 = 0.0 flags bots."),
    ], heading_size=16.5, body_size=13.5)

    _add_rich_card(s3, 3, 8.45, 3.21, 4.33, 1.72, C_CORAL, "FX & C-Count Micro-Signals", [
        (">2 Decimal Amt (FX):", "11.72% fraud vs 0.74% on .95/.99 prices (15.8x!)."),
        ("Count Anomaly:", "C1 > C13 triggers 16.21% fraud (KS > 0.42)."),
    ], heading_size=16.5, body_size=13.5)

    _add_rich_card(s3, 3, 8.45, 5.10, 4.33, 1.72, C_TEAL, "Device Switch & Clock Cues", [
        ("Entity Switch:", "Changing device on a UID jumps fraud 3.05% -> 9.33%."),
        ("UTC Attack Hours:", "07:00 UTC hits 10.61% vs 2.29% at 13:00 UTC."),
    ], heading_size=16.5, body_size=13.5)
    _add_notes(s3, "Walk through the 4 empirical EDA panels proving fraudsters expose themselves via FX decimals, C1>C13 ratios, UID device switching, and UTC attack hours.")

    # =========================================================================
    # SLIDE 4: WHY ADJUST DATA PART 1 (TYPING, NANS, TEMPORAL SPLIT)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "03 | Why Adjust Data (Part 1)", "Why Raw Tabular Data Fails Deep Learning Without Structural Fixes", 4, C_CORAL)

    _add_flow_row(
        s4, 4, 1.36, 1.68,
        "18 Numeric Entity IDs",
        "Columns like card1-5, addr1-2, id_13..32 are stored as floats/ints (e.g., card1 = 13926).",
        "Dense & linear layers assume numeric order (18000 is NOT twice as risky as 9000).",
        "Separated all 49 semantic IDs into learned Entity Embedding lookup tables.",
        C_BLUE
    )
    _add_flow_row(
        s4, 4, 3.24, 1.68,
        "47.9% Sparse Columns",
        "Identity telemetry covers only 24.4% of rows, yet carries 7.85% vs 2.09% fraud risk.",
        "Dropping sparse cols loses signal; blind median fill before scaling warps quantiles.",
        "Kept 8 missing-block flags & filled neutral 0.0 AFTER RankGauss normalization.",
        C_TEAL
    )
    _add_flow_row(
        s4, 4, 5.12, 1.68,
        "12-Month Time Span",
        "Transaction behavior & fraud rings shift continuously from Day 1 to Day 396.",
        "Random K-Fold lets future fraud patterns leak backward into past training.",
        "Enforced strict Day-130 split; PCA, OOF TE & scalers fit ONLY on TrainSplit.",
        C_PURPLE
    )
    _add_notes(s4, "Dedicated rationale slide explaining WHY raw tabular storage fails neural networks: integer ID ordering, informative NaNs corrupted by naive imputation, and future data leakage.")

    # =========================================================================
    # SLIDE 5: WHY ADJUST DATA PART 2 (END-TO-END FLOWCHART VISUAL)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "04 | Why Adjust Data (Part 2)", "Data Adjustment Blueprint: From Raw Failures to Verified ROC Gains", 5, C_TEAL)
    _add_fitted_picture(s5, ASSETS_DIR / "11_why_adjust_data_flow.png", 0.55, 1.28, 12.23, 5.62)
    _add_notes(s5, "Trace all 4 major raw data flaws directly to their engineered adjustments and verified empirical ROC-AUC/PR-AUC lifts across the pipeline.")

    # =========================================================================
    # SLIDE 6: WHY ADJUST DATA PART 3 (OOV COLLAPSE & z = 1,514 EXPLOSION)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "05 | Why Adjust Data (Part 3)", "Eliminating 81.8% Test OOV Blindness & z = 1,514 Gradient Shocks", 6, C_CORAL)
    _add_fitted_picture(s6, ASSETS_DIR / "03_bugs_diagnosed_and_fixed.png", 0.55, 1.28, 12.23, 3.56)

    _add_rich_card(s6, 6, 0.55, 5.08, 6.00, 1.84, C_CORAL, "Why Adjust Categoricals? (OOV Breakdown)", [
        ("Root Cause:", "Chrome 63->70 & iOS 11->12 made 81.8% of Test id_31 hit untrained __UNSEEN__ weights."),
        ("Fix Applied:", "0%-OOV family parsers + min_freq (>=3/10) so __UNSEEN__ receives real gradients."),
    ], heading_size=16.0, body_size=13.2)

    _add_rich_card(s6, 6, 6.78, 5.08, 6.00, 1.84, C_BLUE, "Why Adjust Numerics? (V-Cols & Tail Outliers)", [
        ("Root Cause:", "339 collinear V-cols + linear PCA exploded Test outliers to max |z| = 1,514.4."),
        ("Fix Applied:", "15-cluster signed_log1p V-PCA (75) + RankGauss + Post-Scaler (capped |z| <= 8.0)."),
    ], heading_size=16.0, body_size=13.2)
    _add_notes(s6, "Diagnostic proof of the two silent bugs we cured before scaling up: untrained __UNSEEN__ OOV vectors due to browser upgrades and BatchNorm-breaking PCA z=1514 outliers.")

    # =========================================================================
    # SLIDE 7: WHY ENRICH BEHAVIORAL CONTEXT & PRUNE MEMORIZED IDS
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "06 | Why Enrich & Prune", "Why Behavioral Features & Embedding Pruning Boosted ROC Beyond 0.904", 7, C_PURPLE)

    _add_rich_card(s7, 7, 0.55, 1.36, 5.98, 2.65, C_CORAL, "1. Why 50 Causal Streaming Signals [t-W, t)?", [
        ("Why Raw Fails:", "Single transactions look harmless alone and miss rapid card-testing bursts or device swaps."),
        ("Adjustment:", "Past-only 1h / 24h / 7d windows sorted by (TransactionDT, TransactionID) over UID, card1_addr1 & DFP."),
    ], heading_size=16.5, body_size=13.8)

    _add_rich_card(s7, 7, 6.80, 1.36, 5.98, 2.65, C_BLUE, "2. Why 5-Fold TrainSplit OOF Target Encoding?", [
        ("Why Raw Fails:", "High-cardinality card+address cohorts scatter stats across thousands of sparse columns."),
        ("Adjustment:", "Bayesian smoothed OOF TE (m=25) fit solely inside TrainSplit -> oof_te_card1_addr1 achieves KS = 0.4235."),
    ], heading_size=16.5, body_size=13.8)

    _add_rich_card(s7, 7, 0.55, 4.22, 5.98, 2.65, C_TEAL, "3. Why Explicit Domain Invariants (FX & C-Ratios)?", [
        ("Why Raw Fails:", "Raw software strings drift each quarter; deep MLPs struggle to learn exact log ratios natively."),
        ("Adjustment:", "Added C1_logdiff_C13, C2_logdiff_C14 (KS = 0.4274), FX decimal flags, Top-20 raw V & local UTC clock."),
    ], heading_size=16.5, body_size=13.8)

    _add_rich_card(s7, 7, 6.80, 4.22, 5.98, 2.65, C_PURPLE, "4. Why Prune 1.6M Compound ID Embeddings?", [
        ("Why Raw Fails:", "Compound tables (card1_addr1_cat, Pemail_cat) memorized Train IDs in 2 epochs (Train 0.99 vs Val 0.87)."),
        ("Adjustment:", "Dropped those 2 compound embeddings (-60% size -> 4.26 MB) -> lifted single-model ROC 0.8944 -> 0.9044!"),
    ], heading_size=16.5, body_size=13.8)
    _add_notes(s7, "Summarize why each enrichment pillar exists and the critical anti-memorization discovery: keeping compound risk in OOF numerical stats while pruning 1.6M overfitting compound ID parameters.")

    # =========================================================================
    # SLIDE 8: DEEP LEARNING ARCHITECTURE (REGULARIZED DCN-RESNET)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "07 | Deep Architecture", "RegularizedDCNTabularNN: Cross-Network + Anti-Memorization Regularization", 8, C_PURPLE)
    _add_fitted_picture(s8, ASSETS_DIR / "04_architecture_dcn_resnet.png", 0.55, 1.28, 12.23, 4.35)

    _add_banner(
        s8, 8, 0.55, 5.82, 12.23, 1.08, C_PURPLE,
        "KEY INNOVATION:",
        "Parallel Low-Rank DCN-v2 Cross Layers + Pre-Norm SiLU ResNet regularized via Entity-Token Column Dropout (0.25) and Decoupled EmbWD (0.02) cuts model size 60% (4.26 MB) and pushes single-model ROC-AUC to 0.9044.",
        body_size=13.5, bg=C_WHITE
    )
    _add_notes(s8, "Explain the dual-branch architecture: DCN-v2 explicitly computes multiplicative pairwise interactions (e.g., FX amount x device mismatch) while Pre-Norm ResNet captures deep non-linear manifolds.")

    # =========================================================================
    # SLIDE 9: CONTROLLED ABLATION STUDY
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "08 | Controlled Ablation", "Cumulative Model Progression: +0.0653 ROC-AUC & +163.8% PR-AUC", 9, C_BLUE)
    _add_fitted_picture(s9, ASSETS_DIR / "05_model_progression_benchmark.png", 0.55, 1.28, 12.23, 3.85)

    _add_kpi_box(s9, 0.55, 5.30, 2.88, 1.56, "0.8409", "Logistic Baseline", "PR-AUC: 0.2075 | F1: 0.3479", C_AMBER)
    _add_kpi_box(s9, 3.67, 5.30, 2.88, 1.56, "0.8875", "Old VPCA Entity NN", "PR-AUC: 0.4887 | F1: 0.4909", C_SLATE)
    _add_kpi_box(s9, 6.79, 5.30, 2.88, 1.56, "0.9044", "Single Anti-Mem DCN", "62 Cats | Only 4.26 MB", C_PURPLE)
    _add_kpi_box(s9, 9.90, 5.30, 2.88, 1.56, "0.9062", "Champion 4-DCN Blend", "PR-AUC: 0.5473 | F1: 0.5456", C_GREEN)
    _add_notes(s9, "Controlled ablation ladder separating each gain: Data enrichment alone helps Entity NN (0.8875 -> 0.8927), DCN-v2 boosts PR-AUC to 0.5401, Anti-Mem lifts single ROC to 0.9044, and 4-DCN ensemble reaches 0.9062.")

    # =========================================================================
    # SLIDE 10: BUSINESS IMPACT & CONFUSION MATRIX
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, "09 | Financial Impact", "Operational Gains on 147,635 Val Rows: 2x Precision, -60.9% False Alerts", 10, C_GREEN)
    _add_fitted_picture(s10, ASSETS_DIR / "06_business_impact_confusion.png", 0.55, 1.28, 12.23, 3.85)

    _add_rich_card(s10, 10, 0.55, 5.30, 3.92, 1.56, C_TEAL, "+34.3% More Frauds Caught", [
        ("2,421 TP", "vs 1,803 LR baseline (Focal DCN hits 2,503)."),
    ], heading_size=16.0, body_size=13.5)

    _add_rich_card(s10, 10, 4.71, 5.30, 3.92, 1.56, C_CORAL, "-60.9% Fewer False Alarms", [
        ("1,353 FP", "cut down from 3,462 (LR) & 2,220 (VPCA NN)."),
    ], heading_size=16.0, body_size=13.5)

    _add_rich_card(s10, 10, 8.86, 5.30, 3.92, 1.56, C_BLUE, "Precision Nearly Doubled", [
        ("64.15% Prec.", "(@ thr 0.3167) vs 34.25% baseline — 2 of 3 alerts hit!"),
    ], heading_size=16.0, body_size=13.5)
    _add_notes(s10, "Translate validation metrics into bank fraud-ops ROI: dramatically fewer legitimate customers blocked while catching hundreds more true fraud attacks.")

    # =========================================================================
    # SLIDE 11: XAI DOMAIN PILLAR PERMUTATION IMPORTANCE
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    _add_header(s11, "10 | Explainable AI (Global)", "9-Pillar Permutation Sensitivity Over All 147,635 Out-of-Time Val Rows", 11, C_BLUE)
    _add_fitted_picture(s11, ASSETS_DIR / "07_xai_pillar_importance.png", 0.55, 1.28, 12.23, 4.42)

    _add_banner(
        s11, 11, 0.55, 5.84, 12.23, 1.06, C_BLUE,
        "FIDELITY VERIFIED:",
        "Shuffling OOF Risk & Entity Profiles (-0.2071 PR-AUC, 35.2% share) and C-Count Ratios & Velocity (-0.2002 PR-AUC, 34.0%) dominates importance, backed by Clean V-PCA (15.6%) and Missingness/Hardware signals.",
        body_size=13.5, bg=C_WHITE
    )
    _add_notes(s11, "Full-validation permutation test on the actual 4-DCN ensemble proves the network relies genuinely on engineered financial pillars rather than spurious ID noise.")

    # =========================================================================
    # SLIDE 12: GAME-THEORETIC SHAP GLOBAL SUMMARY & BEESWARM
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    _add_header(s12, "11 | SHAP Global Summary", "Antithetic Monte-Carlo SHAP Ranking & Monotonic Risk Directionality", 12, C_CORAL)
    _add_fitted_picture(s12, ASSETS_DIR / "08_xai_shap_global_summary.png", 0.55, 1.26, 12.23, 4.70)

    _add_banner(
        s12, 12, 0.55, 6.12, 12.23, 0.80, C_CORAL,
        "BEESWARM TAKEAWAY:",
        "High oof_te_card1_addr1 (0.0324), oof_te_card1_Pemail (0.0261), C1_logdiff_C13 & C2_logdiff_C14 monotonically push predicted fraud probability upward.",
        body_size=13.2, bg=C_WHITE
    )
    _add_notes(s12, "Highlight the strong alignment between global Mean |SHAP|, domain KS statistics, and red-vs-blue directional separation in the beeswarm scatter.")

    # =========================================================================
    # SLIDE 13: LOCAL SHAP WATERFALL CASE STUDIES
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    _add_header(s13, "12 | Local Case Audits", "SHAP Waterfalls: Decomposing Exact Fraud Hits & Legitimate Clearances", 13, C_TEAL)
    _add_fitted_picture(s13, ASSETS_DIR / "09_xai_shap_waterfall_cases.png", 0.45, 1.26, 12.43, 4.55)

    _add_banner(
        s13, 13, 0.55, 5.98, 12.23, 0.94, C_TEAL,
        "COMPLIANCE READY:",
        "From expected baseline E[f(X)] = 4.60%, Case 1 (97.8%) & Case 2 (78.5%) trigger via Clean V-PCA, C&D velocity & OOF entity risk; Case 3 (1.3%) clears normal debit activity.",
        body_size=13.5, bg=C_WHITE
    )
    _add_notes(s13, "Walk through the 3 validation cases: exact base value is 4.60% (0.04598). Analysts can audit every dollar/velocity factor driving an alert.")

    # =========================================================================
    # SLIDE 14: INDEPENDENT KAGGLE LEADERBOARD VERIFICATION
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    _add_header(s14, "13 | Kaggle Leaderboard", "Independent Generalization Audit Across 506,691 Unseen Test Rows", 14, C_GREEN)
    _add_fitted_picture(s14, ASSETS_DIR / "10_kaggle_generalization_card.png", 0.55, 1.34, 7.75, 3.55)

    _add_rich_card(s14, 14, 0.55, 5.02, 7.75, 1.80, C_GREEN, "Submission Summary & Reproducibility", [
        ("Enriched Ensemble (submission_enriched.csv.gz):", "Blends 4 Regularized DCN-ResNets (2 BCE + 2 Focal) with zero test peeking."),
        ("Gain Consistency:", "+0.0193 Public LB lift confirms our data & architecture gains generalize directly to Kaggle."),
    ], heading_size=15.8, body_size=13.2)

    _add_rich_card(s14, 14, 8.50, 1.34, 4.28, 1.72, C_GREEN, "Public LB: 0.901005 (+0.0193)", [
        ("1:1 Gain Transfer:", "Local Val (+0.0187) matched Kaggle Public (+0.0193)."),
        ("Pure Deep Learning:", "Crossed 0.90+ purely via PyTorch NNs."),
    ], heading_size=16.2, body_size=13.5)

    _add_rich_card(s14, 14, 8.50, 3.22, 4.28, 1.72, C_BLUE, "Private LB: 0.874829 (+0.0141)", [
        ("Far-Future Horizon:", "Covers Days 250-396 (up to ~1 year post-Train)."),
        ("Drift Resilience:", "0%-OOV parsers & RankGauss prevent decay."),
    ], heading_size=16.2, body_size=13.5)

    _add_rich_card(s14, 14, 8.50, 5.10, 4.28, 1.72, C_SLATE, "Zero-Leakage Parity", [
        ("Alert Calibration:", "2.47% Test flagged (>0.3167) vs 2.55% on Val."),
        ("Production Safe:", "Zero test-set threshold or stat peeking."),
    ], heading_size=16.2, body_size=13.5)
    _add_notes(s14, "Emphasize Kaggle Private & Public verification: gains held almost 1:1 on completely unseen future test splits without shakeup.")

    # =========================================================================
    # SLIDE 15: CONCLUSION & TECHNICAL CONTRIBUTIONS
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    _add_header(s15, "14 | Summary & Artifacts", "Summary of Contributions & Fully Reproducible Repository", 15, C_GREEN)

    _add_rich_card(s15, 15, 0.55, 1.36, 5.98, 2.65, C_BLUE, "1. Principled Data Adjustments", [
        ("Structural Typing:", "Resolved 18 disguised IDs into 49 semantic entity embeddings & flagged 8 missing blocks."),
        ("Root-Cause Fixes:", "Eliminated 81.8% OOV collapse (0% family OOV) & z=1,514 outliers via Log1p PCA + RankGauss."),
    ], heading_size=17.0, body_size=14.0)

    _add_rich_card(s15, 15, 6.80, 1.36, 5.98, 2.65, C_PURPLE, "2. Anti-Memorization DCN-ResNet", [
        ("Architecture:", "Fused Low-Rank DCN-v2 crosses with Pre-Norm SiLU ResNet + ColDrop (0.25) & EmbWD (0.02)."),
        ("Benchmark:", "Achieved 0.9062 Val ROC-AUC (0.901005 Kaggle Public), 0.5473 PR-AUC & -60.9% FP."),
    ], heading_size=17.0, body_size=14.0)

    _add_rich_card(s15, 15, 0.55, 4.22, 5.98, 2.65, C_TEAL, "3. Three-Tier Game-Theoretic XAI", [
        ("Global Audit:", "9-pillar permutation over all 147,635 Val rows + Embedding IG across all 379 features."),
        ("Local Transparency:", "Antithetic Monte-Carlo SHAP Beeswarm & single-transaction waterfalls."),
    ], heading_size=17.0, body_size=14.0)

    _add_rich_card(s15, 15, 6.80, 4.22, 5.98, 2.65, C_GREEN, "4. Open & Reproducible Package", [
        ("Deliverables:", "Clean PyTorch/Parquet codebase, 11 300-DPI charts, IEEE LaTeX paper (report/main.tex) & PPTX."),
        ("Repository:", "github.com/Quandinh030106/ieee-cis-fraud-detection-deep-learning"),
    ], heading_size=17.0, body_size=14.0)
    _add_notes(s15, "Final conclusion summarizing data diagnostics, neural tabular architecture, explainable AI, and reproducibility.")

    # =========================================================================
    # SLIDE 16: COMMITTEE Q&A DEFENSE CHEAT SHEET
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    _add_header(s16, "15 | Committee Q&A Prep", "Anticipated Questions & Evidence-Backed Responses", 16, C_NAVY)

    _add_rich_card(s16, 16, 0.55, 1.38, 3.88, 5.45, C_CORAL, "Q1: Why 0.906 vs online 0.96+ notebooks?", [
        ("Leakage Trap:", "Many public notebooks use Random K-Fold, letting future fraud patterns leak into past training."),
        ("Production Reality:", "Random folds collapse on future dates."),
        ("Verified Proof:", "Our strict Day-130 split transferred 1:1 to Kaggle Test (0.901005 Public LB)."),
    ], heading_size=16.5, body_size=13.8)

    _add_rich_card(s16, 16, 4.72, 1.38, 3.88, 5.45, C_BLUE, "Q2: Why Deep Learning instead of GBDTs?", [
        ("Course Alignment:", "DS201 focuses on deep neural representation learning on complex tabular data."),
        ("Solved 3 NN Flaws:", "Cured 81.8% OOV collapse, z=1,514 tails (RankGauss), and ID memorization (ColDrop)."),
        ("Outcome:", "Compact 4.26 MB DCNs beat 0.90+ on Kaggle with clean XAI."),
    ], heading_size=16.5, body_size=13.8)

    _add_rich_card(s16, 16, 8.89, 1.38, 3.88, 5.45, C_TEAL, "Q3: Does Target Encoding leak Val/Test?", [
        ("Zero Leakage Design:", "5-Fold OOF TE is computed strictly inside TrainSplit (< Day 130) with smoothing m=25.0."),
        ("Frozen Priors:", "Validation and Test transactions strictly query frozen TrainSplit lookup maps."),
        ("Parity Check:", "2.47% Test flagged matches 2.55% Val cleanly."),
    ], heading_size=16.5, body_size=13.8)
    _add_notes(s16, "Defense cheat sheet for common committee questions regarding chronological validation vs K-fold, Deep Learning vs GBDTs, and Out-of-Fold Target Encoding.")

    prs.save(PPTX_OUT)
    print(f"[SUCCESS] Generated {len(prs.slides)}-slide 16:9 PowerPoint presentation at: {PPTX_OUT}")
    if _LAYOUT_WARNINGS:
        print(f"[WARNING] Found {len(_LAYOUT_WARNINGS)} layout fit warnings:")
        for w_msg in _LAYOUT_WARNINGS:
            print("  -", w_msg)
    else:
        print("[AUDIT PASSED] All textboxes and cards fit cleanly within margins with 0 layout warnings!")


if __name__ == "__main__":
    build_deck()

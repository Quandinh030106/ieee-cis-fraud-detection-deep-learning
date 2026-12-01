import re
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# -----------------------------------------------------------------------------
# 1. Text & Hardware Identity Parsers (Eliminate Temporal OOV Collapse)
# -----------------------------------------------------------------------------

FREE_EMAIL_PROVIDERS = {
    "gmail", "yahoo", "hotmail", "outlook", "live", "msn", "aol",
    "icloud", "me", "mac", "ymail", "rocketmail", "att", "sbcglobal",
    "comcast", "verizon", "cox", "charter", "bellsouth", "earthlink"
}
ANON_EMAIL_PROVIDERS = {
    "protonmail", "mail", "gmx", "anonymous", "yandex", "web", "aim"
}


def _parse_browser_series(s: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
    s_raw = s.fillna("Missing").astype(str)
    s_low = s_raw.str.lower().str.strip()

    family = np.where(s_low == "missing", "Missing",
             np.where(s_low.str.contains("chrome"), "chrome",
             np.where(s_low.str.contains("safari"), "safari",
             np.where(s_low.str.contains("firefox"), "firefox",
             np.where(s_low.str.contains("edge"), "edge",
             np.where(s_low.str.contains("ie ") | s_low.str.startswith("ie"), "ie",
             np.where(s_low.str.contains("samsung"), "samsung",
             np.where(s_low.str.contains("android"), "android_browser",
             np.where(s_low.str.contains("opera"), "opera", "other_browser")))))))))

    is_mobile = np.where(
        s_low == "missing", "Missing",
        np.where(s_low.str.contains("mobile|android|ios|ipad|iphone"), "mobile", "desktop")
    )

    # Extract numeric browser major.minor version if present (e.g. 'chrome 70.0' -> 70.0)
    ver_str = s_low.str.extract(r"(\d+(?:\.\d+)?)", expand=False)
    ver_num = pd.to_numeric(ver_str, errors="coerce").astype(np.float32)
    return (
        pd.Series(family, index=s.index),
        pd.Series(is_mobile, index=s.index),
        ver_num
    )


def _parse_os_series(s: pd.Series) -> Tuple[pd.Series, pd.Series]:
    s_low = s.fillna("Missing").astype(str).str.lower().str.strip()

    family = np.where(s_low == "missing", "Missing",
             np.where(s_low.str.contains("windows"), "windows",
             np.where(s_low.str.contains("ios"), "ios",
             np.where(s_low.str.contains("mac"), "mac",
             np.where(s_low.str.contains("android"), "android",
             np.where(s_low.str.contains("linux"), "linux", "other_os"))))))

    # Extract primary major version token e.g. 'Windows 10'->10, 'iOS 12.1.0'->12.1, 'Mac OS X 10_13_6'->10.13
    ver_clean = s_low.str.replace("_", ".", regex=False)
    ver_str = ver_clean.str.extract(r"(\d+(?:\.\d+)?)", expand=False)
    ver_num = pd.to_numeric(ver_str, errors="coerce").astype(np.float32)
    return pd.Series(family, index=s.index), ver_num


def _parse_device_series(s: pd.Series) -> Tuple[pd.Series, pd.Series]:
    s_low = s.fillna("Missing").astype(str).str.lower().str.strip()

    brand = np.where(s_low == "missing", "Missing",
            np.where(s_low.str.contains("windows|trident"), "windows",
            np.where(s_low.str.contains("ios|iphone|ipad"), "apple_ios",
            np.where(s_low.str.contains("macos"), "apple_mac",
            np.where(s_low.str.contains("sm-|samsung|gt-|sgh-"), "samsung",
            np.where(s_low.str.contains("moto|xt1"), "motorola",
            np.where(s_low.str.contains("lg-|vs\\d|ls\\d|ms\\d"), "lg",
            np.where(s_low.str.contains("huawei|ale-|pra-|cam-|ane-|fig-|ldn-|lya-|mar-"), "huawei",
            np.where(s_low.str.contains("rv:"), "firefox_rv",
            np.where(s_low.str.contains("pixel|nexus"), "google",
            np.where(s_low.str.contains("redmi|mi |xiaomi"), "xiaomi",
            np.where(s_low.str.contains("sony|e23|f31|g31|f83"), "sony",
            np.where(s_low.str.contains("htc"), "htc", "other_device")))))))))))))

    is_generic = np.where(
        s_low.isin(["windows", "ios device", "macos", "trident/7.0"]),
        1.0,
        0.0
    ).astype(np.float32)
    return pd.Series(brand, index=s.index), pd.Series(is_generic, index=s.index)


def _parse_resolution_series(s: pd.Series) -> pd.DataFrame:
    parts = s.fillna("").astype(str).str.split("x", n=1, expand=True)
    w = pd.to_numeric(parts[0], errors="coerce").astype(np.float32)
    if parts.shape[1] > 1:
        h = pd.to_numeric(parts[1], errors="coerce").astype(np.float32)
    else:
        h = pd.Series(np.nan, index=s.index, dtype=np.float32)

    valid = (w > 0) & (h > 0)
    w = w.where(valid, np.nan)
    h = h.where(valid, np.nan)
    pixels_log = np.log1p(w * h).astype(np.float32)
    aspect = (w / h).astype(np.float32)
    is_na = (~valid).astype(np.float32)

    return pd.DataFrame({
        "res_width": w,
        "res_height": h,
        "res_pixels_log": pixels_log,
        "res_aspect": aspect,
        "res_isna": is_na
    }, index=s.index)


def _parse_email_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cat_df, num_df) for email domain decomposition and cross-matching."""
    cat_out = pd.DataFrame(index=df.index)
    num_out = pd.DataFrame(index=df.index)

    for prefix, col in [("P_email", "P_emaildomain"), ("R_email", "R_emaildomain")]:
        s = df[col].fillna("Missing").astype(str).str.lower().str.strip()
        prov = s.str.split(".", n=1).str[0]
        tld = np.where(
            s == "missing", "Missing",
            np.where(s.str.contains(".", regex=False), s.str.split(".", n=1).str[1], "none")
        )
        cat_out[f"{prefix}_provider"] = prov
        cat_out[f"{prefix}_tld"] = tld
        num_out[f"{prefix}_isna"] = (df[col].isna()).astype(np.float32)

    p_prov = cat_out["P_email_provider"]
    num_out["P_is_free_mail"] = p_prov.isin(FREE_EMAIL_PROVIDERS).astype(np.float32)
    num_out["P_is_anon_mail"] = p_prov.isin(ANON_EMAIL_PROVIDERS).astype(np.float32)

    p_na = df["P_emaildomain"].isna()
    r_na = df["R_emaildomain"].isna()
    p_eq_r = (~p_na) & (~r_na) & (df["P_emaildomain"] == df["R_emaildomain"])
    match_status = np.where(
        p_na & r_na, "both_missing",
        np.where(r_na, "R_missing",
        np.where(p_na, "P_missing",
        np.where(p_eq_r, "exact_match", "mismatch")))
    )
    cat_out["email_match_status"] = match_status
    num_out["P_eq_R_email"] = p_eq_r.astype(np.float32)
    return cat_out, num_out


# -----------------------------------------------------------------------------
# 2. Row-Level Domain Signals (Clock, Cents/FX, Non-linear Ratios, Missingness)
# -----------------------------------------------------------------------------

def extract_row_level_features(
    df: pd.DataFrame,
    raw_trans_cols: List[str],
    raw_ident_cols: List[str],
    v_cols: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Extract pure row-level engineered categorical, continuous, and binary/cyclical features.
    Returns (cat_df, num_df, no_quantile_cols).
    """
    cat_df = pd.DataFrame(index=df.index)
    num_df = pd.DataFrame(index=df.index)
    no_quantile_cols: List[str] = []

    # A. Parsed hardware / browser / OS / screen resolution
    b_fam, b_mob, b_ver = _parse_browser_series(df["id_31"])
    os_fam, os_ver = _parse_os_series(df["id_30"])
    dev_brand, dev_gen = _parse_device_series(df["DeviceInfo"])
    res_df = _parse_resolution_series(df["id_33"])
    email_cat, email_num = _parse_email_columns(df)

    cat_df["browser_family"] = b_fam
    cat_df["browser_is_mobile"] = b_mob
    cat_df["os_family"] = os_fam
    cat_df["device_brand"] = dev_brand
    cat_df = pd.concat([cat_df, email_cat], axis=1)

    num_df["browser_ver_num"] = b_ver
    num_df["os_ver_num"] = os_ver
    num_df["device_is_generic"] = dev_gen
    num_df = pd.concat([num_df, res_df, email_num], axis=1)
    no_quantile_cols.extend(["device_is_generic", "res_isna", "P_email_isna", "R_email_isna",
                             "P_is_free_mail", "P_is_anon_mail", "P_eq_R_email"])

    # B. Composite entity categoricals
    c1_str = pd.to_numeric(df["card1"], errors="coerce").fillna(-1).astype(np.int64).astype(str)
    a1_str = pd.to_numeric(df["addr1"], errors="coerce").fillna(-1).astype(np.int64).astype(str)
    pe_str = df["P_emaildomain"].fillna("Missing").astype(str)
    prod_str = df["ProductCD"].fillna("Missing").astype(str)
    c6_str = df["card6"].fillna("Missing").astype(str)

    cat_df["card1_addr1_cat"] = c1_str + "_" + a1_str
    cat_df["card1_Pemail_cat"] = c1_str + "_" + pe_str
    cat_df["ProductCD_card6_cat"] = prod_str + "_" + c6_str
    cat_df["ProductCD_email_match_cat"] = prod_str + "_" + cat_df["email_match_status"].astype(str)

    # C. Numeric projections of OOV-prone numeric IDs & card codes
    numeric_id_copies = [
        "id_13", "id_14", "id_17", "id_18", "id_19", "id_20", "id_21", "id_25", "id_32",
        "card1", "card2", "card3", "card5", "addr1", "addr2"
    ]
    for col in numeric_id_copies:
        if col in df.columns:
            num_df[f"{col}_num"] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
    num_df["id_13_isna"] = df["id_13"].isna().astype(np.float32)
    num_df["id_14_isna"] = df["id_14"].isna().astype(np.float32)
    no_quantile_cols.extend(["id_13_isna", "id_14_isna"])

    # D. Temporal clock & local timezone features
    dt_sec = df["TransactionDT"].to_numpy(dtype=np.int64)
    hour_utc = ((dt_sec // 3600) % 24).astype(np.int32)
    dow_utc = ((dt_sec // 86400) % 7).astype(np.int32)
    dt_frac_day = ((dt_sec % 86400) / 86400.0).astype(np.float32)

    cat_df["tx_hour_cat"] = hour_utc.astype(str)
    cat_df["tx_dow_cat"] = dow_utc.astype(str)

    num_df["tx_hour_sin"] = np.sin(2.0 * np.pi * dt_frac_day).astype(np.float32)
    num_df["tx_hour_cos"] = np.cos(2.0 * np.pi * dt_frac_day).astype(np.float32)
    num_df["tx_dow_sin"] = np.sin(2.0 * np.pi * dow_utc / 7.0).astype(np.float32)
    num_df["tx_dow_cos"] = np.cos(2.0 * np.pi * dow_utc / 7.0).astype(np.float32)
    no_quantile_cols.extend(["tx_hour_sin", "tx_hour_cos", "tx_dow_sin", "tx_dow_cos"])

    # Client local hour via timezone offset id_14 (minutes)
    tz_min = pd.to_numeric(df["id_14"], errors="coerce")
    local_hr = ((hour_utc + tz_min / 60.0) % 24.0).astype(np.float32)
    num_df["local_hour"] = local_hr
    local_rad = np.where(local_hr.notna(), 2.0 * np.pi * local_hr / 24.0, 0.0)
    num_df["local_hour_sin"] = np.where(local_hr.notna(), np.sin(local_rad), 0.0).astype(np.float32)
    num_df["local_hour_cos"] = np.where(local_hr.notna(), np.cos(local_rad), 0.0).astype(np.float32)
    no_quantile_cols.extend(["local_hour_sin", "local_hour_cos"])

    # Circular mismatch between D9 fractional day and UTC server fractional day
    d9 = pd.to_numeric(df["D9"], errors="coerce").to_numpy(dtype=np.float32)
    raw_d9_diff = np.abs(d9 - dt_frac_day)
    d9_circ_diff = np.minimum(raw_d9_diff, 1.0 - raw_d9_diff)
    num_df["d9_vs_utc_diff"] = np.where(np.isnan(d9), np.nan, d9_circ_diff).astype(np.float32)

    # E. TransactionAmt FX decimal & cents micro-signals
    amt = df["TransactionAmt"].fillna(0.0).to_numpy(dtype=np.float64)
    cents_exact = amt - np.floor(amt)
    cents_milli = np.round(cents_exact * 1000.0).astype(np.int64)
    num_df["amt_cents"] = cents_exact.astype(np.float32)
    num_df["amt_is_fx_decimal"] = (cents_milli % 10 != 0).astype(np.float32)
    num_df["amt_is_whole_dollar"] = (cents_milli == 0).astype(np.float32)
    num_df["amt_is_95_99"] = np.isin(cents_milli, [950, 990]).astype(np.float32)
    no_quantile_cols.extend(["amt_is_fx_decimal", "amt_is_whole_dollar", "amt_is_95_99"])

    # F. Non-linear C-count ratios & log-differences (KS > 0.43!)
    c_cols = [f"C{i}" for i in range(1, 15)]
    c_mat = df[c_cols].clip(lower=0).fillna(0.0).to_numpy(dtype=np.float32)
    num_df["C_sum_log"] = np.log1p(c_mat.sum(axis=1)).astype(np.float32)
    num_df["C_zero_cnt"] = (c_mat == 0.0).sum(axis=1).astype(np.float32)

    c_pairs = [("C1", "C14"), ("C1", "C13"), ("C1", "C2"), ("C1", "C11"), ("C6", "C11"), ("C13", "C14"), ("C2", "C14")]
    for a, b in c_pairs:
        va = df[a].clip(lower=0).to_numpy(dtype=np.float32)
        vb = df[b].clip(lower=0).to_numpy(dtype=np.float32)
        num_df[f"{a}_div_{b}"] = (va / (vb + 1e-3)).astype(np.float32)
        num_df[f"{a}_logdiff_{b}"] = (np.log1p(va) - np.log1p(vb)).astype(np.float32)

    # G. Stationary D-column pairwise differences & spend velocity
    d_pairs = [("D1", "D2"), ("D4", "D15"), ("D10", "D15"), ("D1", "D10"), ("D1", "D15"), ("D3", "D5"), ("D4", "D10")]
    for a, b in d_pairs:
        num_df[f"{a}_minus_{b}"] = (df[a] - df[b]).to_numpy(dtype=np.float32)
    d1_pos = np.maximum(df["D1"].to_numpy(dtype=np.float32), 0.0)
    num_df["amt_per_D1"] = np.where(np.isnan(d1_pos), np.nan, (amt / (d1_pos + 1.0))).astype(np.float32)

    # H. M-column summary counts (KS = 0.275!)
    m_cols = [f"M{i}" for i in range(1, 10)]
    m_sub = df[m_cols]
    m_t = (m_sub == "T").sum(axis=1).to_numpy(dtype=np.float32)
    m_f = (m_sub == "F").sum(axis=1).to_numpy(dtype=np.float32)
    m_na = m_sub.isna().sum(axis=1).to_numpy(dtype=np.float32)
    num_df["M_true_cnt"] = m_t
    num_df["M_false_cnt"] = m_f
    num_df["M_na_cnt"] = m_na
    num_df["M_true_ratio"] = np.where((m_t + m_f) > 0, m_t / np.maximum(m_t + m_f, 1.0), np.nan).astype(np.float32)

    # I. Structural missingness topology flags
    trans_present = [c for c in raw_trans_cols if c in df.columns]
    ident_present = [c for c in raw_ident_cols if c in df.columns]
    v_present = [c for c in v_cols if c in df.columns]

    num_df["n_na_trans"] = df[trans_present].isna().sum(axis=1).to_numpy(dtype=np.float32)
    n_na_id = df[ident_present].isna().sum(axis=1).to_numpy(dtype=np.float32)
    num_df["n_na_ident"] = n_na_id
    num_df["has_ident"] = (n_na_id < len(ident_present)).astype(np.float32)
    num_df["n_na_v"] = df[v_present].isna().sum(axis=1).to_numpy(dtype=np.float32)
    no_quantile_cols.append("has_ident")

    sparse_flag_cols = [f"D{i}" for i in range(2, 16)] + ["dist1", "dist2", "id_01", "id_02", "id_05", "id_06"]
    for col in sparse_flag_cols:
        if col in df.columns:
            fname = f"{col}_isna"
            num_df[fname] = df[col].isna().astype(np.float32)
            no_quantile_cols.append(fname)

    return cat_df, num_df, no_quantile_cols


# -----------------------------------------------------------------------------
# 3. Causal Past-Only Streaming Velocity & Entity Switch Signals (Zero Leakage)
# -----------------------------------------------------------------------------

def _compute_group_velocity(
    dt: np.ndarray,
    amt: np.ndarray,
    group_series: pd.Series,
    prefix: str,
    orig_index: pd.Index,
    windows: Tuple[int, ...] = (3600, 86400, 604800),
    include_amt_ratios: bool = True,
    max_dt_clip: float = 2592000.0
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Strictly causal (trailing [t - W, t)) group velocity computation in O(N log N).
    Assumes input df/arrays are ALREADY ordered by (TransactionDT, TransactionID).
    """
    gcode, _ = pd.factorize(group_series, sort=False)
    n = len(dt)
    orig_pos = np.arange(n, dtype=np.int64)
    base = 100_000_000  # Exceeds max TransactionDT (~34.2M) cleanly
    key_time = gcode.astype(np.int64) * base + dt

    order = np.lexsort((orig_pos, dt, gcode))
    kt_s = key_time[order]
    gc_s = gcode[order]
    dt_s = dt[order]
    amt_s = amt[order]

    same_prev = np.zeros(n, dtype=bool)
    same_prev[1:] = (gc_s[1:] == gc_s[:-1])
    raw_dt_prev = np.where(same_prev, dt_s - np.roll(dt_s, 1), -1.0)

    # First tx indicator + capped log1p(dt_prev) with NaN on cold-start
    is_first_s = (~same_prev).astype(np.float32)
    dt_prev_log_s = np.where(same_prev, np.log1p(np.minimum(np.maximum(raw_dt_prev, 0.0), max_dt_clip)), np.nan).astype(np.float32)

    grp_starts = np.flatnonzero(np.concatenate(([True], gc_s[1:] != gc_s[:-1])))
    grp_id = np.repeat(np.arange(len(grp_starts)), np.diff(np.append(grp_starts, n)))
    grp_start_idx = grp_starts[grp_id]

    cum_amt = np.cumsum(np.insert(amt_s, 0, 0.0))

    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n)

    out = pd.DataFrame(index=orig_index)
    no_q: List[str] = []

    out[f"{prefix}_is_first_tx"] = is_first_s[inv_order]
    no_q.append(f"{prefix}_is_first_tx")
    out[f"{prefix}_dt_prev_log"] = dt_prev_log_s[inv_order]

    if include_amt_ratios:
        amt_diff_s = np.where(same_prev, amt_s - np.roll(amt_s, 1), np.nan).astype(np.float32)
        out[f"{prefix}_amt_diff_prev"] = amt_diff_s[inv_order]

    for w in windows:
        left_idx = np.maximum(np.searchsorted(kt_s, kt_s - w, side="left"), grp_start_idx)
        right_idx = np.arange(n)
        cnt_w = (right_idx - left_idx).astype(np.float32)
        out[f"{prefix}_cnt_{w}s"] = np.log1p(cnt_w)[inv_order]

        if include_amt_ratios:
            sum_w = cum_amt[right_idx] - cum_amt[left_idx]
            mean_w = np.where(cnt_w > 0, sum_w / np.maximum(cnt_w, 1.0), np.nan)
            ratio_w = np.where(cnt_w > 0, amt_s / (mean_w + 1.0), np.nan).astype(np.float32)
            out[f"{prefix}_amt_ratio_{w}s"] = ratio_w[inv_order]

    return out, no_q


def _compute_causal_mismatch(
    dt: np.ndarray,
    group_series: pd.Series,
    val_series: pd.Series,
    valid_mask: np.ndarray = None
) -> np.ndarray:
    """Detect if val_series changed compared to this entity's immediately preceding tx."""
    gcode, _ = pd.factorize(group_series, sort=False)
    vcode, _ = pd.factorize(val_series.fillna("__NA__").astype(str), sort=False)
    n = len(dt)
    order = np.lexsort((np.arange(n, dtype=np.int64), dt, gcode))

    gc_s = gcode[order]
    vc_s = vcode[order]
    same_g = np.zeros(n, dtype=bool)
    same_g[1:] = (gc_s[1:] == gc_s[:-1])
    changed_s = np.where(same_g, (vc_s != np.roll(vc_s, 1)).astype(np.float32), 0.0)

    out = np.empty(n, dtype=np.float32)
    out[order] = changed_s
    if valid_mask is not None:
        out[~valid_mask] = 0.0
    return out


def extract_causal_streaming_features(df_combined_sorted: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Compute 100% causal trailing behavioral features across chronological stream (Train -> Val -> Test).
    Expects df_combined_sorted to be sorted by (TransactionDT, TransactionID).
    """
    dt = df_combined_sorted["TransactionDT"].to_numpy(dtype=np.int64)
    amt = df_combined_sorted["TransactionAmt"].fillna(0.0).to_numpy(dtype=np.float64)
    idx = df_combined_sorted.index

    day = np.floor(dt / 86400.0)
    c1_str = pd.to_numeric(df_combined_sorted["card1"], errors="coerce").fillna(-1).astype(np.int64).astype(str)
    a1_str = pd.to_numeric(df_combined_sorted["addr1"], errors="coerce").fillna(-1).astype(np.int64).astype(str)
    d1_base = (day - df_combined_sorted["D1"].to_numpy(dtype=np.float64)).round()
    d1_valid = ~np.isnan(d1_base)
    d1_int = np.where(d1_valid, d1_base, -99999).astype(np.int64)
    d1_str = np.where(d1_valid, d1_int.astype(str), "NA")

    card1_addr1 = pd.Series(c1_str.to_numpy() + "_" + a1_str.to_numpy(), index=idx)
    pe_str = df_combined_sorted["P_emaildomain"].fillna("Missing").astype(str)
    card1_pemail = pd.Series(c1_str.to_numpy() + "_" + pe_str.to_numpy(), index=idx)
    uid = pd.Series(card1_addr1.to_numpy() + "_" + d1_str, index=idx)
    uid_amt = pd.Series(uid.to_numpy() + "_" + np.round(amt, 2).astype(str), index=idx)

    # Specific device fingerprint (requires device resolution or specific DeviceInfo + telemetry)
    dev_raw = df_combined_sorted["DeviceInfo"].fillna("M").astype(str)
    res_raw = df_combined_sorted["id_33"].fillna("M").astype(str)
    i19_raw = pd.to_numeric(df_combined_sorted["id_19"], errors="coerce").fillna(-1).astype(np.int64).astype(str)
    i20_raw = pd.to_numeric(df_combined_sorted["id_20"], errors="coerce").fillna(-1).astype(np.int64).astype(str)
    b_fam, _, _ = _parse_browser_series(df_combined_sorted["id_31"])

    has_specific_dfp = (
        df_combined_sorted["id_33"].notna()
        | (~dev_raw.isin(["M", "Windows", "MacOS", "iOS Device", "Trident/7.0"]))
        | (df_combined_sorted["id_19"].notna() & df_combined_sorted["id_20"].notna())
    ).to_numpy()
    dfp_series = pd.Series(
        np.where(
            has_specific_dfp,
            dev_raw + "|" + res_raw + "|" + i19_raw + "|" + i20_raw + "|" + b_fam.astype(str),
            "NO_SPECIFIC_DFP"
        ),
        index=idx
    )

    parts = []
    no_q_all: List[str] = []

    f_uid, nq1 = _compute_group_velocity(dt, amt, uid, "uid", idx, windows=(3600, 86400, 604800), include_amt_ratios=True)
    f_ca, nq2 = _compute_group_velocity(dt, amt, card1_addr1, "ca", idx, windows=(3600, 86400, 604800), include_amt_ratios=True)
    f_c1, nq3 = _compute_group_velocity(dt, amt, df_combined_sorted["card1"].fillna(-1), "c1", idx, windows=(3600, 86400, 604800), include_amt_ratios=True)
    f_c1pe, nq_pe = _compute_group_velocity(dt, amt, card1_pemail, "c1pe", idx, windows=(3600, 86400, 604800), include_amt_ratios=True)
    f_ua, nq4 = _compute_group_velocity(dt, amt, uid_amt, "uid_amt", idx, windows=(3600, 86400, 604800), include_amt_ratios=False)
    f_dfp, nq5 = _compute_group_velocity(dt, amt, dfp_series, "dfp", idx, windows=(3600, 86400, 604800), include_amt_ratios=False)

    # Mask NO_SPECIFIC_DFP velocity cleanly
    for col in f_dfp.columns:
        if col.endswith("_is_first_tx"):
            f_dfp.loc[~has_specific_dfp, col] = 1.0
        else:
            f_dfp.loc[~has_specific_dfp, col] = np.nan

    parts.extend([f_uid, f_ca, f_c1, f_c1pe, f_ua, f_dfp])
    no_q_all.extend(nq1 + nq2 + nq3 + nq_pe + nq4 + nq5)

    # Causal entity switch detectors
    sw_df = pd.DataFrame(index=idx)
    sw_df["uid_email_changed"] = _compute_causal_mismatch(dt, uid, df_combined_sorted["P_emaildomain"])
    sw_df["uid_device_changed"] = _compute_causal_mismatch(dt, uid, df_combined_sorted["DeviceInfo"])
    sw_df["ca_email_changed"] = _compute_causal_mismatch(dt, card1_addr1, df_combined_sorted["P_emaildomain"])
    sw_df["dfp_card_changed"] = _compute_causal_mismatch(dt, dfp_series, df_combined_sorted["card1"], valid_mask=has_specific_dfp)
    parts.append(sw_df)
    no_q_all.extend(list(sw_df.columns))

    res_df = pd.concat(parts, axis=1)
    return res_df, no_q_all


# -----------------------------------------------------------------------------
# 4. Strictly TrainSplit-Fitted Entity Frequency & Smoothed Amt Profiles
# -----------------------------------------------------------------------------

def fit_train_entity_profiles(train_split_df: pd.DataFrame) -> Dict[str, Any]:
    """Fit frequency tables and Bayesian-smoothed TransactionAmt stats strictly on TrainSplit."""
    amt = train_split_df["TransactionAmt"].fillna(0.0).to_numpy(dtype=np.float64)
    g_mean = float(np.mean(amt))
    g_std = float(np.std(amt))

    c1_str = pd.to_numeric(train_split_df["card1"], errors="coerce").fillna(-1).astype(np.int64).astype(str)
    a1_str = pd.to_numeric(train_split_df["addr1"], errors="coerce").fillna(-1).astype(np.int64).astype(str)
    pe_str = train_split_df["P_emaildomain"].fillna("Missing").astype(str)

    entity_keys = {
        "card1": c1_str,
        "card2": train_split_df["card2"].fillna(-1).astype(str),
        "addr1": a1_str,
        "P_emaildomain": pe_str,
        "R_emaildomain": train_split_df["R_emaildomain"].fillna("Missing").astype(str),
        "DeviceInfo": train_split_df["DeviceInfo"].fillna("Missing").astype(str),
        "card1_addr1": c1_str + "_" + a1_str,
        "card1_Pemail": c1_str + "_" + pe_str,
    }

    freq_maps = {}
    for name, s in entity_keys.items():
        vc = s.value_counts()
        freq_maps[name] = np.log1p(vc).to_dict()

    amt_stat_groups = {
        "ProductCD": train_split_df["ProductCD"].fillna("Missing").astype(str),
        "card1": c1_str,
        "card1_addr1": entity_keys["card1_addr1"],
        "P_emaildomain": pe_str,
        "card4": train_split_df["card4"].fillna("Missing").astype(str),
    }
    amt_maps = {}
    smooth = 10.0
    for name, s in amt_stat_groups.items():
        tmp = pd.DataFrame({"k": s, "amt": amt})
        agg = tmp.groupby("k")["amt"].agg(["count", "mean", "std"])
        s_mean = (agg["count"] * agg["mean"] + smooth * g_mean) / (agg["count"] + smooth)
        s_std = agg["std"].fillna(g_std).clip(lower=1.0)
        amt_maps[name] = {
            "mean": s_mean.to_dict(),
            "std": s_std.to_dict()
        }

    return {
        "global_mean": g_mean,
        "global_std": g_std,
        "freq_maps": freq_maps,
        "amt_maps": amt_maps
    }


def transform_train_entity_profiles(df: pd.DataFrame, profiles: Dict[str, Any]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    amt = df["TransactionAmt"].fillna(0.0).to_numpy(dtype=np.float64)
    g_mean = profiles["global_mean"]
    g_std = profiles["global_std"]

    c1_str = pd.to_numeric(df["card1"], errors="coerce").fillna(-1).astype(np.int64).astype(str)
    a1_str = pd.to_numeric(df["addr1"], errors="coerce").fillna(-1).astype(np.int64).astype(str)
    pe_str = df["P_emaildomain"].fillna("Missing").astype(str)

    entity_keys = {
        "card1": c1_str,
        "card2": df["card2"].fillna(-1).astype(str),
        "addr1": a1_str,
        "P_emaildomain": pe_str,
        "R_emaildomain": df["R_emaildomain"].fillna("Missing").astype(str),
        "DeviceInfo": df["DeviceInfo"].fillna("Missing").astype(str),
        "card1_addr1": c1_str + "_" + a1_str,
        "card1_Pemail": c1_str + "_" + pe_str,
    }
    for name, s in entity_keys.items():
        out[f"tr_freq_{name}"] = s.map(profiles["freq_maps"][name]).fillna(0.0).astype(np.float32)

    amt_keys = {
        "ProductCD": df["ProductCD"].fillna("Missing").astype(str),
        "card1": c1_str,
        "card1_addr1": entity_keys["card1_addr1"],
        "P_emaildomain": pe_str,
        "card4": df["card4"].fillna("Missing").astype(str),
    }
    for name, s in amt_keys.items():
        m = s.map(profiles["amt_maps"][name]["mean"]).fillna(g_mean).to_numpy(dtype=np.float64)
        sd = s.map(profiles["amt_maps"][name]["std"]).fillna(g_std).to_numpy(dtype=np.float64)
        out[f"amt_logratio_{name}"] = (np.log1p(np.maximum(amt, 0.0)) - np.log1p(np.maximum(m, 0.0))).astype(np.float32)
        out[f"amt_zscore_{name}"] = ((amt - m) / sd).astype(np.float32)

    return out


# -----------------------------------------------------------------------------
# 5. Leakage-Free Signed-Log1p V-Cluster PCA + Top-KS Raw V + Block Indicators
# -----------------------------------------------------------------------------

def fit_clean_v_pipeline(
    train_split_df: pd.DataFrame,
    v_cluster_config: Dict[str, Any],
    v_cols: List[str],
    top_k_raw_v: int = 20,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Strictly fit on TrainSplit:
    - Non-redundant V-cluster missingness pattern representatives
    - Signed-log1p median-imputed cluster-wise PCA covering >=90% variance (clamped 3..6 comps)
    - Top-K highest-KS raw V features from TrainSplit only
    """
    # 1. Rank V features by KS statistic strictly on TrainSplit (no Val leakage!)
    y_tr = train_split_df["isFraud"].to_numpy() == 1
    ks_scores = []
    for col in v_cols:
        if col not in train_split_df.columns:
            continue
        s0 = train_split_df.loc[~y_tr, col].dropna()
        s1 = train_split_df.loc[y_tr, col].dropna()
        if len(s0) > 10 and len(s1) > 10:
            stat, _ = ks_2samp(s0, s1)
            ks_scores.append((col, float(stat)))
    ks_scores.sort(key=lambda x: x[1], reverse=True)
    top_raw_v = [col for col, _ in ks_scores[:top_k_raw_v]]

    # 2. Fit signed_log1p cluster PCA strictly on TrainSplit
    cluster_models = {}
    unique_na_sigs = {}
    na_flag_representatives = []  # (flag_name, feature_to_check_isna)

    for c_idx in range(1, 16):
        cname = f"cluster_{c_idx}"
        feats = [f for f in v_cluster_config[cname]["features"] if f in train_split_df.columns]
        raw_arr = train_split_df[feats].to_numpy(dtype=np.float64)
        log_arr = np.sign(raw_arr) * np.log1p(np.abs(raw_arr))

        meds = np.nanmedian(log_arr, axis=0)
        meds = np.where(np.isnan(meds), 0.0, meds)
        filled_arr = np.where(np.isnan(log_arr), meds, log_arr)

        scaler = StandardScaler().fit(filled_arr)
        scaled = scaler.transform(filled_arr)

        n_max = min(len(feats), 8)
        pca_full = PCA(n_components=n_max, random_state=seed).fit(scaled)
        cumvar = np.cumsum(pca_full.explained_variance_ratio_)
        k90 = int(np.searchsorted(cumvar, 0.90) + 1)
        k = min(len(feats), max(3, min(6, k90)))

        pca = PCA(n_components=k, random_state=seed).fit(scaled)

        cluster_models[cname] = {
            "features": feats,
            "medians": meds,
            "scaler": scaler,
            "pca": pca,
            "k": k
        }

        # Deduplicate near-identical null masks across clusters on TrainSplit
        na_col = train_split_df[feats[0]].isna().to_numpy(dtype=np.int8)
        matched = False
        for existing_arr in unique_na_sigs.values():
            if np.mean(na_col == existing_arr) > 0.995:
                matched = True
                break
        if not matched and na_col.mean() > 0.001:
            unique_na_sigs[cname] = na_col
            na_flag_representatives.append((f"vblock_{cname}_isna", feats[0]))

    return {
        "top_raw_v": top_raw_v,
        "cluster_models": cluster_models,
        "na_flag_reps": na_flag_representatives,
        "ks_scores": ks_scores[:top_k_raw_v]
    }


def transform_clean_v_pipeline(df: pd.DataFrame, v_artifacts: Dict[str, Any]) -> Tuple[pd.DataFrame, List[str]]:
    cols_dict: Dict[str, np.ndarray] = {}
    no_q: List[str] = []

    # 1. Signed-log1p Cluster PCA components
    for c_idx in range(1, 16):
        cname = f"cluster_{c_idx}"
        info = v_artifacts["cluster_models"][cname]
        feats = info["features"]
        raw_arr = df[feats].to_numpy(dtype=np.float64)
        log_arr = np.sign(raw_arr) * np.log1p(np.abs(raw_arr))
        filled_arr = np.where(np.isnan(log_arr), info["medians"], log_arr)
        scaled = info["scaler"].transform(filled_arr)
        projected = info["pca"].transform(scaled)
        for j in range(info["k"]):
            cols_dict[f"VPCA_{cname}_c{j+1}"] = projected[:, j].astype(np.float32)

    # 2. Top-K high-KS raw V features (preserving NaNs for RankGauss!)
    for col in v_artifacts["top_raw_v"]:
        arr = df[col].to_numpy(dtype=np.float64)
        cols_dict[f"raw_{col}_slog"] = (np.sign(arr) * np.log1p(np.abs(arr))).astype(np.float32)

    # 3. Structural V-block missingness indicators
    for flag_name, rep_col in v_artifacts["na_flag_reps"]:
        cols_dict[flag_name] = df[rep_col].isna().to_numpy(dtype=np.float32)
        no_q.append(flag_name)

    return pd.DataFrame(cols_dict, index=df.index), no_q


# -----------------------------------------------------------------------------
# 6. Leakage-Free 5-Fold Out-of-Fold Bayesian Target Encoding (TrainSplit Only)
# -----------------------------------------------------------------------------

def _build_te_keys(df: pd.DataFrame) -> pd.DataFrame:
    c1 = pd.to_numeric(df["card1"], errors="coerce").fillna(-1).astype(np.int64).astype(str)
    a1 = pd.to_numeric(df["addr1"], errors="coerce").fillna(-1).astype(np.int64).astype(str)
    pe = df["P_emaildomain"].fillna("Missing").astype(str)
    re_ = df["R_emaildomain"].fillna("Missing").astype(str)
    dev = df["DeviceInfo"].fillna("Missing").astype(str)
    c2 = df["card2"].fillna(-1).astype(str)
    prod = df["ProductCD"].fillna("Missing").astype(str)
    return pd.DataFrame({
        "ProductCD": prod,
        "card1": c1,
        "card2": c2,
        "addr1": a1,
        "P_emaildomain": pe,
        "R_emaildomain": re_,
        "DeviceInfo": dev,
        "card1_addr1": c1 + "_" + a1,
        "card1_Pemail": c1 + "_" + pe,
    }, index=df.index)


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p_clip / (1.0 - p_clip)).astype(np.float32)


def fit_transform_oof_target_encoding(
    train_split_raw: pd.DataFrame,
    val_raw: pd.DataFrame,
    smoothing: float = 25.0,
    n_splits: int = 5,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Fit stratified K-fold out-of-fold Bayesian smoothed target encoding STRICTLY inside TrainSplit.
    Val uses the full-TrainSplit smoothed map (zero Val/Test label leakage).
    """
    from sklearn.model_selection import StratifiedKFold

    tr_keys = _build_te_keys(train_split_raw)
    va_keys = _build_te_keys(val_raw)

    y_tr = train_split_raw["isFraud"].to_numpy(dtype=np.float64)
    g_prior = float(np.mean(y_tr))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(tr_keys, y_tr.astype(int)))

    tr_cols: Dict[str, np.ndarray] = {}
    va_cols: Dict[str, np.ndarray] = {}
    te_maps: Dict[str, Any] = {"global_prior": g_prior, "smoothing": smoothing, "maps": {}}

    for col in tr_keys.columns:
        feat_name = f"oof_te_{col}"
        oof_probs = np.full(len(train_split_raw), g_prior, dtype=np.float64)

        s_tr = tr_keys[col]
        for fit_idx, hold_idx in folds:
            sub = pd.DataFrame({"k": s_tr.iloc[fit_idx], "y": y_tr[fit_idx]})
            fold_prior = float(sub["y"].mean())
            agg = sub.groupby("k")["y"].agg(["count", "sum"])
            f_map = ((agg["sum"] + smoothing * fold_prior) / (agg["count"] + smoothing)).to_dict()
            oof_probs[hold_idx] = s_tr.iloc[hold_idx].map(f_map).fillna(fold_prior).to_numpy()

        tr_cols[feat_name] = _prob_to_logit(oof_probs)

        sub_full = pd.DataFrame({"k": s_tr, "y": y_tr})
        agg_full = sub_full.groupby("k")["y"].agg(["count", "sum"])
        full_map = ((agg_full["sum"] + smoothing * g_prior) / (agg_full["count"] + smoothing)).to_dict()
        te_maps["maps"][col] = full_map

        va_probs = va_keys[col].map(full_map).fillna(g_prior).to_numpy(dtype=np.float64)
        va_cols[feat_name] = _prob_to_logit(va_probs)

    return (
        pd.DataFrame(tr_cols, index=train_split_raw.index),
        pd.DataFrame(va_cols, index=val_raw.index),
        te_maps
    )


def transform_target_encoding(df_raw: pd.DataFrame, te_maps: Dict[str, Any]) -> pd.DataFrame:
    keys = _build_te_keys(df_raw)
    g_prior = te_maps["global_prior"]
    out_cols: Dict[str, np.ndarray] = {}
    for col in keys.columns:
        full_map = te_maps["maps"][col]
        probs = keys[col].map(full_map).fillna(g_prior).to_numpy(dtype=np.float64)
        out_cols[f"oof_te_{col}"] = _prob_to_logit(probs)
    return pd.DataFrame(out_cols, index=df_raw.index)

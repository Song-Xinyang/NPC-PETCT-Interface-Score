# -*- coding: utf-8 -*-
"""
De-identified Standalone Model Recomputation & Single-Shot External Scoring Script (v2 Pre-Lock)
Study: Pure Anti-PD-1 Chemoimmunotherapy Multicentre [18F]FDG PET/CT Study (Hardened 5+5 Architecture)
Contains ZERO patient data — only mathematical formulas and Cohort-A-locked parameters.

Upgrades over v1 (strictly derived and verified on Cohort A alone, zero external peeking):
  1. Compact 5-descriptor Response Score (dropped sc_inborder_dct_std, max |rho| 0.778 -> 0.626;
     Cohort-A OOF AUC 0.757 -> 0.780).
  2. Operating threshold selected to target >=85% sensitivity in Cohort A.
     Use the full locked value for classification. The displayed 9.2% is rounded.
  3. Compact 5-descriptor Whole-Neck Prognostic Score (dropped redundant log_mtv4, rho=+0.966).
  4. Calibrated PFS Cox Ridge penalties (alpha_clin=0.20, alpha_pet=0.20, alpha_int2=0.50), fixing
     the 4.8x over-shrinkage bug (Cohort-A OOF Cox calibration slope 4.23 -> 1.01).

Usage (Single-Shot External Scoring on Real Multicentre Excel):
  python recompute_npc_petct_models_v2_prelock.py --input_xlsx external.xlsx --sheet_name External_Validation --output_csv scored_external.csv
"""
import argparse
import math
import warnings
import numpy as np
import pandas as pd
from scipy.special import expit

LOCKED_PARAMS_V2 = {'cox_ridge_alphas': {'clin': 0.2, 'int2': 0.5, 'pet': 0.2},
 'pfs': {'b_clin': [0.31443635575869716, 0.6454025867219211],
         'b_ext': [0.1550495776103852,
                   0.4433348225581274,
                   0.025212276715396803,
                   0.27301019110698294,
                   0.1738898949972409,
                   -0.002492888417094938,
                   0.3162365087892582],
         'b_ext_int': [0.5437968326190789, 0.3695727101753709],
         'b_int2': [0.36087204749075646, 0.4508391588849365],
         'b_pet': [0.5982054236544682],
         'b_r5': [0.23121338297007346,
                  0.14749214878893346,
                  0.11259856875043056,
                  0.3775248702055523,
                  -0.18739733647233248],
         'b_rout': [0.12137254745316182, 0.3587737490497178, 0.01792877981032606, 0.10918124941910999],
         'eq_prog': {'prep': {'center': [3.415593261945888,
                                         108.58176642512316,
                                         2.066005002278504,
                                         2.899812698364258,
                                         37.33339691162109],
                              'clip': 4.0,
                              'cols': ['tot_log_mtv',
                                       'dmax_voxel_mm',
                                       'nd_lower_neck_log_tlg',
                                       'sh_near_dct_mean',
                                       'smd_mean_hu'],
                              'med_dict': {'dmax_voxel_mm': 108.58176642512316,
                                           'nd_lower_neck_log_tlg': 2.066005002278504,
                                           'sh_near_dct_mean': 2.899812698364258,
                                           'smd_mean_hu': 37.33339691162109,
                                           'tot_log_mtv': 3.415593261945888},
                              'scale': [0.8988101616029223,
                                        36.38176561763447,
                                        3.6177781262345294,
                                        8.846885025501251,
                                        6.933877944946289]},
                     's_mu': 0.026512243565167914,
                     's_sd': 0.4622364308153436,
                     'sgns': [1.0, 1.0, 1.0, 1.0, -1.0]},
         'lpc_mu': -0.13075225418897876,
         'lpc_sd': 0.5966244414036792,
         'lpe_mu': -0.26431390166010943,
         'lpe_sd': 0.5666778363809514,
         'p_clin': {'center': [1.0, 2.9375],
                    'clip': 4.0,
                    'cols': ['AJCC_IVA', 'EBV_DNA_log10'],
                    'med_dict': {'AJCC_IVA': 1.0, 'EBV_DNA_log10': 2.9375},
                    'scale': [1.0, 1.4844]},
         'p_ext': {'center': [1.0, 2.9375, 34.0, 44.0, 1.0, 0.0, 1.0],
                   'clip': 4.0,
                   'cols': ['AJCC_IVA', 'EBV_DNA_log10', 'prim_pre_mm', 'Age', 'Male', 'cT4', 'cN23'],
                   'med_dict': {'AJCC_IVA': 1.0,
                                'Age': 44.0,
                                'EBV_DNA_log10': 2.9375,
                                'Male': 1.0,
                                'cN23': 1.0,
                                'cT4': 0.0,
                                'prim_pre_mm': 34.0},
                   'scale': [1.0, 1.4844, 10.0, 16.0, 1.0, 1.0, 0.4197342475133304]},
         'p_r5': {'center': [3.415593261945888,
                             108.58176642512316,
                             2.066005002278504,
                             2.899812698364258,
                             37.33339691162109],
                  'clip': 4.0,
                  'cols': ['tot_log_mtv',
                           'dmax_voxel_mm',
                           'nd_lower_neck_log_tlg',
                           'sh_near_dct_mean',
                           'smd_mean_hu'],
                  'med_dict': {'dmax_voxel_mm': 108.58176642512316,
                               'nd_lower_neck_log_tlg': 2.066005002278504,
                               'sh_near_dct_mean': 2.899812698364258,
                               'smd_mean_hu': 37.33339691162109,
                               'tot_log_mtv': 3.415593261945888},
                  'scale': [0.8988101616029223,
                            36.38176561763447,
                            3.6177781262345294,
                            8.846885025501251,
                            6.933877944946289]},
         'p_rout': {'center': [1.0, 2.9375, 13.255973815917969, 2.180191444779979],
                    'clip': 4.0,
                    'cols': ['AJCC_IVA', 'EBV_DNA_log10', 'nx_suvmax', 'log_nx_mtv'],
                    'med_dict': {'AJCC_IVA': 1.0,
                                 'EBV_DNA_log10': 2.9375,
                                 'log_nx_mtv': 2.180191444779979,
                                 'nx_suvmax': 13.255973815917969},
                    'scale': [1.0, 1.4844, 9.07619571685791, 0.9012947746714972]},
         's0_36_clin': 0.9153721811445411,
         's0_36_int': 0.9282170076452932,
         's0_36_pet': 0.9247942604858788},
 'pfs_threshold_clin_upper_tertile': 0.15900280650711862,
 'pfs_threshold_clin_upper_tertile_oof': 0.16923099850727294,
 'pfs_threshold_upper_tertile': 0.32726741990140684,
 'pfs_threshold_upper_tertile_oof': 0.3203974715000009,
 'sd': {'eq_resp': {'prep': {'center': [6.525793075561523,
                                        1.3326672315597534,
                                        0.1422037422037422,
                                        0.5084116976469297,
                                        0.5994643473994276],
                             'clip': 4.0,
                             'cols': ['sc_inborder_dct_mean',
                                      'sc_zct_std',
                                      'sc_sec_air',
                                      'sc_shape_flatness',
                                      'nd_share_tlg'],
                             'med_dict': {'nd_share_tlg': 0.5994643473994276,
                                          'sc_inborder_dct_mean': 6.525793075561523,
                                          'sc_sec_air': 0.1422037422037422,
                                          'sc_shape_flatness': 0.5084116976469297,
                                          'sc_zct_std': 1.3326672315597534},
                             'scale': [12.164119720458984,
                                       0.43777620792388916,
                                       0.07769954595774939,
                                       0.16340363469413322,
                                       0.6078335569092951]},
                    's_mu': 0.012226310205843196,
                    's_sd': 0.4997474629768528,
                    'sgns': [1.0, -1.0, -1.0, 1.0, -1.0]},
        'lpc_mu': -1.9878193812782121,
        'lpc_sd': 0.2652483367654648,
        'lpe_mu': -1.994390073069659,
        'lpe_sd': 0.2997863986853909,
        'm_clin': {'coef': [0.006152646569813745, -0.04179406787729934, 0.3115510402132407],
                   'intercept': -2.0337857951099108},
        'm_ext': {'coef': [0.00879590510596968,
                           -0.04410033950770264,
                           0.30249582878823894,
                           -0.015175078545146499,
                           0.22324836670996234,
                           0.02996074157607199,
                           -0.0481424315136757],
                  'intercept': -2.0127032714164628},
        'm_ext_int': {'coef': [0.24452054945220017, 0.9521316350356115],
                      'intercept': -2.3621741427765954},
        'm_int2': {'coef': [0.08541703460636287, 1.0292707296098664], 'intercept': -2.3465878224374896},
        'm_int4': {'coef': [-0.07487163934623102,
                            -0.17415468323516817,
                            0.13052464931950244,
                            0.8768232772052631],
                   'intercept': -2.312678450066089},
        'm_pet': {'coef': [1.1022606276258051], 'intercept': -2.362557544331493},
        'm_r5': {'coef': [0.38430559216653604,
                          -0.2833500118136809,
                          -0.27814431886636115,
                          0.3483258092990653,
                          -0.2627928967979475],
                 'intercept': -2.1854647156736196},
        'm_rout': {'coef': [-0.004847314983198567,
                            -0.052731910823291504,
                            0.18896492905465598,
                            -0.048802260641608995,
                            0.28569804680201516],
                   'intercept': -2.076231854172833},
        'p_clin': {'center': [1.0, 2.9872, 34.0],
                   'clip': 4.0,
                   'cols': ['AJCC_IVA', 'EBV_DNA_log10', 'prim_pre_mm'],
                   'med_dict': {'AJCC_IVA': 1.0, 'EBV_DNA_log10': 2.9872, 'prim_pre_mm': 34.0},
                   'scale': [1.0, 1.38075, 16.0]},
        'p_ext': {'center': [1.0, 2.9872, 34.0, 44.0, 1.0, 0.0, 1.0],
                  'clip': 4.0,
                  'cols': ['AJCC_IVA', 'EBV_DNA_log10', 'prim_pre_mm', 'Age', 'Male', 'cT4', 'cN23'],
                  'med_dict': {'AJCC_IVA': 1.0,
                               'Age': 44.0,
                               'EBV_DNA_log10': 2.9872,
                               'Male': 1.0,
                               'cN23': 1.0,
                               'cT4': 0.0,
                               'prim_pre_mm': 34.0},
                  'scale': [1.0, 1.38075, 16.0, 15.5, 1.0, 1.0, 0.403156401100494]},
        'p_r5': {'center': [6.525793075561523,
                            1.3326672315597534,
                            0.1422037422037422,
                            0.5084116976469297,
                            0.5994643473994276],
                 'clip': 4.0,
                 'cols': ['sc_inborder_dct_mean',
                          'sc_zct_std',
                          'sc_sec_air',
                          'sc_shape_flatness',
                          'nd_share_tlg'],
                 'med_dict': {'nd_share_tlg': 0.5994643473994276,
                              'sc_inborder_dct_mean': 6.525793075561523,
                              'sc_sec_air': 0.1422037422037422,
                              'sc_shape_flatness': 0.5084116976469297,
                              'sc_zct_std': 1.3326672315597534},
                 'scale': [12.164119720458984,
                           0.43777620792388916,
                           0.07769954595774939,
                           0.16340363469413322,
                           0.6078335569092951]},
        'p_rout': {'center': [1.0, 2.9872, 34.0, 13.372184753417969, 2.182900250048066],
                   'clip': 4.0,
                   'cols': ['AJCC_IVA', 'EBV_DNA_log10', 'prim_pre_mm', 'nx_suvmax', 'log_nx_mtv'],
                   'med_dict': {'AJCC_IVA': 1.0,
                                'EBV_DNA_log10': 2.9872,
                                'log_nx_mtv': 2.182900250048066,
                                'nx_suvmax': 13.372184753417969,
                                'prim_pre_mm': 34.0},
                   'scale': [1.0, 1.38075, 16.0, 9.07619571685791, 0.885431015612377]}},
 'sd_threshold_pet_median': 0.08360279236374248,
 'sd_threshold_pet_sens80': 0.09159671080335709,
 'sd_threshold_pet_sens80_youden': 0.11385379449080628,
 'sd_threshold_pet_sens85_buffer': 0.09159671080335709,
 'shrink50': {'lpc_mu': 0.008301456057122729,
              'lpc_sd': 0.15164442851905854,
              'm_clin': {'coef': [-0.06305658859330619, 0.09376041664718016, -0.1449795873401487],
                         'intercept': 0.01698433638963115},
              'm_int2': {'coef': [0.19960242076909937, -0.07865916290700152],
                         'intercept': 0.008338228373539031},
              'm_pet': {'coef': [-0.15068979451730286], 'intercept': 0.008597524132767282},
              'm_rout': {'coef': [-0.053599905667988286,
                                  0.10238000419269186,
                                  -0.07147846734221522,
                                  0.20530498550555962,
                                  -0.18582505150571665],
                         'intercept': 0.0006489767110291411},
              'p_clin': {'center': [1.0, 2.9872, 34.0],
                         'clip': 4.0,
                         'cols': ['AJCC_IVA', 'EBV_DNA_log10', 'prim_pre_mm'],
                         'med_dict': {'AJCC_IVA': 1.0, 'EBV_DNA_log10': 2.9872, 'prim_pre_mm': 34.0},
                         'scale': [1.0, 1.38075, 16.0]},
              'p_rout': {'center': [1.0, 2.9872, 34.0, 13.372184753417969, 2.182900250048066],
                         'clip': 4.0,
                         'cols': ['AJCC_IVA', 'EBV_DNA_log10', 'prim_pre_mm', 'nx_suvmax', 'log_nx_mtv'],
                         'med_dict': {'AJCC_IVA': 1.0,
                                      'EBV_DNA_log10': 2.9872,
                                      'log_nx_mtv': 2.182900250048066,
                                      'nx_suvmax': 13.372184753417969,
                                      'prim_pre_mm': 34.0},
                         'scale': [1.0, 1.38075, 16.0, 9.07619571685791, 0.885431015612377]}},
 'version': 'EJNMMI_PureIO_SAP_v3.0_PreLock_Hardened_5plus5'}

RESP_SPEC_V2 = [
    ("sc_inborder_dct_mean", +1.0),
    ("sc_zct_std", -1.0),
    ("sc_sec_air", -1.0),
    ("sc_shape_flatness", +1.0),
    ("nd_share_tlg", -1.0),
]
PROG_SPEC_V2 = [
    ("tot_log_mtv", +1.0),
    ("dmax_voxel_mm", +1.0),
    ("nd_lower_neck_log_tlg", +1.0),
    ("sh_near_dct_mean", +1.0),
    ("smd_mean_hu", -1.0),
]

NECK_VOXEL_ML = 0.027
STAGE2_SUV_FLOOR = 4.0
MIN_LOWER_NECK_TLG = NECK_VOXEL_ML * STAGE2_SUV_FLOOR


def validate_tlg_features(df: pd.DataFrame, *, strict=False):
    """Check the two TLG inputs before preprocessing. Positions are 1-based, without IDs."""
    issues = []

    def report(column, invalid, reason):
        positions = np.flatnonzero(invalid) + 1
        if positions.size:
            sample = ", ".join(map(str, positions[:10]))
            issues.append(f"{column}: {reason} (count={positions.size}, data rows: {sample})")

    for col in ("nd_lower_neck_log_tlg", "nd_share_tlg"):
        if col not in df:
            issues.append(f"{col}: missing column")
            continue
        x = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        valid = np.isfinite(x)
        report(col, ~valid, "missing, non-numeric or non-finite")
        if col == "nd_share_tlg":
            report(col, valid & ((x < 0) | (x > 1)), "outside [0, 1]")
        else:
            # The lower-neck plane can intersect just one voxel of a larger cluster.
            # Allow half a unit at the six decimal places used for log1p export.
            report(col, valid & (x < 0), "negative log1p(TLG)")
            report(col, valid & (x > 0) & (x < math.log1p(MIN_LOWER_NECK_TLG) - 0.5e-6),
                   f"positive TLG below the single-voxel minimum of {MIN_LOWER_NECK_TLG:g}")
    if issues:
        message = "TLG quality check: " + ". ".join(issues) + ". Verify source features and units."
        if strict:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)


def sd_high_risk(probabilities, params=LOCKED_PARAMS_V2):
    """Use the inclusive locked threshold on unrounded probabilities."""
    p = np.asarray(probabilities, dtype=np.float64)
    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("SD probabilities must be finite and in [0, 1].")
    return p >= float(params["sd_threshold_pet_sens85_buffer"])


def derive_inputs(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["AJCC_IVA"] = (pd.to_numeric(d["AJCC_stage"], errors="coerce") == 4).astype(float)
    d["cT4"]      = (pd.to_numeric(d["T_stage"], errors="coerce") == 4).astype(float)
    d["cN23"]     = (pd.to_numeric(d["N_stage"], errors="coerce") >= 2).astype(float)
    d["Male"]     = (pd.to_numeric(d["Sex"], errors="coerce") == 1).astype(float)
    ebv_raw = pd.to_numeric(d.get("EBV_DNA_copies_ml", np.nan), errors="coerce")
    if "EBV_DNA_log10" not in d.columns or pd.to_numeric(d["EBV_DNA_log10"], errors="coerce").isna().all():
        d["EBV_DNA_log10"] = np.log10(np.maximum(ebv_raw, 0.0) + 1.0)
    else:
        ebv_log = pd.to_numeric(d["EBV_DNA_log10"], errors="coerce")
        d["EBV_DNA_log10"] = np.where(ebv_log.notna(), ebv_log, np.log10(np.maximum(ebv_raw, 0.0) + 1.0))
    d["log_nx_mtv"] = np.log1p(np.maximum(pd.to_numeric(d["nx_mtv25"], errors="coerce"), 0.0))
    if "tot_log_mtv" not in d.columns or pd.to_numeric(d["tot_log_mtv"], errors="coerce").isna().any():
        d["tot_log_mtv"] = np.log1p(np.maximum(pd.to_numeric(d["tot_mtv_ml"], errors="coerce"), 0.0))
    return d

def apply_prep(df: pd.DataFrame, prep: dict) -> np.ndarray:
    cols = prep["cols"]
    X = df.reindex(columns=cols).apply(pd.to_numeric, errors="coerce").fillna(prep["med_dict"]).values.astype(float)
    Z = (X - np.asarray(prep["center"], float)) / np.asarray(prep["scale"], float)
    return np.clip(Z, -float(prep["clip"]), float(prep["clip"]))

def apply_eq_score(df: pd.DataFrame, eq: dict) -> np.ndarray:
    Z = apply_prep(df, eq["prep"])
    raw = (Z * np.asarray(eq["sgns"], float)).mean(axis=1)
    return (raw - float(eq["s_mu"])) / float(eq["s_sd"])

def apply_logreg_lp(X: np.ndarray, lr_dict: dict) -> np.ndarray:
    return float(lr_dict["intercept"]) + X @ np.asarray(lr_dict["coef"], float)

def apply_logreg_prob(X: np.ndarray, lr_dict: dict) -> np.ndarray:
    return expit(apply_logreg_lp(X, lr_dict))

def score_locked_v2(df_raw: pd.DataFrame, params: dict = LOCKED_PARAMS_V2, mask_unpaired_sd: bool = False,
                    *, strict_tlg: bool = False) -> pd.DataFrame:
    """Deterministically scores all 26 hardened v2 prediction columns strictly from locked Cohort-A parameters."""
    validate_tlg_features(df_raw, strict=strict_tlg)
    d = derive_inputs(df_raw)
    sd, sh, pf = params["sd"], params["shrink50"], params["pfs"]

    resp_z = apply_eq_score(d, sd["eq_resp"])
    Xc_s = apply_prep(d, sd["p_clin"]); lpc_s = apply_logreg_lp(Xc_s, sd["m_clin"])
    lpc_sz = (lpc_s - sd["lpc_mu"]) / sd["lpc_sd"]
    Xr_s = apply_prep(d, sd["p_rout"])
    X5_s = apply_prep(d, sd["p_r5"])
    Xe_s = apply_prep(d, sd["p_ext"]); lpe_s = apply_logreg_lp(Xe_s, sd["m_ext"])
    lpe_sz = (lpe_s - sd["lpe_mu"]) / sd["lpe_sd"]

    p_sd_clin = apply_logreg_prob(Xc_s, sd["m_clin"])
    p_sd_rout = apply_logreg_prob(Xr_s, sd["m_rout"])
    p_sd_pet  = apply_logreg_prob(resp_z[:, None], sd["m_pet"])
    p_sd_int2 = apply_logreg_prob(np.column_stack([lpc_sz, resp_z]), sd["m_int2"])
    p_sd_r5   = apply_logreg_prob(X5_s, sd["m_r5"])
    p_sd_int4 = apply_logreg_prob(np.column_stack([Xc_s, resp_z]), sd["m_int4"])
    p_sd_ext  = apply_logreg_prob(Xe_s, sd["m_ext"])
    p_sd_exti = apply_logreg_prob(np.column_stack([lpe_sz, resp_z]), sd["m_ext_int"])
    flag_sd   = sd_high_risk(p_sd_pet, params).astype(float)

    Xc_h = apply_prep(d, sh["p_clin"]); lpc_h = apply_logreg_lp(Xc_h, sh["m_clin"])
    lpc_hz = (lpc_h - sh["lpc_mu"]) / sh["lpc_sd"]
    Xr_h = apply_prep(d, sh["p_rout"])
    p_sh_clin = apply_logreg_prob(Xc_h, sh["m_clin"])
    p_sh_rout = apply_logreg_prob(Xr_h, sh["m_rout"])
    p_sh_pet  = apply_logreg_prob(resp_z[:, None], sh["m_pet"])
    p_sh_int2 = apply_logreg_prob(np.column_stack([lpc_hz, resp_z]), sh["m_int2"])

    prog_z = apply_eq_score(d, pf["eq_prog"])
    Xc_p = apply_prep(d, pf["p_clin"]); lp_clin = Xc_p @ np.asarray(pf["b_clin"], float)
    lpc_pz = (lp_clin - pf["lpc_mu"]) / pf["lpc_sd"]
    Xr_p = apply_prep(d, pf["p_rout"]); lp_rout = Xr_p @ np.asarray(pf["b_rout"], float)
    lp_pet = prog_z * float(pf["b_pet"][0])
    lp_int2 = np.column_stack([lpc_pz, prog_z]) @ np.asarray(pf["b_int2"], float)
    X5_p = apply_prep(d, pf["p_r5"]); lp_r5 = X5_p @ np.asarray(pf["b_r5"], float)
    Xe_p = apply_prep(d, pf["p_ext"]); lp_ext = Xe_p @ np.asarray(pf["b_ext"], float)
    lpe_pz = (lp_ext - pf["lpe_mu"]) / pf["lpe_sd"]
    lp_exti = np.column_stack([lpe_pz, prog_z]) @ np.asarray(pf["b_ext_int"], float)

    risk3y_clin = 1.0 - (float(pf["s0_36_clin"]) ** np.exp(lp_clin))
    risk3y_int2 = 1.0 - (float(pf["s0_36_int"]) ** np.exp(lp_int2))
    grp_int2 = np.where(lp_int2 >= float(params["pfs_threshold_upper_tertile"]), "High risk", "Low risk")
    grp_clin = np.where(lp_clin >= float(params["pfs_threshold_clin_upper_tertile"]), "High risk", "Low risk")

    out = pd.DataFrame({
        "PET_Response_Score_v2_z": resp_z,
        "prob_SD_Clinical_MRI": p_sd_clin,
        "prob_SD_Routine_PET": p_sd_rout,
        "prob_SD_PET_Primary_v2": p_sd_pet,
        "prob_SD_Integrated_2df": p_sd_int2,
        "prob_SD_S2_Ridge5": p_sd_r5,
        "prob_SD_S2c_Joint4df": p_sd_int4,
        "prob_SD_S3_ExtClin": p_sd_ext,
        "prob_SD_S3_ExtInteg": p_sd_exti,
        "SD_HighRisk_Flag_v2": flag_sd,
        "prob_Shrink50_Clinical_MRI": p_sh_clin,
        "prob_Shrink50_Routine_PET": p_sh_rout,
        "prob_Shrink50_PET_Primary_v2": p_sh_pet,
        "prob_Shrink50_Integrated_2df": p_sh_int2,
        "PET_Prognosis_Score_v2_z": prog_z,
        "lp_PFS_Clinical": lp_clin,
        "lp_PFS_Routine_PET": lp_rout,
        "lp_PFS_PET_Eq5": lp_pet,
        "lp_PFS_Integrated_2df": lp_int2,
        "lp_PFS_S2_Ridge5": lp_r5,
        "lp_PFS_S3_ExtClin": lp_ext,
        "lp_PFS_S3_ExtInteg": lp_exti,
        "risk3y_PFS_Clinical": risk3y_clin,
        "risk3y_PFS_Integrated_2df": risk3y_int2,
        "PFS_Risk_Group": grp_int2,
        "PFS_Risk_Group_ClinicalOnly": grp_clin,
    }, index=df_raw.index)
    if mask_unpaired_sd and "has_post_induction_eval" in d.columns:
        no_mri = pd.to_numeric(d["has_post_induction_eval"], errors="coerce").fillna(0) != 1
        out.loc[no_mri, list(out.columns[1:14])] = np.nan
    return out

def audit_sd_csv(path, params=LOCKED_PARAMS_V2):
    """Recheck saved SD classifications without fitting or rewriting any predictions."""
    # The default parser can move a probability at the cut-off one or more ULPs below it.
    data = pd.read_csv(path, float_precision="round_trip")
    pairs = [("oof_sd_PET_Eq5", "oof_sd_high_risk_flag"),
             ("prob_SD_PET_Primary_v2", "SD_HighRisk_Flag_v2")]
    present = [(p, f) for p, f in pairs if p in data]
    if len(present) != 1:
        raise ValueError("Provide exactly one of oof_sd_PET_Eq5 or prob_SD_PET_Primary_v2.")
    prob, flag = present[0]
    if "has_post_induction_eval" in data:
        paired = pd.to_numeric(data["has_post_induction_eval"], errors="raise")
        if not paired.isin([0, 1]).all():
            raise ValueError("has_post_induction_eval must be 0 or 1.")
        data = data.loc[paired == 1]
    if data.empty:
        raise ValueError("No eligible SD predictions to audit.")
    high = sd_high_risk(data[prob], params)
    if flag in data:
        mismatches = np.count_nonzero(data[flag].to_numpy() != high)
        if mismatches:
            raise ValueError(f"{mismatches} saved SD flags disagree with the locked threshold. "
                             "Check the original full-precision probabilities and model version.")
    result = {"n": len(data), "high": int(high.sum()), "low": int((~high).sum())}
    if "SD" in data:
        if not data["SD"].isin([0, 1]).all():
            raise ValueError("Eligible SD labels must be 0 or 1.")
        sd = data["SD"].to_numpy() == 1
        result.update(tp=int((high & sd).sum()), fn=int((~high & sd).sum()),
                      tn=int((~high & ~sd).sum()), fp=int((high & ~sd).sum()))
    return result


def main():
    ap = argparse.ArgumentParser(description="Score external NPC cohort using hardened v2 Cohort-A locked models.")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--input_xlsx")
    source.add_argument("--audit_csv", help="Recheck saved SD predictions and print aggregate counts only")
    ap.add_argument("--sheet_name", default=None, help="Sheet name (defaults to 2nd sheet if workbook has >=2 sheets)")
    ap.add_argument("--header_row", type=int, default=2, help="0-based header row (default 2 = Excel row 3)")
    ap.add_argument("--output_csv")
    ap.add_argument("--strict_tlg", action="store_true", help="Stop before scoring if a TLG check fails")
    args = ap.parse_args()
    if args.audit_csv:
        if args.output_csv or args.strict_tlg or args.sheet_name:
            ap.error("--audit_csv only checks saved SD predictions. Use scoring options with --input_xlsx.")
        print(audit_sd_csv(args.audit_csv))
        return
    if not args.output_csv:
        ap.error("--output_csv is required with --input_xlsx")
    xl = pd.ExcelFile(args.input_xlsx)
    sn = args.sheet_name or (xl.sheet_names[1] if len(xl.sheet_names) > 1 else xl.sheet_names[0])
    df_in = pd.read_excel(args.input_xlsx, sheet_name=sn, header=args.header_row)
    # Strip any outcome columns strictly before scoring to guarantee zero leakage
    drop_out = [c for c in ["prim_post_mm", "prim_shrink_rate", "prim_shrink50", "RECIST_response", "SD",
                            "PFS_event", "PFS_months", "OS_event", "OS_months"] if c in df_in.columns]
    scored = score_locked_v2(df_in.drop(columns=drop_out), mask_unpaired_sd=True, strict_tlg=args.strict_tlg)
    out = pd.concat([df_in.reset_index(drop=True), scored.reset_index(drop=True)], axis=1)
    out.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    print(f"Scored {len(out)} patients from sheet '{sn}' -> {args.output_csv} (0 outcome columns seen during scoring).")

if __name__ == "__main__":
    main()

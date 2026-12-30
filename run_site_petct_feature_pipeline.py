# -*- coding: utf-8 -*-
"""
================================================================================
Multi-Centre Anti-PD-1 NPC [18F]FDG PET/CT Study — Local Feature & Blind Scoring Pipeline
================================================================================
Compliance & Data Security Guarantees:
  1. 100% Local Offline Execution: Raw DICOM/NIfTI volumes and RTSTRUCT contours
     remain strictly inside the participating site's intranet.
  2. Strict De-identification Guard (HIPAA Safe Harbor / PIPL):
     DICOM PatientName, PatientID, AccessionNumber, InstitutionName, Scanner Serial,
     exact calendar month/day, body weight, and injected activity are NEVER written
     to the Case Report Form (CRF). Weight and dose tags are used transiently in RAM
     solely to calibrate physical SUVbw (g/mL).
  3. Automated CRF Backfill:
     Directly reads and updates the de-identified Multi-Centre CRF .xlsx file,
     strictly protecting pre-populated COHORT-A (SITE-01, n = 311) benchmark records.
================================================================================
"""
import os
import sys
import json
import math
import hashlib
import shutil
import tempfile
import argparse
import warnings
from pathlib import Path

from recompute_npc_petct_models_v2_prelock import (
    LOCKED_PARAMS_V2, NECK_VOXEL_ML, STAGE2_SUV_FLOOR, score_locked_v2,
)

import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import pdist
import openpyxl


def _win_short_dir_path(path_str):
    p = os.path.abspath(str(path_str))
    if os.name != "nt":
        return p
    try:
        p.encode("ascii")
        return p
    except UnicodeEncodeError:
        pass
    try:
        import ctypes
        parent = os.path.dirname(p)
        buf = ctypes.create_unicode_buffer(2048)
        res = ctypes.windll.kernel32.GetShortPathNameW(parent, buf, 2048)
        if res > 0 and buf.value:
            cand = os.path.join(buf.value, os.path.basename(p))
            try:
                cand.encode("ascii")
                return cand
            except UnicodeEncodeError:
                pass
    except Exception:
        pass
    return None


def sitk_read_safe(path_str, pixel_type=sitk.sitkUnknown):
    sp = _win_short_dir_path(path_str)
    if sp is not None:
        return sitk.ReadImage(sp, pixel_type) if pixel_type != sitk.sitkUnknown else sitk.ReadImage(sp)
    suffix = ".nii.gz" if str(path_str).lower().endswith(".nii.gz") else Path(path_str).suffix
    fd, tmp_p = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        shutil.copyfile(str(path_str), tmp_p)
        return sitk.ReadImage(tmp_p, pixel_type) if pixel_type != sitk.sitkUnknown else sitk.ReadImage(tmp_p)
    finally:
        if os.path.exists(tmp_p):
            os.remove(tmp_p)


def sitk_write_safe(im, path_str, use_compression=True):
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    sp = _win_short_dir_path(path_str)
    if sp is not None:
        sitk.WriteImage(im, sp, use_compression)
        return
    suffix = ".nii.gz" if str(path_str).lower().endswith(".nii.gz") else Path(path_str).suffix
    fd, tmp_p = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        sitk.WriteImage(im, tmp_p, use_compression)
        shutil.copyfile(tmp_p, str(path_str))
    finally:
        if os.path.exists(tmp_p):
            os.remove(tmp_p)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def transform_robust_std(df_ev, prep):
    X = df_ev.reindex(columns=prep["cols"]).fillna(prep["med_dict"]).values.astype(float)
    Z = (X - prep["center"]) / prep["scale"]
    return np.clip(Z, -prep["clip"], prep["clip"])


def transform_eq_score(df_ev, eq_obj):
    Z = transform_robust_std(df_ev, eq_obj["prep"])
    raw = (Z * eq_obj["sgns"]).mean(axis=1)
    return (raw - eq_obj["s_mu"]) / eq_obj["s_sd"]


def derive_model_columns(df):
    d = df.copy()
    for col in ["Age", "Sex", "T_stage", "N_stage", "AJCC_stage", "EBV_DNA_copies_ml",
                "EBV_DNA_log10", "prim_pre_mm", "nx_suvmax", "nx_mtv25", "tot_mtv_ml", "mtv_suv4"]:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce")
    if ("EBV_DNA_log10" not in d.columns or d["EBV_DNA_log10"].isna().all()) and "EBV_DNA_copies_ml" in d.columns:
        d["EBV_DNA_log10"] = np.log10(np.maximum(d["EBV_DNA_copies_ml"].fillna(0.0), 0.0) + 1.0)
    elif "EBV_DNA_log10" in d.columns and "EBV_DNA_copies_ml" in d.columns:
        miss = d["EBV_DNA_log10"].isna() & d["EBV_DNA_copies_ml"].notna()
        d.loc[miss, "EBV_DNA_log10"] = np.log10(np.maximum(d.loc[miss, "EBV_DNA_copies_ml"], 0.0) + 1.0)
    if "AJCC_IVA" not in d.columns and "AJCC_stage" in d.columns:
        d["AJCC_IVA"] = (d["AJCC_stage"] == 4).astype(float)
    if "cT4" not in d.columns and "T_stage" in d.columns:
        d["cT4"] = (d["T_stage"] == 4).astype(float)
    if "cN23" not in d.columns and "N_stage" in d.columns:
        d["cN23"] = (d["N_stage"] >= 2).astype(float)
    if "Male" not in d.columns and "Sex" in d.columns:
        d["Male"] = (d["Sex"] == 1).astype(float)
    if "log_nx_mtv" not in d.columns and "nx_mtv25" in d.columns:
        d["log_nx_mtv"] = np.log1p(np.maximum(d["nx_mtv25"].astype(float), 0.0))
    if "log_mtv4" not in d.columns and "mtv_suv4" in d.columns:
        d["log_mtv4"] = np.log1p(np.maximum(d["mtv_suv4"].astype(float), 0.0))
    if "tot_log_mtv" not in d.columns and "tot_mtv_ml" in d.columns:
        d["tot_log_mtv"] = np.log1p(np.maximum(d["tot_mtv_ml"].astype(float), 0.0))
    return d


def compute_blind_predictions_df(params, df_raw, *, strict_tlg=False):
    """Strict blind inference using hardened 5+5 locked parameters (strips all response and survival outcome columns in RAM prior to scoring)."""
    outcome_cols = [c for c in [
        "SD", "OR", "RECIST_response", "resis_tag", "prim_post_mm",
        "prim_shrink50", "prim_shrink_rate", "PFS_event", "PFS_months", "OS_event", "OS_months"
    ] if c in df_raw.columns]
    d_blind = df_raw.drop(columns=outcome_cols) if outcome_cols else df_raw.copy()
    d = derive_model_columns(d_blind)

    # Keep model outputs at full precision for downstream classification and CSV export.
    scored = score_locked_v2(d, params=params, mask_unpaired_sd=False, strict_tlg=strict_tlg)

    sid_col = "subject_id" if "subject_id" in d.columns else ("study_id" if "study_id" in d.columns else None)
    site_col = "site_id" if "site_id" in d.columns else ("center_id" if "center_id" in d.columns else None)
    meta = pd.DataFrame({
        "subject_id": d[sid_col].values if sid_col else np.arange(len(d)),
        "site_id": d[site_col].values if site_col else "EXTERNAL",
    }, index=d.index)
    return pd.concat([meta, scored], axis=1)


def _t_sec(s):
    if s is None:
        return None
    s = str(s).strip()
    if len(s) < 4:
        return None
    try:
        return int(s[0:2]) * 3600.0 + int(s[2:4]) * 60.0 + (float(s[4:]) if len(s) > 4 else 0.0)
    except Exception:
        return None


def compute_dicom_suvbw_factor(ds, fallback_wt_kg=None, fallback_dose_mbq=None):
    """Computes physical SUVbw factor transiently in RAM without exporting biometric identifiers."""
    units = str(ds.get("Units", "BQML")).strip().upper()
    if units == "GML":
        return 1.0, 1, "DICOM_already_GML"
    wt = ds.get("PatientWeight", None)
    wt_kg = float(wt) if (wt is not None and float(wt) > 15.0) else (float(fallback_wt_kg) if fallback_wt_kg else None)
    rseq = ds.get("RadiopharmaceuticalInformationSequence", None)
    dose_bq, hl_f, t0 = None, 6588.0, None
    if rseq and len(rseq) > 0:
        d_tag = rseq[0].get("RadionuclideTotalDose", None)
        if d_tag is not None and float(d_tag) > 0:
            dose_bq = float(d_tag)
            if dose_bq < 5000.0:
                dose_bq *= 1e6
        hl = rseq[0].get("RadionuclideHalfLife", 6588.0)
        if hl is not None and float(hl) > 100:
            hl_f = float(hl)
        t0 = _t_sec(rseq[0].get("RadiopharmaceuticalStartTime", None))
    if dose_bq is None and fallback_dose_mbq:
        dose_bq = float(fallback_dose_mbq) * 1e6
    t1 = _t_sec(ds.get("SeriesTime", None) or ds.get("AcquisitionTime", None))
    dc = str(ds.get("DecayCorrection", "START")).strip().upper()

    if wt_kg and wt_kg > 15.0 and dose_bq and dose_bq > 1e5:
        if dc == "START" and (t0 is not None) and (t1 is not None):
            dt = t1 - t0
            if dt < -3600.0:
                dt += 86400.0
            dt = float(np.clip(dt, 600.0, 18000.0))
            dec_dose = dose_bq * (2.0 ** (-dt / hl_f))
        else:
            dec_dose = dose_bq
        fac = (wt_kg * 1000.0) / dec_dose
        if 2e-5 <= fac <= 5e-3:
            return float(fac), 1, "EANM_verified_SUVbw"
    return None, 0, "missing_SUVbw_tags"


def load_dicom_series_from_folder(folder, modality):
    by_uid = {}
    rtstruct_files = []
    for root, _, files in os.walk(folder):
        for fn in files:
            fp = Path(root) / fn
            if fp.suffix.lower() in (".nii", ".gz", ".json", ".csv", ".xlsx", ".txt", ".py", ".enc"):
                continue
            try:
                if fp.stat().st_size < 132:
                    continue
                d = pydicom.dcmread(str(fp), stop_before_pixels=True)
                mod = str(d.get("Modality", "")).strip().upper()
                if mod == "RTSTRUCT":
                    rtstruct_files.append(fp)
                    continue
                if mod != modality:
                    continue
                itype = [str(x).upper() for x in d.get("ImageType", [])]
                if any(t in itype for t in ["LOCALIZER", "SCOUT", "MIP", "PROJECTION", "SECONDARY", "FUSED"]):
                    continue
                by_uid.setdefault(str(d.get("SeriesInstanceUID", "")), []).append((fp, d))
            except Exception:
                pass
    if not by_uid:
        raise FileNotFoundError(f"No readable {modality} DICOM series found in {folder}")

    def score_uid(uid):
        pairs = by_uid[uid]
        h0 = pairs[0][1]
        desc = str(h0.get("SeriesDescription", "")).upper()
        is_soft = 0 if any(k in desc for k in ["BONE", "LUNG", "SCOUT"]) else 1
        has_u = 1 if (modality == "CT" or str(h0.get("Units", "")).upper() in ("BQML", "GML", "CNTS")) else 0
        return (has_u, is_soft, len(pairs))

    last_err = None
    for uid in sorted(by_uid.keys(), key=score_uid, reverse=True):
        pairs = by_uid[uid]
        if len(pairs) < 15:
            continue
        try:
            hdrs = [h for _, h in pairs]
            files = [p for p, _ in pairs]
            orient = np.asarray([float(v) for v in hdrs[0].ImageOrientationPatient])
            row, col = orient[:3], orient[3:]
            normal = np.cross(row, col)
            normal /= np.linalg.norm(normal)
            positions = np.asarray([[float(v) for v in d.ImagePositionPatient] for d in hdrs])
            proj = positions @ normal
            order = np.argsort(proj)
            keep_idx = [order[0]]
            for idx in order[1:]:
                if abs(proj[idx] - proj[keep_idx[-1]]) > 0.05:
                    keep_idx.append(idx)
            if len(keep_idx) < 15:
                continue
            files = [files[i] for i in keep_idx]
            hdrs = [hdrs[i] for i in keep_idx]
            positions = positions[keep_idx]
            proj = proj[keep_idx]
            spacing_z, intercept = np.polyfit(np.arange(len(files), dtype=float), proj, 1)
            grid_origin = positions[0] + normal * (intercept - proj[0])
            ps = [float(v) for v in hdrs[0].PixelSpacing]
            r_dim, c_dim = int(hdrs[0].Rows), int(hdrs[0].Columns)
            arr = np.empty((len(files), r_dim, c_dim), dtype=np.float32)
            for z, (fp, hd) in enumerate(zip(files, hdrs)):
                full = pydicom.dcmread(str(fp))
                slope = float(hd.get("RescaleSlope", 1.0))
                inter = float(hd.get("RescaleIntercept", 0.0))
                arr[z] = full.pixel_array.astype(np.float32) * slope + inter
            im = sitk.GetImageFromArray(arr)
            im.SetSpacing((ps[1], ps[0], float(abs(spacing_z))))
            im.SetOrigin(tuple(float(x) for x in grid_origin))
            im.SetDirection(tuple(np.column_stack((row, col, normal)).flatten()))

            # De-identification rule: extract 4-digit year ONLY (strip exact month & day!)
            sdate = str(hdrs[0].get("StudyDate", "") or hdrs[0].get("SeriesDate", "")).strip()
            yr = int(sdate[:4]) if (len(sdate) >= 4 and sdate[:4].isdigit()) else None
            meta = {
                "header0": hdrs[0],
                "matrix_xy": f"{int(r_dim)}x{int(c_dim)}",
                "spacing_xy_mm": round(float(ps[0]), 3),
                "slice_thickness_mm": round(float(abs(spacing_z)), 3),
                "enroll_year": yr,
                "rtstruct_files": rtstruct_files,
            }
            return im, meta
        except Exception as e:
            last_err = e
    raise RuntimeError(f"{modality} 3D volume reconstruction failed: {last_err}")


def rasterize_rtstruct_gtvnx(rtstruct_path, ct_im, roi_keyword=None):
    from matplotlib.path import Path as MplPath
    ds = pydicom.dcmread(str(rtstruct_path))
    roi_map = {int(r.ROINumber): str(r.ROIName).strip() for r in ds.StructureSetROISequence}
    pri_patterns = [roi_keyword.lower()] if roi_keyword else [
        "gtvnx", "gtv_nx", "gtv-nx", "gtvp", "gtv_p", "gtv-p", "p_gtv", "pgtvnx", "gtv_primary", "primary", "gtv"
    ]
    exclude_patterns = ["nd", "ln", "node", "ctv", "ptv", "cord", "stem", "parotid", "eye", "optic", "brain"]

    chosen_num, chosen_name = None, None
    for pat in pri_patterns:
        for num, name in roi_map.items():
            nl = name.lower().replace(" ", "")
            if pat in nl and not any(ex in nl for ex in exclude_patterns):
                chosen_num, chosen_name = num, name
                break
        if chosen_num is not None:
            break
    if chosen_num is None:
        raise ValueError(f"Primary ROI not matched in RTSTRUCT (available: {list(roi_map.values())}); specify --roi_name")

    size_xyz = ct_im.GetSize()
    mask_zyx = np.zeros((size_xyz[2], size_xyz[1], size_xyz[0]), dtype=np.uint8)
    grid_x, grid_y = np.meshgrid(np.arange(size_xyz[0]), np.arange(size_xyz[1]))
    pts_2d = np.column_stack([grid_x.ravel(), grid_y.ravel()])

    for rc in ds.ROIContourSequence:
        if int(rc.ReferencedROINumber) != chosen_num:
            continue
        for cseq in getattr(rc, "ContourSequence", []):
            cdata = np.asarray(cseq.ContourData, dtype=float).reshape(-1, 3)
            if len(cdata) < 3:
                continue
            idxs = np.asarray([ct_im.TransformPhysicalPointToContinuousIndex(tuple(pt)) for pt in cdata])
            z_idx = int(round(float(np.median(idxs[:, 2]))))
            if 0 <= z_idx < size_xyz[2]:
                poly = MplPath(idxs[:, :2])
                inside = poly.contains_points(pts_2d).reshape(size_xyz[1], size_xyz[0])
                mask_zyx[z_idx] ^= inside.astype(np.uint8)

    mk_im = sitk.GetImageFromArray(mask_zyx)
    mk_im.CopyInformation(ct_im)
    return mk_im, chosen_name


def segment_gtvnx_3dnnunet(ct_im, pet_suvbw_im, nnunet_dir):
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    nnunet_dir = Path(nnunet_dir)
    plans = json.loads((nnunet_dir / "plans.json").read_text(encoding="utf-8"))
    ds_json = json.loads((nnunet_dir / "dataset.json").read_text(encoding="utf-8"))
    ckpt_p = nnunet_dir / "checkpoint.pth"
    if not ckpt_p.exists():
        raise FileNotFoundError(f"3D nnU-Net checkpoint not found: {ckpt_p}")

    ct_arr_full = sitk.GetArrayFromImage(ct_im)
    sp_xyz = ct_im.GetSpacing()
    body_z = np.where((ct_arr_full > -500.0).sum(axis=(1, 2)) > 200)[0]
    if len(body_z) > 10:
        z_top = int(body_z.max())
        z_span = int(min(len(ct_arr_full), round(360.0 / max(sp_xyz[2], 0.5))))
        z_low = max(0, z_top - z_span)
        crop_ct = sitk.RegionOfInterest(
            ct_im, [ct_im.GetSize()[0], ct_im.GetSize()[1], int(z_top - z_low + 1)], [0, 0, int(z_low)]
        )
    else:
        crop_ct = ct_im

    c = sitk.GetArrayFromImage(crop_ct).astype(np.float32)
    p = sitk.GetArrayFromImage(sitk.Resample(pet_suvbw_im, crop_ct, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32))
    one = sitk.Image(pet_suvbw_im.GetSize(), sitk.sitkUInt8); one.CopyInformation(pet_suvbw_im); one = one + 1
    cov = sitk.GetArrayFromImage(sitk.Resample(one, crop_ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)) > 0
    support = cov & (c > -500.0) & np.isfinite(p) & (p > 0)
    ref_p99 = float(np.percentile(p[support], 99.0)) if support.sum() >= 500 else float(max(p.max(), 1.0))
    pn = np.log1p(np.clip(p, 0.0, ref_p99 * 5.0) / max(ref_p99, 1e-6)).astype(np.float32)
    pn[~cov] = 0.0
    cn = (np.clip(c, -1000.0, 2000.0) / 1000.0).astype(np.float32)

    pm = PlansManager(plans); cm = pm.get_configuration("3d_fullres")
    ckpt = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    net = nnUNetTrainer.build_network_architecture(pm, cm, 2, 2, enable_deep_supervision=False)
    w_clean = {k: v for k, v in ckpt["network_weights"].items() if k in net.state_dict()}
    net.load_state_dict(w_clean, strict=True); net.eval()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = nnUNetPredictor(
        tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
        perform_everything_on_device=(dev.type == "cuda"), device=dev,
        verbose=False, verbose_preprocessing=False, allow_tqdm=False
    )
    predictor.manual_initialization(net, pm, cm, [w_clean], ds_json, "nnUNetTrainer", None)
    props = {
        "spacing": list(np.abs(crop_ct.GetSpacing()[::-1])),
        "sitk_stuff": {"spacing": list(crop_ct.GetSpacing()), "origin": list(crop_ct.GetOrigin()), "direction": list(crop_ct.GetDirection())},
    }
    pred = np.asarray(predictor.predict_single_npy_array(np.stack([cn, pn]), props, None, None, False))
    crop_mk = sitk.GetImageFromArray(pred.astype(np.uint8)); crop_mk.CopyInformation(crop_ct)
    return sitk.Resample(crop_mk, ct_im, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)


STRUCT6 = ndi.generate_binary_structure(3, 1)


def _build_brain_and_cord_exclusion(ct_neck):
    Z, Y, X = ct_neck.shape
    zz, yy, xx = np.ogrid[:Z, :Y, :X]
    excl = np.zeros_like(ct_neck, dtype=bool)
    bone = ct_neck > 160.0
    struct2d = np.ones((5, 5), dtype=bool)
    for z in range(Z):
        b2 = ndi.binary_closing(bone[z], structure=struct2d, iterations=2)
        filled = ndi.binary_fill_holes(b2)
        interior = filled & (~bone[z])
        if z >= 38:
            excl[z] |= ndi.binary_dilation(interior, iterations=1)
        else:
            canal = interior & (np.arange(Y)[:, None] >= 22) & (np.abs(np.arange(X)[None, :] - 29.5) <= 8)
            excl[z] |= canal
    excl |= (zz >= 51)
    excl |= (zz >= 39) & (yy >= 29)
    excl |= (zz >= 45) & (yy >= 16)
    excl |= (zz < 39) & (np.abs(xx - 29.5) < 5.5)
    excl |= (yy < 13)
    excl |= (yy > 44)
    return excl


def _grid_2mm(center_lps, size=80):
    im = sitk.Image([size, size, size], sitk.sitkFloat32)
    im.SetSpacing([2.0, 2.0, 2.0])
    im.SetOrigin([float(c) - (size - 1) for c in center_lps])
    return im


def extract_locked_15_petct_features_from_images(nat_ct_im, nat_pet_suvbw_im, nat_mask_im=None, local_2mm_dir=None):
    if local_2mm_dir is not None and os.path.exists(os.path.join(local_2mm_dir, "ct_local_2mm.nii.gz")):
        ct_2mm_im = sitk_read_safe(os.path.join(local_2mm_dir, "ct_local_2mm.nii.gz"), sitk.sitkFloat32)
        pt_2mm_im = sitk_read_safe(os.path.join(local_2mm_dir, "pet_identity_local_2mm.nii.gz"), sitk.sitkFloat32)
        mk_2mm_im = sitk_read_safe(os.path.join(local_2mm_dir, "mask_identity_local_2mm.nii.gz"), sitk.sitkUInt8)
    else:
        ct_nat_arr = sitk.GetArrayFromImage(nat_ct_im)
        mk_res = sitk.Resample(nat_mask_im, nat_ct_im, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        m_arr_nat = (sitk.GetArrayFromImage(mk_res) > 0) & (ct_nat_arr >= -150.0) & (ct_nat_arr <= 250.0)
        if int(m_arr_nat.sum()) < 5:
            raise ValueError("Valid soft-tissue voxels in GTVnx < 5; verify spatial alignment between ROI mask and CT.")
        m_nat_clean = sitk.GetImageFromArray(m_arr_nat.astype(np.uint8))
        m_nat_clean.CopyInformation(nat_ct_im)

        zyx = np.argwhere(m_arr_nat)
        mean_zyx = zyx.mean(axis=0)
        center_lps = m_nat_clean.TransformContinuousIndexToPhysicalPoint(
            [float(mean_zyx[2]), float(mean_zyx[1]), float(mean_zyx[0])]
        )
        ref_2mm = _grid_2mm(center_lps, 80)
        ct_2mm_im = sitk.Resample(nat_ct_im, ref_2mm, sitk.Transform(), sitk.sitkLinear, -1024.0, sitk.sitkFloat32)
        pt_2mm_im = sitk.Resample(nat_pet_suvbw_im, ref_2mm, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        m_2mm_raw = sitk.Resample(m_nat_clean, ref_2mm, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)

        ct_a = sitk.GetArrayFromImage(ct_2mm_im)
        m_clean_a = ((sitk.GetArrayFromImage(m_2mm_raw) > 0) & (ct_a >= -150.0) & (ct_a <= 250.0)).astype(np.uint8)
        mk_2mm_im = sitk.GetImageFromArray(m_clean_a)
        mk_2mm_im.CopyInformation(m_2mm_raw)

    ct_loc = sitk.GetArrayFromImage(ct_2mm_im).astype(np.float32)
    suv_loc = np.clip(sitk.GetArrayFromImage(pt_2mm_im).astype(np.float32), 0.0, 80.0)
    mk_loc = sitk.GetArrayFromImage(mk_2mm_im) > 0
    if mk_loc.sum() < 5:
        c0 = ct_loc.shape[0] // 2
        mk_loc[c0 - 2:c0 + 2, c0 - 2:c0 + 2, c0 - 2:c0 + 2] = True

    dil3 = ndi.binary_dilation(mk_loc, structure=STRUCT6, iterations=3)
    bg_mask = (~dil3) & (ct_loc >= 0.0) & (ct_loc <= 90.0)
    if bg_mask.sum() > 100:
        mu_ct = float(np.median(ct_loc[bg_mask]))
        q75, q25 = np.percentile(ct_loc[bg_mask], [75, 25])
        iqr_ct = max(float(q75 - q25), 10.0)
    else:
        mu_ct, iqr_ct = 40.0, 15.0
    dct_sc = ct_loc - mu_ct
    zct_sc = dct_sc / iqr_ct

    dil2 = ndi.binary_dilation(mk_loc, structure=STRUCT6, iterations=2)
    rim = dil2 & (~mk_loc)
    sc_sec_air = float((rim & (ct_loc < -150.0)).sum() / max(int(rim.sum()), 1))

    st = mk_loc & (ct_loc >= -150.0) & (ct_loc <= 150.0)
    if st.sum() < 5:
        st = mk_loc
    sc_zct_std = float(np.std(zct_sc[st]))

    ero1 = ndi.binary_erosion(mk_loc, structure=STRUCT6, iterations=1)
    in_border = mk_loc & (~ero1) & (ct_loc >= -150.0) & (ct_loc <= 150.0)
    sc_inborder_dct_mean = float(np.mean(dct_sc[in_border])) if in_border.sum() > 3 else float(np.mean(dct_sc[st]))
    sc_inborder_dct_std  = float(np.std(dct_sc[in_border])) if in_border.sum() > 3 else float(np.std(dct_sc[st]))

    coords = np.argwhere(mk_loc).astype(np.float64) * 2.0
    if len(coords) > 10:
        evals = np.sort(np.maximum(np.linalg.eigvalsh(np.cov(coords, rowvar=False)), 1e-6))
        sc_shape_flatness = float(np.sqrt(evals[0] / evals[2]))
    else:
        sc_shape_flatness = 0.5

    dist_out_mm = distance_transform_edt(~mk_loc) * 2.0
    ref_shell = (dist_out_mm >= 6.0) & (dist_out_mm <= 14.0) & (ct_loc >= 10.0) & (ct_loc <= 80.0) & (suv_loc > 0)
    if ref_shell.sum() < 30:
        ref_shell = (~mk_loc) & (ct_loc >= -20.0) & (ct_loc <= 100.0) & (suv_loc > 0)
    bg_hu_rad = float(np.median(ct_loc[ref_shell])) if ref_shell.sum() > 0 else 45.0
    sh_out_near = (~mk_loc) & (dist_out_mm <= 2.8) & (ct_loc >= -120.0) & (ct_loc <= 160.0)
    sh_near_dct_mean = float(np.mean((ct_loc - bg_hu_rad)[sh_out_near])) if sh_out_near.sum() >= 3 else 0.0

    vox_suv = suv_loc[mk_loc]
    nx_vol_ml = float(mk_loc.sum() * 0.008)
    nx_suvmax = float(vox_suv.max()) if len(vox_suv) else 0.0
    nx_suvmean = float(vox_suv.mean()) if len(vox_suv) else 0.0
    nx_mtv25 = float(((suv_loc >= 2.5) & mk_loc).sum() * 0.008)
    nx_mtv40 = float(((suv_loc >= 0.40 * nx_suvmax) & mk_loc).sum() * 0.008)
    nx_tlg = float(nx_vol_ml * nx_suvmean)

    zyx_nx = np.argwhere(mk_loc)
    mean_zyx_2mm = zyx_nx.mean(axis=0) if len(zyx_nx) > 0 else np.array([40.0, 40.0, 40.0])
    prim_lps = mk_2mm_im.TransformContinuousIndexToPhysicalPoint(
        [float(mean_zyx_2mm[2]), float(mean_zyx_2mm[1]), float(mean_zyx_2mm[0])]
    )

    neck_ref = sitk.Image([60, 54, 64], sitk.sitkFloat32)
    neck_ref.SetSpacing([3.0, 3.0, 3.0])
    neck_ref.SetOrigin([float(prim_lps[0] - 88.5), float(prim_lps[1] - 75.0), float(prim_lps[2] - 144.0)])

    ct_neck = np.clip(
        sitk.GetArrayFromImage(sitk.Resample(nat_ct_im, neck_ref, sitk.Transform(), sitk.sitkLinear, -1000.0, sitk.sitkFloat32)),
        -300.0, 400.0
    ).astype(np.float16).astype(np.float32)
    suv_neck = np.clip(
        sitk.GetArrayFromImage(sitk.Resample(nat_pet_suvbw_im, neck_ref, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)),
        0.0, 80.0
    ).astype(np.float16).astype(np.float32)
    mk_nx_neck = sitk.GetArrayFromImage(
        sitk.Resample(mk_2mm_im, neck_ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    ) > 0

    zn, yn, xn = np.ogrid[:64, :54, :60]
    nx_buf = ndi.binary_dilation(mk_nx_neck, iterations=2)
    mus_neck = (zn >= 6) & (zn <= 36) & (yn >= 33) & (yn <= 46) & (ct_neck >= 28.0) & (ct_neck <= 68.0) & (~nx_buf) & (suv_neck > 0.1)
    bg_suv = float(np.median(suv_neck[mus_neck])) if mus_neck.sum() >= 10 else 0.90

    excl = _build_brain_and_cord_exclusion(ct_neck)
    suv_thr_nd = max(3.0, min(4.0, 2.6 * bg_suv))
    nd_cand = (
        (zn >= 2) & (zn <= 50) & (~nx_buf) & (~excl)
        & (ct_neck >= -15.0) & (ct_neck <= 130.0) & (suv_neck >= suv_thr_nd)
    )
    lbl_nd, n_nd_raw = ndi.label(nd_cand)
    mk_nd_raw = np.zeros_like(mk_nx_neck, dtype=bool)
    for ci in range(1, n_nd_raw + 1):
        comp = (lbl_nd == ci)
        nvox = int(comp.sum())
        c_max = float(suv_neck[comp].max())
        if nvox >= 10 and c_max >= max(3.5, 3.0 * bg_suv):
            cz, cy, cx = np.argwhere(comp).mean(axis=0)
            if (30 <= cz <= 41) and (13 <= cy <= 22) and (13 <= abs(cx - 29.5) <= 22) and c_max < 4.5:
                continue
            if (35 <= cz <= 44) and (16 <= cy <= 27) and (abs(cx - 29.5) < 9.5) and c_max < 5.5:
                continue
            mk_nd_raw |= comp

    nd_mtv_ml = float(mk_nd_raw.sum() * NECK_VOXEL_ML)
    nd_tlg = float(nd_mtv_ml * suv_neck[mk_nd_raw].mean()) if mk_nd_raw.sum() > 0 else 0.0
    tot_mtv_ml = nx_mtv25 + nd_mtv_ml
    tot_tlg = nx_tlg + nd_tlg
    nd_share_tlg = float(nd_tlg / max(tot_tlg, 0.1))

    sm_reg = (zn >= 8) & (zn <= 38) & (yn >= 33) & (yn <= 45) & (np.abs(xn - 29.5) >= 4) & (np.abs(xn - 29.5) <= 20) & (~mk_nx_neck) & (~mk_nd_raw)
    sm_m = sm_reg & (ct_neck >= -29.0) & (ct_neck <= 120.0)
    if sm_m.sum() >= 30:
        smd_mean_hu = float(np.mean(ct_neck[sm_m]))
        mus_suv_clean = float(np.median(suv_neck[sm_m & (ct_neck >= 30.0) & (suv_neck > 0.1)])) if (sm_m & (ct_neck >= 30.0) & (suv_neck > 0.1)).sum() >= 10 else 0.90
    else:
        smd_mean_hu, mus_suv_clean = 42.0, 0.90

    nd_clean_cand = mk_nd_raw & (suv_neck >= max(STAGE2_SUV_FLOOR, 3.8 * mus_suv_clean))
    lbl_c, n_c = ndi.label(nd_clean_cand)
    mk_nd_clean = np.zeros_like(mk_nx_neck, dtype=bool)
    nx_pts = np.argwhere(mk_nx_neck) * 3.0 if mk_nx_neck.sum() > 0 else np.array([[144.0, 75.0, 88.5]])
    all_extreme_pts = [nx_pts[::max(1, len(nx_pts) // 40)]]

    for ci in range(1, n_c + 1):
        comp = (lbl_c == ci)
        if int(comp.sum()) >= 8 and float(suv_neck[comp].max()) >= max(4.5, 4.2 * mus_suv_clean):
            mk_nd_clean |= comp
            pts_mm = np.argwhere(comp) * 3.0
            all_extreme_pts.append(pts_mm[::max(1, len(pts_mm) // 25)])

    pts_cat = np.vstack(all_extreme_pts)
    dmax_voxel_mm = float(pdist(pts_cat).max()) if len(pts_cat) >= 2 else 0.0
    lower_mask = mk_nd_clean & (zn <= 26)
    nd_lower_neck_mtv = float(lower_mask.sum() * NECK_VOXEL_ML)
    nd_lower_neck_tlg = float(nd_lower_neck_mtv * suv_neck[lower_mask].mean()) if lower_mask.sum() > 0 else 0.0
    nd_lower_neck_log_tlg = float(math.log1p(nd_lower_neck_tlg))
    mtv_suv4 = float(((suv_neck >= 4.0) & (mk_nx_neck | mk_nd_raw)).sum() * NECK_VOXEL_ML)

    return {
        "nx_suvmax": round(nx_suvmax, 4),
        "nx_mtv25": round(nx_mtv25, 4),
        "nx_mtv40": round(nx_mtv40, 4),
        "tot_mtv_ml": round(tot_mtv_ml, 4),
        "tot_log_mtv": round(math.log1p(tot_mtv_ml), 6),
        "mtv_suv4": round(mtv_suv4, 4),
        "log_mtv4": round(math.log1p(mtv_suv4), 6),
        "sc_inborder_dct_mean": round(sc_inborder_dct_mean, 4),
        "sc_zct_std": round(sc_zct_std, 5),
        "sc_sec_air": round(sc_sec_air, 5),
        "sc_shape_flatness": round(sc_shape_flatness, 5),
        "nd_share_tlg": round(nd_share_tlg, 5),
        "sc_inborder_dct_std": round(sc_inborder_dct_std, 4),
        "dmax_voxel_mm": round(dmax_voxel_mm, 3),
        "nd_lower_neck_log_tlg": round(nd_lower_neck_log_tlg, 6),
        "sh_near_dct_mean": round(sh_near_dct_mean, 4),
        "smd_mean_hu": round(smd_mean_hu, 4),
    }


def process_subject_folder(pdir, fallback_wt=None, fallback_dose=None, nnunet_dir=None, roi_name=None, qc_dir=None):
    pdir = Path(pdir)
    nii_files = list(pdir.glob("*.nii")) + list(pdir.glob("*.nii.gz"))
    ct_nii = [f for f in nii_files if any(k in f.name.lower() for k in ["ct_hu", "ct.", "ct_"]) and "mask" not in f.name.lower()]
    pt_nii = [f for f in nii_files if any(k in f.name.lower() for k in ["pet", "suv", "pt."]) and "mask" not in f.name.lower()]
    mk_nii = [f for f in nii_files if any(k in f.name.lower() for k in ["mask", "gtv", "roi", "seg", "label"])]

    meta_out = {
        "is_SUVbw_verified": 1,
        "pet_matrix_xy": None,
        "pet_spacing_xy_mm": None,
        "pet_slice_thickness_mm": None,
        "enroll_year": None,
        "seg_source": "",
    }

    if ct_nii and pt_nii:
        ct_im = sitk_read_safe(str(ct_nii[0]), sitk.sitkFloat32)
        pet_im = sitk_read_safe(str(pt_nii[0]), sitk.sitkFloat32)
        meta_out["pet_matrix_xy"] = f"{int(pet_im.GetSize()[0])}x{int(pet_im.GetSize()[1])}"
        meta_out["pet_spacing_xy_mm"] = round(float(pet_im.GetSpacing()[0]), 3)
        meta_out["pet_slice_thickness_mm"] = round(float(pet_im.GetSpacing()[2]), 3)
        rtstructs = list(pdir.rglob("*RTSTRUCT*.dcm"))
    else:
        ct_im, ct_meta = load_dicom_series_from_folder(pdir, "CT")
        pet_raw_im, pt_meta = load_dicom_series_from_folder(pdir, "PT")
        fac, is_ver, src_note = compute_dicom_suvbw_factor(pt_meta["header0"], fallback_wt, fallback_dose)
        if fac is None:
            raise ValueError(
                f"Subject {pdir.name} PET DICOM lacks weight/dose tags ({src_note}); populate local_wt_kg_if_no_dicom and local_dose_mbq_if_no_dicom."
            )
        pet_im = sitk.Cast(pet_raw_im, sitk.sitkFloat32) * float(fac)
        meta_out.update({
            "is_SUVbw_verified": int(is_ver),
            "pet_matrix_xy": pt_meta["matrix_xy"],
            "pet_spacing_xy_mm": pt_meta["spacing_xy_mm"],
            "pet_slice_thickness_mm": pt_meta["slice_thickness_mm"],
            "enroll_year": pt_meta["enroll_year"] or ct_meta["enroll_year"],
        })
        rtstructs = pt_meta["rtstruct_files"] or ct_meta["rtstruct_files"]

    if mk_nii:
        mask_im = sitk_read_safe(str(mk_nii[0]), sitk.sitkUInt8)
        meta_out["seg_source"] = f"NIfTI_mask:{mk_nii[0].name}"
    elif rtstructs:
        mask_im, rname = rasterize_rtstruct_gtvnx(rtstructs[0], ct_im, roi_keyword=roi_name)
        meta_out["seg_source"] = f"RTSTRUCT:{rname}"
    elif nnunet_dir:
        mask_im = segment_gtvnx_3dnnunet(ct_im, pet_im, nnunet_dir)
        meta_out["seg_source"] = "Auto_3D_nnUNet_v2.8.1"
        if qc_dir:
            Path(qc_dir).mkdir(parents=True, exist_ok=True)
            sitk_write_safe(mask_im, str(Path(qc_dir) / f"{pdir.name}_auto_gtvnx_mask.nii.gz"), True)
    else:
        raise FileNotFoundError(
            f"Subject {pdir.name}: no primary tumour mask (mask.nii.gz or RTSTRUCT.dcm) found and --nnunet_dir not specified."
        )

    feats = extract_locked_15_petct_features_from_images(ct_im, pet_im, mask_im)
    return {**meta_out, **feats}


def read_cohort_b_rows_from_crf(excel_path, sheet_name="02_Subject_Level_CRF", header_row=3, data_start_row=6):
    """Reads participating-site (COHORT-B) entries while strictly protecting COHORT-A (SITE-01) benchmark rows."""
    wb = openpyxl.load_workbook(excel_path, data_only=True)
    if sheet_name not in wb.sheetnames:
        for cand in wb.sheetnames:
            if "CRF" in cand or "Subject" in cand:
                sheet_name = cand
                break
        else:
            sheet_name = wb.sheetnames[0]
    ws = wb[sheet_name]
    headers = [ws.cell(header_row, c).value for c in range(1, ws.max_column + 1)]
    sid_col_i = headers.index("subject_id") + 1
    coh_col_i = (headers.index("cohort_code") + 1) if "cohort_code" in headers else None
    site_col_i = (headers.index("site_id") + 1) if "site_id" in headers else None

    rows, excel_row_nums = [], []
    for r in range(data_start_row, ws.max_row + 1):
        sid = ws.cell(r, sid_col_i).value
        if sid is None or str(sid).strip() == "" or "▼" in str(sid):
            continue
        coh_v = str(ws.cell(r, coh_col_i).value or "").strip().upper() if coh_col_i else ""
        site_v = str(ws.cell(r, site_col_i).value or "").strip().upper() if site_col_i else ""
        if coh_v == "COHORT-A" or site_v == "SITE-01" or str(sid).strip().upper().startswith("S01-"):
            continue
        row_dict = {h: ws.cell(r, ci + 1).value for ci, h in enumerate(headers) if h}
        rows.append(row_dict)
        excel_row_nums.append(r)
    return pd.DataFrame(rows), excel_row_nums, headers, sheet_name


def write_results_back_to_crf(excel_path, sheet_name, header_row, excel_row_nums, merged_df, update_cols, clear_local_fallbacks=True):
    wb = openpyxl.load_workbook(excel_path)
    ws = wb[sheet_name]
    headers = [ws.cell(header_row, c).value for c in range(1, ws.max_column + 1)]
    col_idx = {h: i + 1 for i, h in enumerate(headers) if h}
    for r_num, (_, r_ser) in zip(excel_row_nums, merged_df.iterrows()):
        for col in update_cols:
            if col in col_idx and col in r_ser and pd.notna(r_ser[col]) and str(r_ser[col]) != "":
                ws.cell(r_num, col_idx[col], r_ser[col])
        # Scrub local biometric fallback inputs after SUVbw calibration so weight/dose are never transmitted
        if clear_local_fallbacks:
            for fb_col in ("local_wt_kg_if_no_dicom", "local_dose_mbq_if_no_dicom"):
                if fb_col in col_idx:
                    ws.cell(r_num, col_idx[fb_col]).value = None
    wb.save(excel_path)


def main():
    ap = argparse.ArgumentParser(description="Multi-Centre NPC PET/CT Local De-identified Feature & Blind Scoring Pipeline")
    ap.add_argument("--excel_path", required=True, help="Path to Multi-Centre CRF .xlsx")
    ap.add_argument("--image_root", default=None, help="Local root folder containing per-subject baseline PET/CT subfolders")
    ap.add_argument("--params_json", default=os.path.join(os.path.dirname(__file__), "locked_model_parameters.json"),
                    help="Path to locked model parameters JSON (defaults to locked_model_parameters.json)")
    ap.add_argument("--nnunet_dir", default=None, help="Optional: directory containing 3D nnU-Net plans.json, dataset.json, checkpoint.pth")
    ap.add_argument("--roi_name", default=None, help="Optional: primary ROI name keyword when rasterizing RTSTRUCT")
    ap.add_argument("--only_predict_excel", action="store_true", help="Recompute blind predictions from pre-populated feature columns only")
    ap.add_argument("--strict_tlg", action="store_true", help="Stop on failed extraction or TLG checks before updating the CRF")
    ap.add_argument("--output_dir", default=None, help="Local directory for blind prediction hash certificate and QC log")
    args = ap.parse_args()

    out_dir = Path(args.output_dir) if args.output_dir else Path(args.excel_path).resolve().parent / "local_blind_certificates"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Verifying locked model parameters: {args.params_json}")
    if os.path.exists(args.params_json):
        b_hash = sha256_file(args.params_json)
        with open(args.params_json, "r", encoding="utf-8") as f:
            params = json.load(f)
    else:
        params = LOCKED_PARAMS_V2
        b_hash = hashlib.sha256(json.dumps(params, sort_keys=True).encode("utf-8")).hexdigest()
    print(f"      Parameters SHA-256 : {b_hash}")

    df_cb, row_nums, headers, sname = read_cohort_b_rows_from_crf(args.excel_path)
    if len(df_cb) == 0:
        print("[INFO] No COHORT-B subject entries detected (populate Rows 318+ with subject_id before running).")
        sys.exit(1)
    print(f"[2/4] Loaded COHORT-B participating-site subjects from {sname}: N = {len(df_cb)} (SITE-01 rows protected)")

    feat_update_cols = [
        "enroll_year", "is_SUVbw_verified", "pet_matrix_xy", "pet_spacing_xy_mm", "pet_slice_thickness_mm",
        "nx_suvmax", "nx_mtv25", "nx_mtv40", "tot_mtv_ml", "tot_log_mtv", "mtv_suv4", "log_mtv4",
        "sc_inborder_dct_mean", "sc_zct_std", "sc_sec_air", "sc_shape_flatness", "nd_share_tlg",
        "sc_inborder_dct_std", "dmax_voxel_mm", "nd_lower_neck_log_tlg", "sh_near_dct_mean", "smd_mean_hu",
    ]

    if not args.only_predict_excel:
        if not args.image_root:
            raise ValueError("--image_root is required unless --only_predict_excel is set.")
        img_root = Path(args.image_root)
        qc_log = []
        print(f"[3/4] Extracting de-identified 3D PET/CT biomarkers locally for {len(df_cb)} subjects...")
        for idx, r in df_cb.iterrows():
            sid = str(r["subject_id"]).strip()
            pdir = img_root / sid
            try:
                res = process_subject_folder(
                    pdir,
                    fallback_wt=r.get("local_wt_kg_if_no_dicom"),
                    fallback_dose=r.get("local_dose_mbq_if_no_dicom"),
                    nnunet_dir=args.nnunet_dir,
                    roi_name=args.roi_name,
                    qc_dir=out_dir / "local_masks_qc_do_not_transmit",
                )
                for k, v in res.items():
                    if k in feat_update_cols and (v is not None and str(v) != ""):
                        if k == "enroll_year" and pd.notna(r.get(k)) and str(r.get(k)).strip() != "":
                            continue
                        df_cb.at[idx, k] = v
                qc_log.append({"subject_id": sid, "status": "OK", "seg_source": res["seg_source"], "nx_suvmax": res["nx_suvmax"]})
                print(f"      [{idx+1}/{len(df_cb)}] {sid}: OK ({res['seg_source']}, SUVmax={res['nx_suvmax']:.2f}, TMTV={res['tot_mtv_ml']:.2f} mL)")
            except Exception as e:
                qc_log.append({"subject_id": sid, "status": f"FAILED: {e}", "seg_source": "", "nx_suvmax": np.nan})
                print(f"      [{idx+1}/{len(df_cb)}] {sid}: [FAILED] {e}")
        pd.DataFrame(qc_log).to_csv(out_dir / "local_extraction_qc_log.csv", index=False, encoding="utf-8-sig")
        failures = sum(entry["status"] != "OK" for entry in qc_log)
        if failures:
            message = f"Extraction failed for {failures} rows. Check the local QC log for missing or stale features."
            if args.strict_tlg:
                raise ValueError(message)
            warnings.warn(message, RuntimeWarning)
    else:
        print("[3/4] Skipping image extraction (--only_predict_excel); executing strict blind model scoring...")

    pred_df = compute_blind_predictions_df(params, df_cb, strict_tlg=args.strict_tlg)
    pred_csv = out_dir / "cohort_b_blind_predictions_v2.csv"
    pred_df.to_csv(pred_csv, index=False, encoding="utf-8-sig")
    p_hash = sha256_file(pred_csv)
    sha_path = out_dir / "cohort_b_blind_predictions_v2.sha256"
    with open(sha_path, "w", encoding="utf-8") as f:
        f.write(f"{p_hash}  {pred_csv.name}\n{b_hash}  {os.path.basename(args.params_json)}\n")

    pred_cols = [c for c in pred_df.columns if c not in ("subject_id", "site_id")]
    for c in pred_cols:
        df_cb[c] = pred_df[c].values

    d_der = derive_model_columns(df_cb)
    df_cb["EBV_DNA_log10"] = np.round(d_der["EBV_DNA_log10"], 5)
    if "prim_pre_mm" in df_cb.columns and "prim_post_mm" in df_cb.columns:
        pre_v = pd.to_numeric(df_cb["prim_pre_mm"], errors="coerce")
        post_v = pd.to_numeric(df_cb["prim_post_mm"], errors="coerce")
        valid_m = pre_v.notna() & post_v.notna() & (pre_v > 0)
        df_cb.loc[valid_m, "prim_shrink_rate"] = np.round((pre_v[valid_m] - post_v[valid_m]) / pre_v[valid_m], 5)
        df_cb.loc[valid_m, "prim_shrink50"] = (df_cb.loc[valid_m, "prim_shrink_rate"] >= 0.50 - 1e-9).astype(int)

    all_write_cols = ["EBV_DNA_log10", "prim_shrink_rate", "prim_shrink50"] + feat_update_cols + pred_cols
    write_results_back_to_crf(args.excel_path, sname, 3, row_nums, df_cb, all_write_cols, clear_local_fallbacks=True)

    print(f"[4/4] Completed! De-identified CRF updated: {args.excel_path}")
    print(f"      Blind Prediction SHA-256 : {p_hash} ({sha_path})")


if __name__ == "__main__":
    main()

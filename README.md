# Pretreatment [¹⁸F]FDG PET/CT Tumour–Airway Interface Score in Nasopharyngeal Carcinoma

Official model-scoring, feature-extraction and statistical evaluation code for the multicentre study:

> **A pretreatment [¹⁸F]FDG PET/CT tumour–airway interface score for predicting induction chemoimmunotherapy response in nasopharyngeal carcinoma: a multicentre study**

## Repository Contents

| File | Description |
|---|---|
| `recompute_npc_petct_models_v2_prelock.py` | Standalone deterministic scoring script containing the exact locked Centre 1 preprocessing medians, IQRs, fixed signs, logistic response coefficients, Cox ridge coefficients, 36-month Breslow baseline survival values and operating thresholds (Online Resource 1, Table S6). |
| `locked_model_parameters.json` | Machine-readable manifest of all locked aggregate model constants (contains zero patient-level data). |
| `run_site_petct_feature_pipeline.py` | End-to-end automated feature-extraction and locked blind-scoring pipeline from staging [¹⁸F]FDG PET/CT (SUVbw verification, 2.0-mm nasopharyngeal & 3.0-mm neck resampling, local soft-tissue CT referencing, air/bone masking, interface/morphology/two-stage cervical nodal glycolysis features and deterministic v2 scoring via `locked_model_parameters.json`). |
| `surv_helpers.py` | Statistical helper routines for paired DeLong AUC comparisons, Harrell's C-index, IPCW time-dependent ROC/AUC at 36 months, Kaplan–Meier estimation and univariable/multivariable Cox regression. |
| `nnunet_config/` | Frozen two-channel 3D residual-encoder `nnU-Net v2.8.1` configuration (`dataset.json`, `plans.json`) for automated primary nasopharyngeal tumour segmentation. |

## Model Architecture Summary

### Interface Score (Early Non-Response, RECIST 1.1 Stable Disease)
Five features extracted automatically from staging [¹⁸F]FDG PET/CT are centred on their locked development medians, scaled by development IQRs, winsorised at ±4 IQRs, oriented by fixed signs, averaged with equal weights (1/5 each) and z-standardised:

1. **Inner-border ΔCT mean** (`sc_inborder_dct_mean`, `+`): Mean soft-tissue-referenced CT attenuation (HU) within the 2.0-mm inner tumour shell (`−150` to `+150` HU).
2. **Airway contact fraction** (`sc_sec_air`, `−`): Fraction of the 4.0-mm peritumoural rim bordering pharyngeal air (`< −150` HU).
3. **Intratumoural ΔCT s.d.** (`sc_zct_std`, `−`): Standard deviation of background-IQR-standardised CT intensity (`Z_CT`) inside the tumour (`−150` to `+150` HU).
4. **3D flatness** (`sc_shape_flatness`, `+`): IBSI morphological feature `N17B` (ratio of least to major principal axis).
5. **Nodal TLG share** (`nd_share_tlg`, `−`): Cervical supra-threshold nodal TLG divided by `(primary + nodal TLG)`.

The interface score enters a univariable logistic regression with a single fitted slope (β1 = 1.1023, intercept β0 = −2.3626). Online Resource 1, Table S6 gives rounded values. Use the full coefficients and threshold from `locked_model_parameters.json` for calculations.

High risk means predicted SD probability **≥ 0.09159671080335709** (`sd_threshold_pet_sens85_buffer`). A probability exactly at the threshold is high risk. The values 0.0916 and 9.2% are for display only.

### Companion Whole-Neck Prognostic Score (Progression-Free Survival)
Five whole-neck features (`tot_log_mtv` `+`, `dmax_voxel_mm` `+`, `nd_lower_neck_log_tlg` `+`, `sh_near_dct_mean` `+`, `smd_mean_hu` `−`) are standardised and combined with equal weights (`1/5` each), then entered into a ridge-penalised Cox model alongside the standardised clinical linear predictor (AJCC stage IVA and `log10` baseline EBV DNA; `β = [0.3609, 0.4508]`, 36-month Breslow baseline survival `S0(36m) = 0.9282`, upper-tertile cut-off `≥ 0.3273`).

### Cervical Supra-Threshold Uptake Segmentation (Online Resource 1, Supplementary Methods S2)
On the 3.0-mm isotropic neck grid (`0.027 mL/voxel`), after excluding the brain, spinal canal and a 6.0-mm buffer around the primary tumour, a two-stage adaptive threshold referenced to neck skeletal muscle is applied:
- **Stage 1 (`tot_mtv_ml`, `nd_share_tlg`)**: soft-tissue voxels (`−15` to `+130` HU) with `SUVbw ≥ max(3.0, min(4.0, 2.6 × median posterior-neck muscle SUVbw))`, retaining connected clusters `≥ 0.27 mL` (`≥ 10` voxels) with peak `SUVmax ≥ max(3.5, 3.0 × median muscle SUVbw)` and automated low-intensity suppression of parotid/submandibular (`SUVmax < 4.5`) and tonsillar/oropharyngeal (`SUVmax < 5.5`) zones.
- **Stage 2 (`dmax_voxel_mm`, `nd_lower_neck_log_tlg`)**: nested within Stage 1 at `SUVbw ≥ max(4.0, 3.8 × median paraspinal muscle SUVbw)`, retaining clusters `≥ 0.22 mL` (`≥ 8` voxels) with peak `SUVmax ≥ max(4.5, 4.2 × median paraspinal muscle SUVbw)`; lower-neck voxels are those `≥ 66 mm` (`≥ 22` axial 3.0-mm slices) inferior to the primary-tumour centroid.

## Quick Start

### 1. Environment
Tested in Python 3.13 (compatible with Python 3.10+):
```bash
pip install -r requirements.txt
```

### 2. Recompute Locked Model Predictions from Extracted Features
```bash
python recompute_npc_petct_models_v2_prelock.py \
    --input_xlsx path/to/deidentified_features.xlsx \
    --sheet_name External_Validation \
    --output_csv scored_cohort.csv
```

### 3. Extract Quantitative Features from Staging [¹⁸F]FDG PET/CT
```bash
python run_site_petct_feature_pipeline.py --help
```

### 4. Check TLG features before scoring
Both scoring commands check the TLG inputs before preprocessing. Add `--strict_tlg` to stop on a failed check before writing predictions or updating the CRF. The site pipeline also stops on extraction failure in strict mode. By default, warnings identify the affected columns and up to ten row positions, counting from the first input record. Review flagged records against the source images, extraction settings and units. The checks leave the feature values intact. In warning mode the existing preprocessing still imputes missing inputs with the development medians.

- `nd_share_tlg` must be finite and in [0, 1].
- `nd_lower_neck_log_tlg` stores `log1p(lower-neck TLG)`. An empty mask gives zero. A nonempty mask includes at least one 3 mm isotropic voxel (0.027 mL) with SUVbw ≥ 4.0. The minimum positive TLG is therefore 0.108. The check allows for the six decimal places used to export this log-transformed feature. A retained cluster can cross the lower-neck boundary, leaving just one voxel inside it.

### 5. Audit saved predictions
The site pipeline preserves full prediction precision in CSV files. Read these files with `pd.read_csv(path, float_precision="round_trip")` to preserve values exactly at the threshold. Use the original prediction CSV for this check. Rounding in older exports or a spreadsheet can discard precision that cannot be restored on import.

```bash
python recompute_npc_petct_models_v2_prelock.py --audit_csv predictions.csv
```

The audit reads either `oof_sd_PET_Eq5` (out-of-fold predictions) or `prob_SD_PET_Primary_v2` (model predictions). It checks the corresponding saved flag when available and reports aggregate counts. If `has_post_induction_eval` is present, only rows marked 1 are included. Binary `SD` labels enable the confusion matrix. This command does not refit the model or write any files.

Run the synthetic regression tests with `python -m unittest discover -s tests -v`.

## Data Availability & Privacy
No patient-level imaging or clinical data are included in this repository. De-identified patient-level feature tables and audit files are available from the corresponding author upon reasonable request subject to institutional approval.

## License
Released under the MIT License (see `LICENSE`).

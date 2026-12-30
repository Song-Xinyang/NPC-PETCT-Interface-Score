"""Regression checks for the published models, using synthetic inputs only."""
import io
import json
import math
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from recompute_npc_petct_models_v2_prelock import (
    LOCKED_PARAMS_V2, audit_sd_csv, score_locked_v2, sd_high_risk, validate_tlg_features,
)
from run_site_petct_feature_pipeline import compute_blind_predictions_df


class ThresholdTests(unittest.TestCase):
    def setUp(self):
        manifest = Path(__file__).resolve().parents[1] / "locked_model_parameters.json"
        self.params = json.loads(manifest.read_text(encoding="utf-8"))
        cut = self.params["sd_threshold_pet_sens85_buffer"]
        self.p = [np.nextafter(cut, 0), cut, np.nextafter(cut, 1)]

    def test_exact_inclusive_cutoff_and_manifest(self):
        self.assertEqual(self.params, LOCKED_PARAMS_V2)
        np.testing.assert_array_equal(sd_high_risk(self.p), [False, True, True])
        for bad in (np.nan, np.inf, -0.01, 1.01):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                sd_high_risk([bad])

    def test_oof_csv_round_trip(self):
        df = pd.DataFrame({"oof_sd_PET_Eq5": self.p, "oof_sd_high_risk_flag": [0, 1, 1],
                           "SD": [0, 1, 0]})
        result = audit_sd_csv(io.StringIO(df.to_csv(index=False)))
        self.assertEqual(result, dict(n=3, high=2, low=1, tp=1, fn=0, tn=1, fp=1))
        df.loc[1, "oof_sd_high_risk_flag"] = 0
        with self.assertRaisesRegex(ValueError, "disagree"):
            audit_sd_csv(io.StringIO(df.to_csv(index=False)))

    def test_external_csv_respects_mri_eligibility(self):
        df = pd.DataFrame({"prob_SD_PET_Primary_v2": self.p, "SD_HighRisk_Flag_v2": [0, 1, 1],
                           "has_post_induction_eval": [1, 1, 0], "SD": [1, 1, -1]})
        self.assertEqual(audit_sd_csv(io.StringIO(df.to_csv(index=False))),
                         dict(n=2, high=1, low=1, tp=1, fn=1, tn=0, fp=0))

    def test_blind_export_retains_the_model_probability(self):
        raw = pd.DataFrame([dict(AJCC_stage=3, T_stage=3, N_stage=2, Sex=1,
                                 EBV_DNA_log10=3.0, nx_mtv25=8.0, tot_mtv_ml=10.0,
                                 nd_lower_neck_log_tlg=0.0, nd_share_tlg=0.25)])
        direct = score_locked_v2(raw, strict_tlg=True)
        blind = compute_blind_predictions_df(self.params, raw, strict_tlg=True)
        pd.testing.assert_frame_equal(blind[direct.columns], direct, check_exact=True)
        self.assertEqual(audit_sd_csv(io.StringIO(blind.to_csv(index=False)))["n"], 1)


class TLGTests(unittest.TestCase):
    def test_zero_and_one_voxel_are_valid(self):
        minimum = math.log1p(0.027 * 4.0)
        df = pd.DataFrame({"nd_lower_neck_log_tlg": [0, minimum, round(minimum, 6)],
                           "nd_share_tlg": [0, 0.25, 1]})
        validate_tlg_features(df, strict=True)

    def test_warning_preserves_the_input_and_strict_mode_stops(self):
        df = pd.DataFrame({"nd_lower_neck_log_tlg": [math.log1p(0.05)], "nd_share_tlg": [0.4]})
        original = df.copy()
        with self.assertWarnsRegex(RuntimeWarning, "single-voxel minimum"):
            validate_tlg_features(df)
        pd.testing.assert_frame_equal(df, original)
        with self.assertRaisesRegex(ValueError, "nd_lower_neck_log_tlg"):
            score_locked_v2(df, strict_tlg=True)

    def test_malformed_values_and_missing_columns(self):
        for col in ("nd_share_tlg", "nd_lower_neck_log_tlg"):
            for bad in (None, "unknown", np.nan, np.inf, -0.1):
                df = pd.DataFrame({"nd_lower_neck_log_tlg": [0], "nd_share_tlg": [0]})
                df[col] = [bad]
                with self.subTest(column=col, value=bad), self.assertRaisesRegex(ValueError, col):
                    validate_tlg_features(df, strict=True)
        with self.assertRaisesRegex(ValueError, "missing column"):
            validate_tlg_features(pd.DataFrame(), strict=True)
        with self.assertRaisesRegex(ValueError, "outside"):
            validate_tlg_features(pd.DataFrame({"nd_lower_neck_log_tlg": [1], "nd_share_tlg": [1.2]}),
                                  strict=True)


if __name__ == "__main__":
    unittest.main()

import unittest

from evaluate_phyrc import ablation_controls
from run_phyrc_ablation_5seed import DATASETS, VARIANTS, checkpoint, full_result_paths


class IndianPinesAblationTest(unittest.TestCase):
    def test_paper_facing_variants_are_queued(self):
        self.assertIn("no_cfdc", VARIANTS)
        self.assertIn("no_rcjd", VARIANTS)

    def test_no_cfdc_disables_both_calibration_components(self):
        controls = ablation_controls("no_cfdc")
        self.assertFalse(controls["cross_fitting"])
        self.assertFalse(controls["dual_evidence"])
        self.assertIsNone(controls["fixed_decoder"])

    def test_no_rcjd_uses_the_predefined_fixed_decoder(self):
        controls = ablation_controls("no_rcjd")
        self.assertTrue(controls["cross_fitting"])
        self.assertTrue(controls["dual_evidence"])
        self.assertEqual(controls["fixed_decoder"], {
            "mode": "rcjd", "temperature": 1.0,
            "risk_weight": 1.0, "unseen_prior": 0.0,
        })

    def test_indian_pines_uses_submission_backbones_and_full_rows(self):
        self.assertIn("indian_pines", DATASETS)
        self.assertTrue(str(checkpoint("indian_pines", 42, 3)).endswith("recent_baselines\\backbones\\single\\indian_pines\\seed42\\backbone_s3.pt"))
        self.assertTrue(str(checkpoint("indian_pines", 43, 3)).endswith("recent_baselines\\backbones\\single\\indian_pines\\seed43\\backbone_s3.pt"))
        paths = full_result_paths("indian_pines", 43)
        self.assertEqual(len(paths), 16)
        self.assertTrue(str(paths[0]).endswith("phyrc_s1.json"))
        self.assertTrue(str(paths[-1]).endswith("phyrc_s16.json"))


if __name__ == "__main__":
    unittest.main()

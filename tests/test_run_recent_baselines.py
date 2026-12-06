import unittest


class RecentBaselineRunnerTests(unittest.TestCase):
    def test_manifest_uses_three_paper_datasets_and_shares_backbones(self):
        from run_recent_baselines import build_manifest

        manifest = build_manifest()

        self.assertEqual(set(manifest["datasets"]), {"paviau", "houston", "indian_pines"})
        self.assertEqual(manifest["methods"], ["ce_gzsl", "dgz", "genzsl"])
        self.assertEqual(len(manifest["single_backbones"]), 200)
        self.assertEqual(len(manifest["single_evaluations"]), 600)
        self.assertEqual(len(manifest["multi_backbones"]), 15)
        self.assertEqual(len(manifest["multi_evaluations"]), 45)
        self.assertTrue(all(job["strict_inductive"] for job in manifest["single_evaluations"]))


if __name__ == "__main__":
    unittest.main()

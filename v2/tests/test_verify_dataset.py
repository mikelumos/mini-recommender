import json, os, subprocess, sys, unittest
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")

class TestV2Dataset(unittest.TestCase):
    def test_summary_exists_and_matches_official(self):
        p = os.path.join(ROOT, "v2/data/dataset_summary.json")
        self.assertTrue(os.path.exists(p), "先跑 v2/scripts/verify_dataset.py")
        s = json.load(open(p, encoding="utf-8"))
        self.assertTrue(s["counts_match_official_readme"])
        self.assertEqual(s["counts"]["ratings"], 100836)
        self.assertEqual(s["counts"]["users"], 610)
        self.assertEqual(len(s["zip_sha256"]), 64)

    def test_verify_script_reruns_clean(self):
        r = subprocess.run([sys.executable, "v2/scripts/verify_dataset.py"],
                           cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("VERIFY PASSED", r.stdout)

    def test_raw_data_gitignored(self):
        gi = open(os.path.join(ROOT, ".gitignore"), encoding="utf-8").read()
        self.assertIn("v2/data/*.zip", gi)
        self.assertIn("v2/data/ml-latest-small/", gi)

if __name__ == "__main__":
    unittest.main()

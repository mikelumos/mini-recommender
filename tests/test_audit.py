"""切片 10 审计测试：干净夹具通过，篡改数字/链接/版本/旧数都判失败。"""

import json
import tempfile
import unittest
from pathlib import Path

from mini_recommender.audit import audit, count_tests


def make_root(tmp: str) -> Path:
    root = Path(tmp)
    (root / "docs").mkdir(parents=True)
    (root / "src/mini_recommender").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "data/processed").mkdir(parents=True)
    (root / "src/mini_recommender/__init__.py").write_text(
        '__version__ = "1.0.0"\n', encoding="utf-8")
    (root / "tests/test_x.py").write_text(
        "def test_one():\n    pass\n", encoding="utf-8")
    (root / "data/processed/evaluation_summary.json").write_text(json.dumps({
        "test_metrics": {
            "popularity": {"ndcg@10": 0.196891},
            "rrf_fusion": {"ndcg@10": 0.192104},
            "logreg_ranking": {"ndcg@10": 0.198544}}}), encoding="utf-8")
    (root / "data/processed/cold_start_summary.json").write_text(json.dumps({
        "segments": {"new_user": {"ndcg@10": {"mean": 0.358034}}}}),
        encoding="utf-8")
    (root / "docs/guide.md").write_text("# guide\n", encoding="utf-8")
    (root / "README.md").write_text(
        "# Mini v1.0.0\n合成数据声明。1 个测试。\n"
        "热门 0.1969 RRF 0.1921 逻辑回归 0.1985 冷启动 0.3580\n"
        "[导读](docs/guide.md)\n", encoding="utf-8")
    (root / "CHANGELOG.md").write_text("## [1.0.0]\n", encoding="utf-8")
    (root / "LICENSE").write_text(
        "MIT License\nCopyright (c) 2026 mikelumos\n", encoding="utf-8")
    return root


class TestAudit(unittest.TestCase):
    def test_clean_fixture_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            self.assertEqual(count_tests(root), 1)
            self.assertEqual(audit(root), [])

    def test_broken_link_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            (root / "docs/guide.md").unlink()
            self.assertTrue(any("broken link" in f for f in audit(root)))

    def test_stale_headline_number_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            readme = root / "README.md"
            readme.write_text(readme.read_text(encoding="utf-8")
                              .replace("0.1985", "0.2100"), encoding="utf-8")
            self.assertTrue(any("headline number" in f
                                for f in audit(root)))

    def test_version_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            (root / "CHANGELOG.md").write_text("## [0.9.0]\n",
                                               encoding="utf-8")
            self.assertTrue(any("CHANGELOG" in f for f in audit(root)))

    def test_stale_cold_start_number_fails_but_correction_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            guide = root / "docs/guide.md"
            guide.write_text("new_user NDCG@10=0.3542\n", encoding="utf-8")
            self.assertTrue(any("stale number" in f for f in audit(root)))
            guide.write_text("both_new 曾报 0.0337，已更正为 0.0000\n",
                             encoding="utf-8")
            self.assertEqual(audit(root), [])


if __name__ == "__main__":
    unittest.main()

"""切片 9 复现校验测试：manifest 三类产物、篡改/缺失/多余都判失败。"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from mini_recommender.reproduction import verify


def make_root(tmp: str) -> Path:
    root = Path(tmp)
    (root / "data" / "processed").mkdir(parents=True)
    exact = root / "data" / "processed" / "a_summary.json"
    exact.write_text('{"ndcg@10": 0.1985}\n', encoding="utf-8")
    serving = root / "data" / "processed" / "serving_summary.json"
    serving.write_text(json.dumps({"synthetic": True, "requests": 300}),
                       encoding="utf-8")
    manifest = {
        "manifest_version": 1,
        "exact_files": {"data/processed/a_summary.json":
                        hashlib.md5(exact.read_bytes()).hexdigest()},
        "metric_tolerances": [{
            "file": "data/processed/a_summary.json", "path": "ndcg@10",
            "expected": 0.1985, "tolerance": 0.002}],
        "volatile_checks": [{
            "file": "data/processed/serving_summary.json",
            "required_fields": ["synthetic", "requests"],
            "forbidden_fields": ["latency_ms"]}],
    }
    (root / "reproduction_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8")
    return root


class TestReproduction(unittest.TestCase):
    def test_clean_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(verify(make_root(tmp)), [])

    def test_tampered_exact_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            (root / "data/processed/a_summary.json").write_text(
                '{"ndcg@10": 0.1986}\n', encoding="utf-8")
            self.assertTrue(any("md5 mismatch" in f for f in verify(root)))

    def test_missing_manifest_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(verify(Path(tmp)))

    def test_missing_and_extra_artifact_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            (root / "data/processed/serving_summary.json").unlink()
            (root / "data/processed/extra.json").write_text("{}")
            failures = verify(root)
            self.assertTrue(any("missing artifact" in f for f in failures))
            self.assertTrue(any("extra artifact" in f for f in failures))

    def test_volatile_latency_persisted_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            (root / "data/processed/serving_summary.json").write_text(
                json.dumps({"synthetic": True, "requests": 300,
                            "latency_ms": {"p50": 0.4}}), encoding="utf-8")
            self.assertTrue(any("must not be persisted" in f
                                for f in verify(root)))

    def test_metric_out_of_tolerance_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            p = root / "data/processed/a_summary.json"
            p.write_text('{"ndcg@10": 0.25}\n', encoding="utf-8")
            self.assertTrue(any("out of tolerance" in f for f in verify(root)))

    def test_extra_file_outside_artifact_dir_ignored(self):
        # 多余产物只管输出目录 data/processed：仓内别处多文件
        # （如新文档）不该让复现校验误报。
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            (root / "docs").mkdir()
            (root / "docs/new.md").write_text("hi\n", encoding="utf-8")
            (root / "notes.json").write_text("{}", encoding="utf-8")
            self.assertEqual(verify(root), [])

    def test_verify_is_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            before = {str(p): p.read_bytes()
                      for p in root.rglob("*") if p.is_file()}
            verify(root)
            after = {str(p): p.read_bytes()
                     for p in root.rglob("*") if p.is_file()}
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()

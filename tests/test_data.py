"""数据流水线测试（标准库 unittest，本机没有 pytest 就不假装有）。

跑法（项目根目录）：PYTHONPATH=src python3 -m unittest discover -s tests -v
"""

import unittest

from mini_recommender.config import DEFAULT_CONFIG
from mini_recommender.data import (
    clean_events,
    generate_clean_events,
    inject_pollution,
    quality_checks,
    split_by_time,
)

CFG = DEFAULT_CONFIG


class TestDataPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean_base = generate_clean_events(CFG)
        cls.raw = inject_pollution(cls.clean_base, CFG)
        cls.cleaned, cls.report = clean_events(cls.raw, CFG)

    def test_deterministic_same_seed(self):
        again = generate_clean_events(CFG)
        self.assertTrue(self.clean_base.equals(again))

    def test_raw_row_count(self):
        expected = (CFG.days * CFG.impressions_per_day
                    + CFG.n_duplicate_reports + CFG.n_bot_rows + CFG.n_dirty_rows)
        self.assertEqual(len(self.raw), expected)

    def test_cleaning_recovers_clean_base(self):
        # 合成数据才有的完美恢复：清洗后与注入前底表逐行一致（按 event_id 对齐）
        merged = self.cleaned.sort_values("event_id").reset_index(drop=True)
        base = self.clean_base.sort_values("event_id").reset_index(drop=True)
        self.assertTrue(merged.equals(base))

    def test_cleaning_steps_shrink_and_fix_ctr(self):
        steps = ["raw", "after_drop_invalid", "after_drop_bot", "after_dedup"]
        rows = [self.report[s]["rows"] for s in steps]
        self.assertEqual(rows, sorted(rows, reverse=True))
        # 污染把 CTR 抬高，清洗后必须明显回落
        self.assertGreater(self.report["raw"]["ctr"],
                           self.report["after_dedup"]["ctr"] + 0.02)

    def test_quality_checks_pass(self):
        self.assertTrue(quality_checks(self.cleaned, CFG)["all_passed"])

    def test_idempotent_reclean(self):
        # 对清洗结果再跑一遍清洗，行数不变（幂等重跑）
        again, _ = clean_events(self.cleaned, CFG)
        self.assertEqual(len(again), len(self.cleaned))

    def test_time_split_no_overlap(self):
        splits = split_by_time(self.cleaned, CFG)
        self.assertLess(splits["train"]["day"].max(), splits["val"]["day"].min())
        self.assertLess(splits["val"]["day"].max(), splits["test"]["day"].min())
        total = sum(len(df) for df in splits.values())
        self.assertEqual(total, len(self.cleaned))

    def test_label_rate_sane(self):
        ctr = self.cleaned["clicked"].mean()
        self.assertGreater(ctr, 0.05)
        self.assertLess(ctr, 0.40)

    def test_position_bias_present(self):
        # 位置越靠后 CTR 越低——生成时埋的位置偏置要能在数据里看见
        by_pos = self.cleaned.groupby("position")["clicked"].mean()
        self.assertGreater(by_pos.loc[1], by_pos.loc[10])


if __name__ == "__main__":
    unittest.main()

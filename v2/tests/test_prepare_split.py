import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from prepare_split import clean_ratings, per_user_split, global_time_split


def row(u, m, r, t):
    return {"userId": str(u), "movieId": str(m), "rating": str(r), "timestamp": str(t)}


class TestClean(unittest.TestCase):
    def test_drops_invalid_and_dedup_keeps_earliest(self):
        rows = [row(1, 10, 4.0, 100), row(1, 10, 5.0, 50),   # 重复，留 t=50
                row(1, 11, 6.0, 100),                        # 评分越界
                row(1, 12, 3.3, 100),                        # 非半星步进
                row(1, 99, 4.0, 100),                        # 未知电影
                row(2, 10, 2.0, -5)]                         # 时间戳非正
        kept, dropped = clean_ratings(rows, {10, 11, 12})
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["timestamp"], 50)
        self.assertEqual(dropped["duplicate_user_movie"], 1)
        self.assertEqual(dropped["invalid_rating"], 2)
        self.assertEqual(dropped["unknown_movie"], 1)
        self.assertEqual(dropped["invalid_timestamp"], 1)


class TestPerUserSplit(unittest.TestCase):
    def test_chronological_and_proportions(self):
        rows = [{"userId": 1, "movieId": m, "rating": 4.0, "timestamp": 1000 + m}
                for m in range(20)]
        rows += [{"userId": 2, "movieId": m, "rating": 3.0, "timestamp": 5000 + m}
                 for m in range(20)]
        segs = per_user_split(rows)
        self.assertEqual((len(segs["train"]), len(segs["val"]), len(segs["test"])), (28, 6, 6))
        for uid in (1, 2):
            tr = [r["timestamp"] for r in segs["train"] if r["userId"] == uid]
            va = [r["timestamp"] for r in segs["val"] if r["userId"] == uid]
            te = [r["timestamp"] for r in segs["test"] if r["userId"] == uid]
            self.assertLessEqual(max(tr), min(va))
            self.assertLessEqual(max(va), min(te))
        pairs = [{(r["userId"], r["movieId"]) for r in segs[k]} for k in segs]
        self.assertFalse(pairs[0] & pairs[1] or pairs[0] & pairs[2] or pairs[1] & pairs[2])


class TestGlobalSplit(unittest.TestCase):
    def test_cutoffs_partition_all(self):
        rows = [{"userId": i % 3, "movieId": i, "rating": 4.0, "timestamp": 100 + i}
                for i in range(100)]
        segs, cuts = global_time_split(rows)
        self.assertEqual(sum(len(s) for s in segs.values()), 100)
        self.assertTrue(all(r["timestamp"] < cuts[0] for r in segs["train"]))
        self.assertTrue(all(r["timestamp"] >= cuts[1] for r in segs["test"]))


if __name__ == "__main__":
    unittest.main()

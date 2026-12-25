"""导出完整模型产物包 model_bundle.json（切片 5）。

为什么需要这一步：切片 3 的 ranking_summary.json 只存了
weights/bias、没存标准化 mean/std，在线服务无法只靠它打分。
这里按切片 3 在 val 上选定的变体（读 ranking_summary.json，
不重新选型）确定性重训一次，把 feature_names/weights/bias/
mean/std/训练窗口/模型版本打包落盘，并与切片 3 记录的权重
对账（记录是四舍五入到 4 位的，差应在 5e-5 量级）。

之后服务只加载这个包打分，不再重训。合成数据，见 README 声明。
用法（项目根目录）：PYTHONPATH=src python3 scripts/export_model_bundle.py
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_recommender.config import DEFAULT_CONFIG
from mini_recommender.ranking import (
    DEFAULT_RANK,
    FEATURE_NAMES,
    build_feature_stats,
    feature_matrix,
    train_logreg,
)
from mini_recommender.serving import ModelBundle

MODEL_VERSION = "logreg_no_category_v1"


def main() -> int:
    cfg, rcfg = DEFAULT_CONFIG, DEFAULT_RANK
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "processed"
    train = pd.read_csv(data_dir / "train.csv")
    items = pd.read_csv(data_dir / "items.csv")
    ranking_summary = json.loads(
        (data_dir / "ranking_summary.json").read_text(encoding="utf-8"))

    variant = ranking_summary["selected_variant"]
    feature_names = ranking_summary["selected_features"]
    l2 = float(ranking_summary["hyperparams"]["l2"])
    cols = [FEATURE_NAMES.index(f) for f in feature_names]
    print(f"selected variant from slice 3 record: {variant} l2={l2:g} "
          f"features={feature_names}")

    # 与切片 3 完全相同的训练口径：特征天 0-6、标签天 7-9
    history = train[train["day"] < rcfg.hist_end_day]
    label_rows = train[train["day"] >= rcfg.hist_end_day].reset_index(drop=True)
    stats_hist = build_feature_stats(history, items, cfg, rcfg)
    X_train = feature_matrix(label_rows, stats_hist)
    y_train = label_rows["clicked"].to_numpy(dtype=float)
    model = train_logreg(X_train[:, cols], y_train, replace(rcfg, l2=l2))

    # 与切片 3 记录对账：记录权重/bias 四舍五入到 4 位
    recorded_w = np.array([ranking_summary["weights_standardized"][f]
                           for f in feature_names])
    max_w_diff = float(np.abs(model.weights - recorded_w).max())
    bias_diff = abs(model.bias - float(ranking_summary["bias"]))
    print(f"retrain vs slice-3 record: max|weight diff|={max_w_diff:.2e} "
          f"|bias diff|={bias_diff:.2e} (record rounded to 4dp)")
    assert max_w_diff < 1e-4 and bias_diff < 1e-4, "retrain drifted from record"

    bundle = ModelBundle.from_model(
        model, feature_names,
        model_version=MODEL_VERSION,
        train_window=(f"labels train days {rcfg.hist_end_day}-9, "
                      f"features history days 0-{rcfg.hist_end_day - 1}; "
                      f"scoring features full train days 0-9"),
        variant=variant,
        extra={
            "synthetic": True,
            "l2": l2,
            "selected_on": "val NDCG@10 (slice 3), test acceptance slice 4",
            "train_rows": int(len(label_rows)),
            "train_logloss": round(float(model.train_logloss), 4),
            "note": "hand-written NumPy logistic regression; no sklearn "
                    "on this machine",
        },
    )
    out = data_dir / "model_bundle.json"
    bundle.save(out)

    # 只加载产物打分 vs 重训模型打分：必须逐字一致
    loaded = ModelBundle.load(out)
    stats_full = build_feature_stats(train, items, cfg, rcfg)
    pool = pd.read_csv(data_dir / "recall_candidates.csv")
    X_pool = feature_matrix(pool, stats_full)
    from mini_recommender.ranking import predict_proba
    diff = float(np.abs(loaded.predict_proba(X_pool)
                        - predict_proba(model, X_pool[:, cols])).max())
    print(f"load-only scoring vs retrained scoring on pool "
          f"({len(pool)} rows): max|score diff|={diff:.2e}")
    assert diff == 0.0
    print(f"wrote {out} model_version={MODEL_VERSION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

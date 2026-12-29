"""维护者显式更新 reproduction_manifest.json（切片 9）。

只有在有意改变流水线/指标、并已人工核对新数字后才跑这个脚本；
verify/reproduce 永不调用它，避免“自己生成期望值再自己通过”。
用法：python3 scripts/build_manifest.py
"""

import json
import platform
import sys
from pathlib import Path

import numpy
import pandas

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mini_recommender.reproduction import MANIFEST_NAME, md5_of

EXACT = [
    "data/processed/summary.json",
    "data/processed/recall_summary.json",
    "data/processed/ranking_summary.json",
    "data/processed/evaluation_summary.json",
    "data/processed/model_bundle.json",
    "data/processed/cold_start_summary.json",
    "data/processed/feedback_summary.json",
    "data/processed/model_bundle_candidate_v2.json",
    "data/processed/monitoring_summary.json",
    "data/processed/model_bundle_intercept_calibrated.json",
    "data/processed/serving_summary.json",
]
# 异环境统计复现容差带（预声明）：浮点/BLAS 差异只许在这个量级内飘。
METRICS = [
    ("data/processed/evaluation_summary.json",
     "test_metrics.logreg_ranking.ndcg@10", 0.002),
    ("data/processed/evaluation_summary.json",
     "test_metrics.popularity.ndcg@10", 0.002),
    ("data/processed/cold_start_summary.json",
     "segments.new_user.ndcg@10.mean", 0.005),
    ("data/processed/monitoring_summary.json",
     "test_regression.ndcg@10.old", 0.002),
    ("data/processed/monitoring_summary.json",
     "test_regression.ece_top10.intercept", 0.005),
]


def main() -> int:
    exact = {}
    for rel in EXACT:
        p = ROOT / rel
        if not p.exists():
            print(f"missing, run reproduce first: {rel}")
            return 1
        exact[rel] = md5_of(p)
    metrics = []
    for rel, path, tol in METRICS:
        cur = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        for part in path.split("."):
            cur = cur[part]
        metrics.append({"file": rel, "path": path,
                        "expected": float(cur), "tolerance": tol})
    manifest = {
        "manifest_version": 1,
        "note": "exact_files=同环境 md5 逐字一致; metric_tolerances=异环境"
                "预声明容差带; volatile_checks=易变字段只验存在性且不落盘",
        "environment": {"python": platform.python_version(),
                        "numpy": numpy.__version__,
                        "pandas": pandas.__version__,
                        "pythonhashseed": "0"},
        "seeds": {"data_generation": 20261221, "bootstrap": 20261224,
                  "cold_start_masking": [20261226, 20261227, 20261228,
                                         20261229, 20261230],
                  "feedback_rng_base": 20261227},
        "exact_files": exact,
        "metric_tolerances": metrics,
        "volatile_checks": [{
            "file": "data/processed/serving_summary.json",
            "required_fields": ["synthetic", "model_version", "requests",
                                "k", "fallbacks", "budget_ms"],
            "forbidden_fields": ["latency_ms"],
        }],
    }
    (ROOT / MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=False)
        + "\n", encoding="utf-8")
    print(f"wrote {MANIFEST_NAME}: {len(exact)} exact, {len(metrics)} metrics")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

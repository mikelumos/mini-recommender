"""一条命令复现全流水线（切片 9）。

按依赖顺序跑全部阶段脚本（每阶段校验上一步产物存在，缺了直接失败），
固定 PYTHONHASHSEED=0 消除哈希序波动；跑完只读 verify 对比仓内
reproduction_manifest.json，对不上以非零码退出。verify 不改写产物、
不自生成期望值。
用法（项目根目录）：python3 scripts/reproduce.py
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# (脚本, 运行前必须存在的上一步产物)
STAGES = [
    ("run_pipeline.py", []),
    ("run_recall.py", ["data/processed/train.csv"]),
    ("run_ranking.py", ["data/processed/recall_candidates.csv"]),
    ("run_evaluation.py", ["data/processed/ranking_summary.json"]),
    ("export_model_bundle.py", ["data/processed/ranking_summary.json"]),
    ("run_serving.py", ["data/processed/model_bundle.json"]),
    ("run_cold_start.py", ["data/processed/model_bundle.json"]),
    ("run_feedback.py", ["data/processed/model_bundle.json"]),
    ("run_monitoring.py", ["data/processed/feedback_summary.json",
                            "data/processed/model_bundle_candidate_v2.json"]),
]


def main() -> int:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"),
           "PYTHONHASHSEED": "0"}
    for script, prerequisites in STAGES:
        for rel in prerequisites:
            if not (ROOT / rel).exists():
                print(f"FAIL stage {script}: prerequisite missing: {rel}")
                return 1
        print(f"=== {script} ===", flush=True)
        proc = subprocess.run([sys.executable, str(ROOT / "scripts" / script)],
                              cwd=ROOT, env=env)
        if proc.returncode != 0:
            print(f"FAIL stage {script}: exit {proc.returncode}")
            return proc.returncode
    from mini_recommender.reproduction import verify
    failures = verify(ROOT)
    if failures:
        print("VERIFY FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("VERIFY PASSED: all artifacts match reproduction_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

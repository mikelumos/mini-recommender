"""只读校验已生成产物与仓内 manifest 是否一致（切片 9）。

不跑流水线、不改写任何产物、不自生成期望值；对不上非零退出。
用法：python3 scripts/verify_reproduction.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_recommender.reproduction import verify


def main() -> int:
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

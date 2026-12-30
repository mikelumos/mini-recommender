"""作品集呈现审计（切片 10）：数字/链接/版本/测试数/旧数残留。

用法（项目根目录）：python3 scripts/audit_portfolio.py
只读；全部通过打印 AUDIT PASSED 并以 0 退出，否则逐条列失败、非零退出。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    from mini_recommender.audit import audit, count_tests
    failures = audit(ROOT)
    if failures:
        print("AUDIT FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print(f"AUDIT PASSED: links, headline numbers, version, "
          f"license, stale-number scan OK; {count_tests(ROOT)} tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

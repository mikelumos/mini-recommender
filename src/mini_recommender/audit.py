"""作品集收尾审计（切片 10）：呈现层一致性，只读检查。

冻结功能后最容易烂掉的是呈现层：README 数字和产物对不上、链接
断掉、旧数字残留、版本号三处不一致、测试数写错。本模块把这些
变成可运行的检查（scripts/audit_portfolio.py），失败逐条列出、
非零退出。只读，不写任何文件；期望值来自产物 JSON 本身，
不另维护一份手抄数字表。
"""

import ast
import json
import re
from pathlib import Path

# 已更正的旧数字：出现即失败（0.0123 的无关 CI 下界 -0.0123 不在此列，
# 用带上下文的模式匹配，避免误伤）。
STALE_PATTERNS = [
    r"0\.3542",
    r"0\.3543",
    r"new_item[^\n]{0,20}0\.0123",
    r"NDCG@10=0\.0123",
]
# 0.0337 只允许出现在更正说明里（同一行带更正语境词）。
CORRECTION_WORDS = ("曾", "更正", "变", "飘", "旧")

LINK_RE = re.compile(r"\]\(([^)]+)\)")
VERSION_RE = re.compile(r'__version__\s*=\s*"([^"]+)"')
SECRET_RE = re.compile(
    r"(api[_-]?key|password|secret|access[_-]?token)\s*[:=]\s*\S+",
    re.IGNORECASE)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def count_tests(root: Path) -> int:
    """数 tests/test_*.py 里的 test_* 方法数（不执行测试）。"""
    total = 0
    tests_dir = root / "tests"
    if not tests_dir.exists():
        return 0
    for p in sorted(tests_dir.glob("test_*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and \
                    node.name.startswith("test_"):
                total += 1
    return total


def _check_links(root: Path, failures: list[str]) -> None:
    md_files = [root / "README.md"] + sorted((root / "docs").glob("*.md")) \
        if (root / "docs").exists() else [root / "README.md"]
    for md in md_files:
        if not md.exists():
            failures.append(f"missing doc: {md.relative_to(root)}")
            continue
        for target in LINK_RE.findall(_read(md)):
            target = target.strip()
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            rel = target.split("#")[0]
            if rel and not (md.parent / rel).exists():
                failures.append(
                    f"broken link: {md.relative_to(root)} -> {target}")


def _check_headline_numbers(root: Path, readme: str,
                            failures: list[str]) -> None:
    """README 头条数字必须与产物 JSON 四舍五入到 4 位一致。"""
    checks = []
    eval_path = root / "data/processed/evaluation_summary.json"
    if eval_path.exists():
        metrics = json.loads(_read(eval_path)).get("test_metrics", {})
        for method in ("popularity", "rrf_fusion", "logreg_ranking"):
            value = metrics.get(method, {}).get("ndcg@10")
            if value is not None:
                checks.append((f"evaluation {method} ndcg@10", value))
    cold_path = root / "data/processed/cold_start_summary.json"
    if cold_path.exists():
        segments = json.loads(_read(cold_path)).get("segments", {})
        value = segments.get("new_user", {}).get("ndcg@10", {}).get("mean")
        if value is not None:
            checks.append(("cold_start new_user ndcg@10", value))
    for label, value in checks:
        if f"{value:.4f}" not in readme:
            failures.append(
                f"headline number missing/stale in README: "
                f"{label}={value:.4f}")


def audit(root: Path) -> list[str]:
    """返回失败清单；空清单 = 通过。只读。"""
    failures: list[str] = []
    readme = _read(root / "README.md")
    if not readme:
        return ["missing README.md"]
    if "合成数据" not in readme:
        failures.append("README missing synthetic-data declaration")

    init_text = _read(root / "src/mini_recommender/__init__.py")
    match = VERSION_RE.search(init_text)
    if not match:
        failures.append("package __version__ not found")
    else:
        version = match.group(1)
        if f"v{version}" not in readme:
            failures.append(f"README missing version label v{version}")
        changelog = _read(root / "CHANGELOG.md")
        if version not in changelog:
            failures.append(f"CHANGELOG missing version {version}")

    license_text = _read(root / "LICENSE")
    if "MIT License" not in license_text or "Copyright" not in license_text:
        failures.append("LICENSE missing or not MIT with copyright line")

    n_tests = count_tests(root)
    if n_tests and f"{n_tests} 个测试" not in readme \
            and f"{n_tests} 个单元测试" not in readme:
        failures.append(
            f"README test count stale: code has {n_tests} tests")

    _check_links(root, failures)
    _check_headline_numbers(root, readme, failures)

    md_files = [root / "README.md", root / "CHANGELOG.md"] + \
        (sorted((root / "docs").glob("*.md"))
         if (root / "docs").exists() else [])
    for md in md_files:
        text = _read(md)
        if not text:
            continue
        rel = md.relative_to(root)
        for pattern in STALE_PATTERNS:
            if re.search(pattern, text):
                failures.append(f"stale number in {rel}: /{pattern}/")
        for line in text.splitlines():
            if "0.0337" in line and not any(
                    w in line for w in CORRECTION_WORDS):
                failures.append(
                    f"stale number 0.0337 outside correction note in {rel}")
        if "/home/" in text:
            failures.append(f"absolute local path leaked in {rel}")
        if SECRET_RE.search(text):
            failures.append(f"possible secret assignment in {rel}")
    return failures

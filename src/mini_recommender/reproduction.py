"""复现校验（切片 9）：只读对比仓内 manifest，不改写产物。

产物三类（manifest 里分开声明）：
- exact_files：同环境精确复现，md5 必须逐字一致；
- metric_tolerances：异环境统计复现，JSON 路径数值落在预声明容差带内；
- volatile_checks：易变字段（如本机延迟）只验存在性与量级，不进 md5，
  也不用 verify 忽略名单掩盖——易变值根本不落盘（见 run_serving）。
manifest 缺失、产物缺失、多余产物都判失败。verify 永不自生成期望值；
manifest 只能由维护者显式跑 scripts/build_manifest.py 更新。
"""

import hashlib
import json
from pathlib import Path

MANIFEST_NAME = "reproduction_manifest.json"
ARTIFACT_DIR = "data/processed"


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _json_path(data, dotted: str):
    cur = data
    for part in dotted.split("."):
        cur = cur[part]
    return cur


def verify(root: Path) -> list[str]:
    """返回失败清单；空清单 = 通过。只读，不写任何文件。"""
    failures: list[str] = []
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.exists():
        return [f"manifest missing: {MANIFEST_NAME}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    declared = set()
    for rel, expected_md5 in sorted(manifest.get("exact_files", {}).items()):
        declared.add(rel)
        p = root / rel
        if not p.exists():
            failures.append(f"missing artifact: {rel}")
        elif md5_of(p) != expected_md5:
            failures.append(f"md5 mismatch: {rel}")

    for entry in manifest.get("metric_tolerances", []):
        rel = entry["file"]
        declared.add(rel)
        p = root / rel
        if not p.exists():
            failures.append(f"missing artifact: {rel}")
            continue
        try:
            value = _json_path(json.loads(p.read_text(encoding="utf-8")),
                               entry["path"])
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            failures.append(f"metric path unreadable: {rel}:{entry['path']} ({exc})")
            continue
        if abs(float(value) - entry["expected"]) > entry["tolerance"]:
            failures.append(
                f"metric out of tolerance: {rel}:{entry['path']} "
                f"got {value} expected {entry['expected']}±{entry['tolerance']}")

    for entry in manifest.get("volatile_checks", []):
        rel = entry["file"]
        declared.add(rel)
        p = root / rel
        if not p.exists():
            failures.append(f"missing artifact: {rel}")
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for field in entry.get("required_fields", []):
            try:
                _json_path(data, field)
            except (KeyError, TypeError):
                failures.append(f"volatile field missing: {rel}:{field}")
        for field in entry.get("forbidden_fields", []):
            try:
                _json_path(data, field)
                failures.append(f"volatile field must not be persisted: {rel}:{field}")
            except (KeyError, TypeError):
                pass

    artifact_dir = root / ARTIFACT_DIR
    if artifact_dir.exists():
        for p in sorted(artifact_dir.iterdir()):
            if p.is_file() and p.suffix == ".json":
                rel = f"{ARTIFACT_DIR}/{p.name}"
                if rel not in declared:
                    failures.append(f"undeclared extra artifact: {rel}")
    return failures

"""跑一遍数据流水线：生成 -> 注入污染 -> 清洗 -> 质量检查 -> 时间划分 -> 落盘。

用法（在项目根目录）：
    PYTHONPATH=src python3 scripts/run_pipeline.py

产出：data/processed/{train,val,test,users,items}.csv 和 summary.json。
同一 seed 重跑，产出逐字一致（幂等）——这是可复现的底线。
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_recommender.config import DEFAULT_CONFIG
from mini_recommender.data import (
    clean_events,
    generate_catalog,
    generate_clean_events,
    inject_pollution,
    quality_checks,
    split_by_time,
)


def main() -> int:
    cfg = DEFAULT_CONFIG
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    users, items, _hidden = generate_catalog(cfg)
    clean_base = generate_clean_events(cfg)
    raw = inject_pollution(clean_base, cfg)
    cleaned, report = clean_events(raw, cfg)
    checks = quality_checks(cleaned, cfg)
    splits = split_by_time(cleaned, cfg)

    print(f"clean_base rows={len(clean_base)} clicks={int(clean_base['clicked'].sum())} "
          f"CTR={clean_base['clicked'].mean():.4f}")
    for step, stats in report.items():
        print(f"[{step}] rows={stats['rows']} clicks={stats['clicks']} CTR={stats['ctr']:.4f}")
    print(f"quality_checks all_passed={checks['all_passed']} {checks}")

    summary = {
        "seed": cfg.seed,
        "synthetic": True,
        "note": "合成数据：指标只说明流水线行为，不代表真实平台效果",
        "cleaning_report": report,
        "quality_checks": checks,
        "splits": {},
    }
    for name, df in splits.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
        summary["splits"][name] = {
            "rows": int(len(df)),
            "clicks": int(df["clicked"].sum()),
            "ctr": round(float(df["clicked"].mean()), 4),
            "day_min": int(df["day"].min()),
            "day_max": int(df["day"].max()),
            "users": int(df["user_id"].nunique()),
            "items": int(df["item_id"].nunique()),
        }
        print(f"[{name}] rows={len(df)} CTR={df['clicked'].mean():.4f} "
              f"days={df['day'].min()}-{df['day'].max()}")
    users.to_csv(out_dir / "users.csv", index=False)
    items.to_csv(out_dir / "items.csv", index=False)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_dir}/{{train,val,test,users,items}}.csv + summary.json")
    return 0 if checks["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

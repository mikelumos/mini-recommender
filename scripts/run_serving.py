"""跑在线服务演示与本机延迟实测（切片 5）。

服务只加载 model_bundle.json 打分（不重训）；特征原料与候选池
是离线快照（train 期构建）。演示四种请求：正常用户、未知用户、
空候选池用户、超时预算为 0 的降级；再对全部 300 个已知用户
各发一次请求，报本机进程内延迟 p50/p99 与降级计数。
合成数据；延迟是这台机器进程内量级，不代表真实线上服务。
用法（项目根目录）：PYTHONPATH=src python3 scripts/run_serving.py
（先跑 scripts/export_model_bundle.py 生成模型包）
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_recommender.cold_start import history_counts
from mini_recommender.config import DEFAULT_CONFIG
from mini_recommender.ranking import DEFAULT_RANK, build_feature_stats
from mini_recommender.serving import ModelBundle, RecommenderService


def build_service(data_dir: Path, budget_ms: float = 200.0,
                  pool: pd.DataFrame | None = None) -> RecommenderService:
    cfg, rcfg = DEFAULT_CONFIG, DEFAULT_RANK
    train = pd.read_csv(data_dir / "train.csv")
    items = pd.read_csv(data_dir / "items.csv")
    if pool is None:
        pool = pd.read_csv(data_dir / "recall_candidates.csv")
    bundle = ModelBundle.load(data_dir / "model_bundle.json")
    stats = build_feature_stats(train, items, cfg, rcfg)
    clicked = (train[train["clicked"] == 1]
               .groupby("user_id")["item_id"].apply(set).to_dict())
    counts = history_counts(train, cfg.n_users, cfg.n_items,
                            cfg.n_categories)
    return RecommenderService(
        bundle, stats, pool,
        known_users=set(range(cfg.n_users)),
        clicked_by_user={int(u): set(v) for u, v in clicked.items()},
        budget_ms=budget_ms, feature_as_of="train_days_0-9", **counts)


def _show(title: str, resp: dict) -> None:
    print(f"\n-- {title} --")
    print(f"request_id={resp['request_id'][:12]}... user={resp['user_id']} "
          f"served_by={resp['served_by']} model={resp['model_version']} "
          f"fallback_reason={resp['fallback_reason']} "
          f"latency_ms={resp['latency_ms']}")
    for it in resp["items"][:5]:
        print(f"  #{it['position']} item={it['item_id']} "
              f"score={it['score']:.4f} sources={'+'.join(it['sources'])}")


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "processed"
    t0 = time.perf_counter()
    service = build_service(data_dir)
    print(f"service ready in {(time.perf_counter() - t0) * 1000:.0f}ms "
          f"(load bundle + offline feature/pool snapshot, no retraining)")

    _show("known user 0", service.recommend(0, k=10))
    _show("unknown user 9999 (hot fallback)", service.recommend(9999, k=10))

    pool = pd.read_csv(data_dir / "recall_candidates.csv")
    empty_service = build_service(data_dir, pool=pool[pool["user_id"] != 1])
    _show("known user 1 with empty pool (hot fallback)",
          empty_service.recommend(1, k=10))

    timeout_service = build_service(data_dir, budget_ms=0.0)
    _show("known user 0, budget 0ms (timeout fallback)",
          timeout_service.recommend(0, k=10))

    # 全量已知用户延迟实测（进程内，本机量级）
    latencies, fallbacks = [], 0
    for user_id in range(DEFAULT_CONFIG.n_users):
        resp = service.recommend(user_id, k=10)
        latencies.append(resp["latency_ms"])
        fallbacks += resp["fallback_reason"] is not None
    lat = np.array(latencies)
    # 易变延迟只打 stdout、不落盘（切片 9）：落盘的 summary 必须可 md5 复现，
    # 不靠 verify 忽略名单掩盖。延迟是本机进程内量级，不代表真实服务。
    latency = {"p50": round(float(np.percentile(lat, 50)), 3),
               "p99": round(float(np.percentile(lat, 99)), 3),
               "max": round(float(lat.max()), 3)}
    summary = {
        "synthetic": True,
        "note": "deterministic fields only; in-process latency printed to "
                "stdout, not persisted (volatile, machine-specific)",
        "model_version": service.bundle.model_version,
        "requests": int(len(lat)),
        "k": 10,
        "fallbacks": int(fallbacks),
        "budget_ms": service.budget_ms,
    }
    print(f"\n300 known users: latency p50={latency['p50']}ms "
          f"p99={latency['p99']}ms max={latency['max']}ms "
          f"fallbacks={fallbacks}")
    (data_dir / "serving_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {data_dir}/serving_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

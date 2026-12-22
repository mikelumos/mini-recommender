"""跑召回层：三路召回对照 + 超参小网格（val 选）+ 候选池落盘。

用法（在项目根目录）：
    PYTHONPATH=src python3 scripts/run_recall.py

口径：只用 train 期（天 0-9）点击建矩阵；val 期（天 10-11）新点击做
相关集算 Recall@K、并选超参；test 期（天 12-13）不碰，留给评估切片。
合成数据，指标只说明方法在这类结构下的行为，不代表真实平台效果。
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_recommender.config import DEFAULT_CONFIG
from mini_recommender.recall import (
    DEFAULT_RECALL,
    als_mf_scores,
    build_candidate_pool,
    build_click_matrix,
    coverage_at_k,
    itemcf_scores,
    pool_recall,
    popularity_scores,
    recall_at_k,
    relevant_from_val,
)

KS = (10, 20, 50)


def main() -> int:
    cfg = DEFAULT_CONFIG
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "processed"
    train = pd.read_csv(data_dir / "train.csv")
    val = pd.read_csv(data_dir / "val.csv")

    R = build_click_matrix(train, cfg)
    rel = relevant_from_val(val, R)
    n_cold = int((R.sum(axis=1) == 0).sum())
    print(f"train click pairs={int(R.sum())} users={cfg.n_users} items={cfg.n_items} "
          f"cold_users(no train click)={n_cold} "
          f"items_never_clicked={int((R.sum(axis=0) == 0).sum())}")
    print(f"val relevant: users={len(rel)}/{cfg.n_users} "
          f"avg_new_clicks={sum(len(v) for v in rel.values()) / len(rel):.2f} "
          f"total={sum(len(v) for v in rel.values())}")

    # 超参小网格：在 val 上选，不偷看 test。网格写死在代码里，可复查。
    print("\n-- hyperparameter scan on val (Recall@50) --")
    best_shrink, best_shrink_r = None, -1.0
    for shrink in (0.0, 5.0, 10.0, 20.0, 40.0, 80.0):
        r = recall_at_k(itemcf_scores(R, shrink), R, rel, 50)
        print(f"itemcf shrink={shrink:g} Recall@50={r:.4f}")
        if r > best_shrink_r:
            best_shrink, best_shrink_r = shrink, r
    best_reg, best_reg_r = None, -1.0
    for reg in (0.1, 1.0, 10.0, 50.0, 100.0):
        rcfg = replace(DEFAULT_RECALL, als_reg=reg)
        r = recall_at_k(als_mf_scores(R, rcfg), R, rel, 50)
        print(f"mf_als reg={reg:g} Recall@50={r:.4f}")
        if r > best_reg_r:
            best_reg, best_reg_r = reg, r
    print(f"selected: itemcf_shrink={best_shrink:g} als_reg={best_reg:g}")

    rcfg = replace(DEFAULT_RECALL, itemcf_shrink=best_shrink, als_reg=best_reg)
    routes = {
        "popularity": popularity_scores(R),
        "itemcf": itemcf_scores(R, rcfg.itemcf_shrink),
        "mf": als_mf_scores(R, rcfg),
    }

    print("\n-- route comparison on val --")
    summary = {
        "synthetic": True,
        "note": "合成数据：指标只说明方法在这类结构下的行为，不代表真实平台效果",
        "protocol": {
            "train": "days 0-9 clicks only",
            "eval": "val days 10-11 new clicks (excluding train-clicked), "
                    "macro-averaged over users with >=1 new click",
            "test": "days 12-13 untouched in this slice",
            "candidates_exclude": "items the user clicked in train",
        },
        "counts": {
            "train_click_pairs": int(R.sum()),
            "cold_users": n_cold,
            "items_never_clicked_in_train": int((R.sum(axis=0) == 0).sum()),
            "val_eval_users": len(rel),
            "val_relevant_total": int(sum(len(v) for v in rel.values())),
        },
        "hyperparams": {
            "itemcf_shrink": rcfg.itemcf_shrink,
            "als_dim": rcfg.als_dim,
            "als_alpha": rcfg.als_alpha,
            "als_reg": rcfg.als_reg,
            "als_iters": rcfg.als_iters,
            "route_topk": rcfg.route_topk,
            "selected_on": "val Recall@50, small grid in scripts/run_recall.py",
        },
        "routes": {},
    }
    for name, scores in routes.items():
        metrics = {f"recall@{k}": round(recall_at_k(scores, R, rel, k), 4) for k in KS}
        metrics["coverage@50"] = round(coverage_at_k(scores, R, 50), 4)
        summary["routes"][name] = metrics
        print(f"{name:<12} " + " ".join(f"Recall@{k}={metrics[f'recall@{k}']:.4f}" for k in KS)
              + f" coverage@50={metrics['coverage@50']:.4f}")

    pool = build_candidate_pool(routes, R, topk=rcfg.route_topk)
    per_user = pool.groupby("user_id").size()
    summary["candidate_pool"] = {
        "rows": int(len(pool)),
        "avg_per_user": round(float(per_user.mean()), 2),
        "min_per_user": int(per_user.min()),
        "max_per_user": int(per_user.max()),
        "pool_recall_on_val": round(pool_recall(pool, rel), 4),
        "coverage": round(pool["item_id"].nunique() / cfg.n_items, 4),
    }
    print(f"\ncandidate pool: rows={len(pool)} avg/user={per_user.mean():.1f} "
          f"min={per_user.min()} max={per_user.max()} "
          f"pool_recall(val)={summary['candidate_pool']['pool_recall_on_val']:.4f} "
          f"coverage={summary['candidate_pool']['coverage']:.4f}")

    pool.to_csv(data_dir / "recall_candidates.csv", index=False)
    (data_dir / "recall_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {data_dir}/recall_candidates.csv + recall_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

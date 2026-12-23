"""跑排序层：候选池上训逻辑回归排序，与单路/融合基线对照。

用法（在项目根目录）：
    PYTHONPATH=src python3 scripts/run_ranking.py

口径（防泄漏，写死可复查）：
- 训练样本 = train 期天 7-9 曝光（标签 clicked），特征只用天 0-6 历史；
- 给 val 候选池打分时特征用全 train 期天 0-9（定义不变、窗口更新）；
- val 期天 10-11 评估 + 选 L2；test 期天 12-13 不碰。
合成数据，指标只说明方法在这类结构下的行为，不代表真实平台效果。
本机无 sklearn，逻辑回归为手写 NumPy 梯度下降。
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
    auc,
    build_feature_stats,
    feature_matrix,
    logloss,
    predict_proba,
    rank_pool,
    ranking_metrics,
    train_logreg,
)
from mini_recommender.recall import build_click_matrix, relevant_from_val

KS = (10, 20)


def main() -> int:
    cfg = DEFAULT_CONFIG
    rcfg = DEFAULT_RANK
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "processed"
    train = pd.read_csv(data_dir / "train.csv")
    val = pd.read_csv(data_dir / "val.csv")
    items = pd.read_csv(data_dir / "items.csv")
    pool = pd.read_csv(data_dir / "recall_candidates.csv")

    # ---- 训练样本：历史天 0-6 算特征，标签天 7-9 ----
    history = train[train["day"] < rcfg.hist_end_day]
    label_rows = train[train["day"] >= rcfg.hist_end_day].reset_index(drop=True)
    stats_hist = build_feature_stats(history, items, cfg, rcfg)
    X_train = feature_matrix(label_rows, stats_hist)
    y_train = label_rows["clicked"].to_numpy(dtype=float)
    print(f"train samples (days {rcfg.hist_end_day}-9, features from days "
          f"0-{rcfg.hist_end_day - 1}): rows={len(label_rows)} "
          f"CTR={y_train.mean():.4f}")

    # ---- 打分侧：全 train 期特征（定义不变），候选池来自召回切片 ----
    stats_full = build_feature_stats(train, items, cfg, rcfg)
    X_pool = feature_matrix(pool, stats_full)
    X_val = feature_matrix(val, stats_full)
    y_val = val["clicked"].to_numpy(dtype=float)

    R = build_click_matrix(train, cfg)
    rel = relevant_from_val(val, R)
    print(f"candidate pool rows={len(pool)} val_eval_users={len(rel)} "
          f"avg_new_clicks={sum(len(v) for v in rel.values()) / len(rel):.2f}")

    # ---- 特征消融 + L2 小网格：在 val 上选型（test 不碰）----
    # full = 8 特征全上；no_category = 去掉类目亲和/用户-类目CTR/用户活跃
    # （用户活跃对同一用户所有候选是常数，本来就不影响池内排序）；
    # pop_rr = 只留热门度+三路倒数名次；cat_pop = 类目+热门、不要召回名次。
    variants = {
        "full": list(range(len(FEATURE_NAMES))),
        "no_category": [2, 3, 5, 6, 7],
        "pop_rr": [2, 5, 6, 7],
        "cat_pop": [0, 1, 2, 3],
    }
    print("\n-- ablation + L2 scan on val (NDCG@10, candidate pool) --")
    scan, best = {}, None  # best = (ndcg@10, variant, l2, model, cols)
    for vname, cols in variants.items():
        scan[vname] = {}
        for l2 in (0.0, 0.0001, 0.001, 0.01, 0.1):
            m = train_logreg(X_train[:, cols], y_train, replace(rcfg, l2=l2))
            met = ranking_metrics(
                rank_pool(pool, predict_proba(m, X_pool[:, cols])), rel, KS)
            scan[vname][str(l2)] = {k: round(v, 4) for k, v in met.items()}
            print(f"{vname:<12} l2={l2:g} NDCG@10={met['ndcg@10']:.4f} "
                  f"Recall@10={met['recall@10']:.4f} "
                  f"Recall@20={met['recall@20']:.4f}")
            if best is None or met["ndcg@10"] > best[0]:
                best = (met["ndcg@10"], vname, l2, m, cols)
    _, best_variant, best_l2, model, cols = best
    print(f"selected: variant={best_variant} l2={best_l2:g} "
          f"features={[FEATURE_NAMES[c] for c in cols]}")

    # ---- 对照：同一候选池、同一相关集，只换排序分数 ----
    u_pool = pool["user_id"].to_numpy()
    i_pool = pool["item_id"].to_numpy()
    rrf = sum(1.0 / (60.0 + 1.0 / stats_full.rr[route][u_pool, i_pool])
              for route in ("popularity", "itemcf", "mf"))
    methods = {
        "popularity": stats_full.route_scores["popularity"][u_pool, i_pool],
        "itemcf": stats_full.route_scores["itemcf"][u_pool, i_pool],
        "mf": stats_full.route_scores["mf"][u_pool, i_pool],
        "rrf_fusion": rrf,
        "logreg_ranking": predict_proba(model, X_pool[:, cols]),
    }
    print("\n-- ranking comparison on val (same pool, same relevant set) --")
    results = {}
    for name, scores in methods.items():
        m = ranking_metrics(rank_pool(pool, scores), rel, KS)
        results[name] = {k: round(v, 4) for k, v in m.items()}
        print(f"{name:<16} " + " ".join(
            f"Recall@{k}={m[f'recall@{k}']:.4f} NDCG@{k}={m[f'ndcg@{k}']:.4f}"
            for k in KS))

    # ---- pointwise 侧写：val 曝光上的 AUC / logloss（位置偏置未建模）----
    p_val = predict_proba(model, X_val[:, cols])
    p_train = predict_proba(model, X_train[:, cols])
    full_model = train_logreg(X_train, y_train, replace(rcfg, l2=best_l2))
    p_val_full = predict_proba(full_model, X_val)
    print(f"\npointwise: train AUC={auc(y_train, p_train):.4f} "
          f"logloss={logloss(y_train, p_train):.4f} | "
          f"val AUC={auc(y_val, p_val):.4f} logloss={logloss(y_val, p_val):.4f} "
          f"(val CTR={y_val.mean():.4f})")
    print(f"full-feature model val AUC={auc(y_val, p_val_full):.4f} "
          f"logloss={logloss(y_val, p_val_full):.4f} "
          "(pointwise better, pool ranking worse: see ablation)")
    print("weights (standardized): " + ", ".join(
        f"{FEATURE_NAMES[c]}={w:+.3f}" for c, w in zip(cols, model.weights))
        + f", bias={model.bias:+.3f}")

    # ---- 落盘：排序后候选池 + summary ----
    ranked_pool = pool.copy()
    ranked_pool["score"] = methods["logreg_ranking"]
    ranked_pool = ranked_pool.sort_values(
        ["user_id", "score", "item_id"], ascending=[True, False, True],
        kind="stable").reset_index(drop=True)
    ranked_pool["rank_in_pool"] = (ranked_pool.groupby("user_id").cumcount() + 1)
    ranked_pool.to_csv(data_dir / "ranked_candidates.csv", index=False)

    summary = {
        "synthetic": True,
        "note": "合成数据：指标只说明方法在这类结构下的行为，不代表真实平台效果",
        "model": "pointwise logistic regression, hand-written NumPy GD "
                 "(no sklearn on this machine)",
        "protocol": {
            "train_samples": f"train days {rcfg.hist_end_day}-9 impressions, "
                             f"label=clicked",
            "train_features": f"history days 0-{rcfg.hist_end_day - 1} only "
                              "(no label-period leakage)",
            "scoring_features": "full train days 0-9, same feature definitions",
            "eval": "val days 10-11 new clicks (excluding train-clicked), "
                    "macro-averaged over users with >=1 new click; "
                    "same candidate pool and relevant set as recall slice",
            "test": "days 12-13 untouched in this slice",
            "excluded_features": "position (unknown at scoring, position bias); "
                                 "already-clicked flag (constant 0 in pool)",
        },
        "counts": {
            "train_rows": int(len(label_rows)),
            "train_ctr": round(float(y_train.mean()), 4),
            "pool_rows": int(len(pool)),
            "val_eval_users": len(rel),
            "val_relevant_total": int(sum(len(v) for v in rel.values())),
        },
        "features_all": FEATURE_NAMES,
        "selected_variant": best_variant,
        "selected_features": [FEATURE_NAMES[c] for c in cols],
        "hyperparams": {
            "hist_end_day": rcfg.hist_end_day,
            "l2": best_l2,
            "lr": rcfg.lr,
            "iters": rcfg.iters,
            "selected_on": "val NDCG@10, ablation x L2 grid in scripts/run_ranking.py",
            "ablation_l2_scan_val": scan,
        },
        "weights_standardized": {
            FEATURE_NAMES[c]: round(float(w), 4)
            for c, w in zip(cols, model.weights)
        },
        "bias": round(float(model.bias), 4),
        "pointwise": {
            "train_auc": round(auc(y_train, p_train), 4),
            "train_logloss": round(logloss(y_train, p_train), 4),
            "val_auc": round(auc(y_val, p_val), 4),
            "val_logloss": round(logloss(y_val, p_val), 4),
            "val_ctr": round(float(y_val.mean()), 4),
            "full_feature_val_auc": round(auc(y_val, p_val_full), 4),
            "full_feature_val_logloss": round(logloss(y_val, p_val_full), 4),
        },
        "ranking_on_val": results,
    }
    (data_dir / "ranking_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {data_dir}/ranked_candidates.csv + ranking_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

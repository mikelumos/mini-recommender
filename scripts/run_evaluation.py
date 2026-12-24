"""跑离线评估：用一直没碰的 test 期，给冻结的系统做最终验收。

用法（在项目根目录）：
    PYTHONPATH=src python3 scripts/run_evaluation.py

协议（防泄漏 / 防事后挑口径，写死可复查）：
- 系统冻结在 train 期末：候选池、特征统计、召回分数、排序权重
  全部只用 train 期（天 0-9）；排序变体与 L2 是切片 3 在 val 上
  选定的（读 ranking_summary.json，不在本脚本重选）。
- val 期（天 10-11）只做一件事：重算指标与切片 3 记录对账，
  证明评估代码口径没漂移；不拿 val 再调任何东西。
- test 期（天 12-13）在打分全部完成之后才读入，只算相关集与指标。
  不用 test 调参、选型或改阈值——看了就不能再假装没看。
- 预注册验收线（2026-12-24 08:40 打开 test 前定死）：主指标
  NDCG@10（宏平均）上逻辑回归同时严格高于热门与 RRF，才留作
  默认排序；否则默认退回 RRF，逻辑回归保留为实验记录。
  次指标（Recall/NDCG@20/coverage/AUC）照常报告，不推翻判定。

合成数据，指标只说明方法在这类结构下的行为，不代表真实平台效果。
本机无 sklearn，逻辑回归为手写 NumPy 梯度下降（与切片 3 同一份）。
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_recommender.config import DEFAULT_CONFIG
from mini_recommender.evaluation import (
    bootstrap_mean_ci,
    coverage_at_k,
    decide_default_ranking,
    micro_recall,
    paired_bootstrap_diff,
    per_user_metrics,
    relevant_new_clicks,
)
from mini_recommender.ranking import (
    DEFAULT_RANK,
    FEATURE_NAMES,
    auc,
    build_feature_stats,
    feature_matrix,
    logloss,
    predict_proba,
    rank_pool,
    train_logreg,
)
from mini_recommender.recall import build_click_matrix, pool_recall

KS = (10, 20)
METHODS = ("popularity", "rrf_fusion", "logreg_ranking")
BOOT_SEED = 20261224
N_BOOT = 10000


def r6(x: float) -> float:
    return round(float(x), 6)


def main() -> int:
    cfg = DEFAULT_CONFIG
    rcfg = DEFAULT_RANK
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "processed"
    train = pd.read_csv(data_dir / "train.csv")
    val = pd.read_csv(data_dir / "val.csv")
    items = pd.read_csv(data_dir / "items.csv")
    pool = pd.read_csv(data_dir / "recall_candidates.csv")
    ranking_summary = json.loads(
        (data_dir / "ranking_summary.json").read_text(encoding="utf-8"))

    # ---- 冻结的排序模型：变体/L2 读切片 3 的 val 选型记录，不重选 ----
    selected_features = ranking_summary["selected_features"]
    cols = [FEATURE_NAMES.index(f) for f in selected_features]
    best_l2 = ranking_summary["hyperparams"]["l2"]
    print(f"frozen ranking: variant={ranking_summary['selected_variant']} "
          f"l2={best_l2:g} features={selected_features} "
          "(selected on val in slice 3, not re-selected here)")

    history = train[train["day"] < rcfg.hist_end_day]
    label_rows = train[train["day"] >= rcfg.hist_end_day].reset_index(drop=True)
    stats_hist = build_feature_stats(history, items, cfg, rcfg)
    X_train = feature_matrix(label_rows, stats_hist)[:, cols]
    y_train = label_rows["clicked"].to_numpy(dtype=float)
    model = train_logreg(X_train, y_train, replace(rcfg, l2=best_l2))
    recorded = ranking_summary["weights_standardized"]
    max_w_diff = max(abs(float(w) - recorded[f])
                     for w, f in zip(model.weights, selected_features))
    print(f"retrain check vs slice-3 record: max |weight diff| = "
          f"{max_w_diff:.2e} (record rounded to 4 decimals)")
    assert max_w_diff < 5e-5, "retrained weights drifted from slice-3 record"

    # ---- 打分：特征统计只用全 train 期，与切片 3 逐字同一口径 ----
    stats_full = build_feature_stats(train, items, cfg, rcfg)
    R = build_click_matrix(train, cfg)
    u_pool = pool["user_id"].to_numpy()
    i_pool = pool["item_id"].to_numpy()
    assert (R[u_pool, i_pool] == 0).all(), "pool contains train-clicked items"
    X_pool = feature_matrix(pool, stats_full)[:, cols]
    rrf_pool = sum(1.0 / (60.0 + 1.0 / stats_full.rr[route][u_pool, i_pool])
                   for route in ("popularity", "itemcf", "mf"))
    pool_scores = {
        "popularity": stats_full.route_scores["popularity"][u_pool, i_pool],
        "rrf_fusion": rrf_pool,
        "logreg_ranking": predict_proba(model, X_pool),
    }
    ranked = {name: rank_pool(pool, scores)
              for name, scores in pool_scores.items()}

    # ---- val 对账：重算指标必须与切片 3 记录一致（口径没漂移的证据）----
    rel_val = relevant_new_clicks(val, R)
    print(f"\n-- val reconciliation (eval users={len(rel_val)}) --")
    for name in METHODS:
        met = {k: float(v.mean()) for k, v in
               per_user_metrics(ranked[name], rel_val, KS).items()}
        recorded_met = ranking_summary["ranking_on_val"][name]
        for key, value in met.items():
            assert abs(value - recorded_met[key]) < 5e-5, (name, key, value)
        print(f"{name:<16} NDCG@10={met['ndcg@10']:.4f} "
              f"Recall@10={met['recall@10']:.4f} (matches slice-3 record)")

    # ---- 到这里才读 test：只算相关集与指标，不回头改任何东西 ----
    test = pd.read_csv(data_dir / "test.csv")
    rel_test = relevant_new_clicks(test, R)
    test_click_users = set(test[test["clicked"] == 1]["user_id"].unique())
    counts = {
        "test_rows": int(len(test)),
        "test_clicks": int(test["clicked"].sum()),
        "test_ctr": r6(test["clicked"].mean()),
        "users_total": int(cfg.n_users),
        "users_with_test_click": len(test_click_users),
        "eval_users": len(rel_test),
        "users_click_only_train_seen": len(test_click_users - set(rel_test)),
        "users_no_test_click": int(cfg.n_users - len(test_click_users)),
        "relevant_total": int(sum(len(v) for v in rel_test.values())),
        "relevant_per_eval_user": r6(
            sum(len(v) for v in rel_test.values()) / len(rel_test)),
        "pool_rows": int(len(pool)),
        "pool_recall_ceiling_test": r6(pool_recall(pool, rel_test)),
    }
    print(f"\n-- test acceptance (days 12-13, frozen system) --")
    print(f"test rows={counts['test_rows']} CTR={counts['test_ctr']:.4f} "
          f"eval_users={counts['eval_users']}/{counts['users_total']} "
          f"relevant/user={counts['relevant_per_eval_user']:.2f} "
          f"pool_recall_ceiling={counts['pool_recall_ceiling_test']:.4f}")

    per_user = {name: per_user_metrics(ranked[name], rel_test, KS)
                for name in METHODS}
    results = {}
    for name in METHODS:
        met = {k: float(v.mean()) for k, v in per_user[name].items()}
        ci = bootstrap_mean_ci(per_user[name]["ndcg@10"], N_BOOT, BOOT_SEED)
        results[name] = {
            **{k: r6(v) for k, v in met.items()},
            "micro_recall@10": r6(micro_recall(ranked[name], rel_test, 10)),
            "coverage@10": r6(coverage_at_k(ranked[name], 10, cfg.n_items)),
            "coverage@20": r6(coverage_at_k(ranked[name], 20, cfg.n_items)),
            "ndcg@10_ci95": [r6(ci[0]), r6(ci[1])],
        }
        print(f"{name:<16} Recall@10={met['recall@10']:.4f} "
              f"NDCG@10={met['ndcg@10']:.4f} "
              f"[{ci[0]:.4f}, {ci[1]:.4f}] "
              f"Recall@20={met['recall@20']:.4f} NDCG@20={met['ndcg@20']:.4f} "
              f"coverage@10={results[name]['coverage@10']:.4f}")

    # ---- 配对 bootstrap：差的噪声（同一批用户，抵消共同波动）----
    print(f"\n-- paired bootstrap NDCG@10 diffs "
          f"({N_BOOT} resamples, seed={BOOT_SEED}) --")
    diffs = {}
    for a, b in (("logreg_ranking", "popularity"),
                 ("logreg_ranking", "rrf_fusion"),
                 ("rrf_fusion", "popularity")):
        d = paired_bootstrap_diff(per_user[a]["ndcg@10"],
                                  per_user[b]["ndcg@10"],
                                  N_BOOT, BOOT_SEED)
        diffs[f"{a}_minus_{b}"] = {k: r6(v) for k, v in d.items()}
        print(f"{a} - {b}: diff={d['diff']:+.4f} "
              f"95%CI=[{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}] "
              f"P(diff>0)={d['prob_diff_positive']:.3f}")

    # ---- pointwise 次指标：test 曝光上的 AUC（位置偏置未建模）----
    u_test = test["user_id"].to_numpy()
    i_test = test["item_id"].to_numpy()
    y_test = test["clicked"].to_numpy(dtype=float)
    X_test = feature_matrix(test, stats_full)[:, cols]
    p_test = predict_proba(model, X_test)
    rrf_test = sum(1.0 / (60.0 + 1.0 / stats_full.rr[route][u_test, i_test])
                   for route in ("popularity", "itemcf", "mf"))
    pointwise = {
        "popularity_auc": r6(auc(
            y_test, stats_full.route_scores["popularity"][u_test, i_test])),
        "rrf_fusion_auc": r6(auc(y_test, rrf_test)),
        "logreg_ranking_auc": r6(auc(y_test, p_test)),
        "logreg_ranking_logloss": r6(logloss(y_test, p_test)),
        "test_ctr": counts["test_ctr"],
    }
    print(f"\npointwise on test impressions: "
          f"popularity AUC={pointwise['popularity_auc']:.4f} "
          f"rrf AUC={pointwise['rrf_fusion_auc']:.4f} "
          f"logreg AUC={pointwise['logreg_ranking_auc']:.4f} "
          f"logloss={pointwise['logreg_ranking_logloss']:.4f}")

    # ---- 预注册判定：只看主指标，不被次指标带偏 ----
    primary = {name: float(per_user[name]["ndcg@10"].mean())
               for name in METHODS}
    default = decide_default_ranking(primary)
    print(f"\npre-registered decision: primary NDCG@10 "
          + ", ".join(f"{n}={primary[n]:.4f}" for n in METHODS)
          + f" -> default_ranking={default}")

    summary = {
        "synthetic": True,
        "note": "合成数据：指标只说明方法在这类结构下的行为，不代表真实平台效果",
        "protocol": {
            "system_frozen_at": "end of train period (days 0-9): candidate "
                                "pool, feature stats, recall scores and "
                                "ranking weights use train only",
            "ranking_selection": "variant/L2 selected on val in slice 3, "
                                 "read from ranking_summary.json, "
                                 "not re-selected here",
            "val_role": "reconciliation only: recomputed val metrics must "
                        "match slice-3 record",
            "test_role": "days 12-13 read only after all scoring; "
                         "no tuning/selection/threshold change on test",
            "relevant_set": "test-period clicks on items not clicked in "
                            "train (binary relevance)",
            "macro_average": "per-user metric averaged over users with "
                             ">=1 relevant item; other users counted "
                             "separately, not scored as 0",
            "coverage": "distinct items in top-K over all served users "
                        "(incl. cold) / n_items",
            "bootstrap": f"paired user-level bootstrap, {N_BOOT} resamples, "
                         f"seed={BOOT_SEED}; captures user sampling noise "
                         "only, not data-generation seed variation",
        },
        "pre_registration": {
            "registered": "2026-12-24 08:40 Asia/Shanghai, before opening test",
            "primary_metric": "NDCG@10 macro-averaged on test",
            "rule": "logreg stays default only if strictly above both "
                    "popularity and rrf_fusion; otherwise default falls "
                    "back to rrf_fusion; secondary metrics do not overturn",
        },
        "counts": counts,
        "val_reference_ndcg@10": {
            name: ranking_summary["ranking_on_val"][name]["ndcg@10"]
            for name in METHODS
        },
        "test_metrics": results,
        "paired_bootstrap_ndcg@10": diffs,
        "pointwise_test_impressions": pointwise,
        "decision": {
            "primary_ndcg@10": {n: r6(primary[n]) for n in METHODS},
            "default_ranking": default,
        },
        "limitations": [
            "frozen system is 2 days stale on test (val not folded into "
            "training); retraining on train+val would need a new holdout",
            "single synthetic dataset / single generation seed; bootstrap "
            "CI does not cover seed-to-seed variation",
            "exposure and position bias in the generating process are "
            "not corrected; offline gains may partly echo the old policy",
            "binary relevance from clicks only; no dwell/purchase signal",
        ],
    }
    (data_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {data_dir}/evaluation_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

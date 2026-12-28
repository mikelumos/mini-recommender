"""跑数据回流与再训练闭环（切片 7）。

时间线（模拟时钟，单位=天，与真实墙钟分开）：
- 特征截止 day10（只用 train 天 0-9），day10 给全部 300 用户
  各发一次 top-10（逐请求 rng_seed 固定可复现，5% 无探针
  对照桶按哈希分桶）；
- 点击 = 回放式模拟：served 物品在 val 期（天 10-11）被该
  用户真实点过（合成数据内点击）才记点击，click_day 用
  真实点击日。不是真实线上流量，位置考试概率未建模；
- 注入脏点击流演示 join 纪律：重复上报、孤儿点击、归因
  窗口外点击，计数全部进审计；
- cutoff day11 先 join 一次（负例 pending，演示标签没熟
  不许训），cutoff day12 标签成熟后建快照、探针隔离、
  主训练集再训练候选 v2；
- 门禁在 test 天 12-13 上做**回归对照**（切片 4 已打开过，
  不是未触碰的冻结 holdout，如实标注）：候选 NDCG@10 不低于
  旧模型（更新后特征）-0.002、ECE 不高于旧 +0.02、新物品
  Recall@10 不低于旧 -0.01，三条全过才算 candidate_ready_
  for_shadow；不自动替换线上模型（影子/灰度是切片 8）。
  容差按噪声量级预先写死在本脚本，不看结果后改。
- 特征更新：train + 回流曝光（主集全部 + 探针点击行；
  探针未点击不进特征印象，避免新物品被探针位惩罚）。

用法（项目根目录）：PYTHONPATH=src python3 scripts/run_feedback.py
合成数据；回放收益不代表真实线上收益。
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_recommender.cold_start import history_counts
from mini_recommender.config import DEFAULT_CONFIG
from mini_recommender.evaluation import per_user_metrics, relevant_new_clicks
from mini_recommender.feedback import (
    DEFAULT_FEEDBACK,
    assign_experiment_bucket,
    build_snapshot,
    calibration,
    flatten_responses,
    ips_readiness,
    join_feedback,
)
from mini_recommender.ranking import (
    FEATURE_NAMES,
    RankConfig,
    build_feature_stats,
    feature_matrix,
    rank_pool,
    train_logreg,
)
from mini_recommender.recall import build_click_matrix
from mini_recommender.serving import ModelBundle, RecommenderService

EVENT_DAY = 10
FEATURE_CUTOFF_DAY = 10
LABEL_WINDOW = DEFAULT_FEEDBACK.label_window_days
CANDIDATE_VERSION = "logreg_no_category_v2_candidate"
# 门禁容差（预先写死，见模块 docstring）
GATE_NDCG_TOL = 0.002
GATE_ECE_TOL = 0.02
GATE_NEW_ITEM_RECALL_TOL = 0.01


def build_service(data_dir: Path) -> RecommenderService:
    cfg = DEFAULT_CONFIG
    train = pd.read_csv(data_dir / "train.csv")
    items = pd.read_csv(data_dir / "items.csv")
    pool = pd.read_csv(data_dir / "recall_candidates.csv")
    bundle = ModelBundle.load(data_dir / "model_bundle.json")
    stats = build_feature_stats(train, items, cfg)
    clicked = (train[train["clicked"] == 1]
               .groupby("user_id")["item_id"].apply(set).to_dict())
    counts = history_counts(train, cfg.n_users, cfg.n_items,
                            cfg.n_categories)
    return RecommenderService(
        bundle, stats, pool, known_users=set(range(cfg.n_users)),
        clicked_by_user={int(u): set(v) for u, v in clicked.items()},
        feature_as_of="train_days_0-9",
        feature_cutoff_day=FEATURE_CUTOFF_DAY,
        clock=lambda: datetime(2026, 12, 27, tzinfo=timezone.utc),
        **counts)


def segment_ndcg(ranked, rel, users):
    sub = {u: rel[u] for u in users if u in rel}
    if not sub:
        return {"n_eval_users": 0, "ndcg@10": None, "recall@10": None}
    m = per_user_metrics(ranked, sub, ks=(10,))
    return {"n_eval_users": len(sub),
            "ndcg@10": round(float(m["ndcg@10"].mean()), 6),
            "recall@10": round(float(m["recall@10"].mean()), 6)}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "processed"
    cfg = DEFAULT_CONFIG
    train = pd.read_csv(data_dir / "train.csv")
    val = pd.read_csv(data_dir / "val.csv")
    test = pd.read_csv(data_dir / "test.csv")
    items = pd.read_csv(data_dir / "items.csv")
    pool = pd.read_csv(data_dir / "recall_candidates.csv")
    service = build_service(data_dir)
    old_bundle = service.bundle
    stats_old = service.stats

    # ---- day10 服务一轮（回放模拟的曝光侧）----
    responses = []
    buckets = {}
    for user_id in range(cfg.n_users):
        bucket = assign_experiment_bucket(user_id)
        buckets[user_id] = bucket
        responses.append(service.recommend(
            user_id, k=10, request_id=f"fb-day10-u{user_id}",
            event_time="simulated_day_10", event_day=EVENT_DAY,
            rng_seed=20261227 + user_id,
            probe_enabled=(bucket == "probe_enabled"),
            experiment_bucket=bucket))
    exposures = flatten_responses(responses)
    n_control = sum(1 for b in buckets.values()
                    if b == "control_no_probe")
    print(f"served day{EVENT_DAY}: requests={len(responses)} "
          f"exposures={len(exposures)} control_no_probe_users={n_control} "
          f"exploration_slots={int(exposures['is_exploration'].sum())}")

    # ---- 点击流（回放 + 脏注入，全部标注）----
    R = build_click_matrix(train, cfg)
    val_rel = relevant_new_clicks(val, R)
    first_click_day = (val[val["clicked"] == 1]
                       .groupby(["user_id", "item_id"])["day"].min())
    click_rows, matched = [], []
    for row in exposures.itertuples():
        if row.item_id in val_rel.get(row.user_id, set()):
            day = int(first_click_day.loc[(row.user_id, row.item_id)])
            click_rows.append({"request_id": row.request_id,
                               "item_id": row.item_id,
                               "click_day": day})
            matched.append((row.request_id, row.item_id))
    n_replay_clicks = len(click_rows)
    # 脏注入：每 10 条重复上报 1 条；5 条孤儿；3 条窗口外
    dup = [click_rows[i] for i in range(0, len(click_rows), 10)]
    orphans = [{"request_id": f"orphan-{i}", "item_id": i,
                "click_day": EVENT_DAY} for i in range(5)]
    served_keys = set(zip(exposures["request_id"],
                          exposures["item_id"]))
    late = []
    for row in exposures.itertuples():
        if (row.request_id, row.item_id) not in set(matched) \
                and len(late) < 3:
            late.append({"request_id": row.request_id,
                         "item_id": row.item_id,
                         "click_day": EVENT_DAY + LABEL_WINDOW + 1})
    clicks = pd.DataFrame(click_rows + dup + orphans + late)
    injection = {"replay_clicks": n_replay_clicks,
                 "duplicate_injected": len(dup),
                 "orphan_injected": len(orphans),
                 "late_injected": len(late)}
    print(f"click stream: {injection} total={len(clicks)}")

    # ---- pending 演示：cutoff day11 负例没熟 ----
    _, audit_early = join_feedback(exposures, clicks,
                                   cutoff_day=EVENT_DAY + 1)
    print(f"cutoff day{EVENT_DAY + 1}: mature={audit_early['mature_rows']} "
          f"pending={audit_early['pending_rows']} "
          f"(negatives not mature, training blocked)")

    # ---- cutoff day12：成熟 -> 快照 -> 探针隔离 ----
    labeled, audit = join_feedback(
        exposures, clicks, cutoff_day=EVENT_DAY + LABEL_WINDOW)
    main_set, probe_set, snapshot = build_snapshot(
        labeled, cutoff_day=EVENT_DAY + LABEL_WINDOW)
    print(f"cutoff day{EVENT_DAY + LABEL_WINDOW}: audit={audit}")
    print(f"snapshot: {snapshot['dataset_version']} "
          f"main={snapshot['main_rows']} pos={snapshot['main_positives']} "
          f"rate={snapshot['main_positive_rate']} "
          f"probe={snapshot['probe_rows']} "
          f"probe_clicks={snapshot['probe_clicks']}")

    # 探针统计与 IPS 就绪检查（v1 只报告不启用）
    probe_stats = {}
    for slot, g in probe_set.groupby("slot_type"):
        probe_stats[str(slot)] = {
            "rows": int(len(g)), "clicks": int(g["label"].sum()),
            "ctr": round(float(g["label"].mean()), 6)}
    new_item_clicks = (probe_set[probe_set["label"] == 1]
                       .groupby("item_id").size()
                       .sort_values(ascending=False))
    ips = ips_readiness(probe_set["propensity"].to_numpy(dtype=float),
                        n_positives=int(probe_set["label"].sum()))
    print(f"probe by slot: {probe_stats}")
    print(f"ips readiness: {ips}")

    # ---- 再训练候选（主集，特征=服务时快照，变体不变不重选）----
    cols = [FEATURE_NAMES.index(f) for f in old_bundle.feature_names]
    X_main = feature_matrix(main_set, stats_old)[:, cols]
    y_main = main_set["label"].to_numpy(dtype=float)
    model = train_logreg(
        X_main, y_main, RankConfig(l2=0.0),
        sample_weight=main_set["sample_weight"].to_numpy(dtype=float))
    candidate = ModelBundle.from_model(
        model, old_bundle.feature_names,
        model_version=CANDIDATE_VERSION,
        train_window=(f"feedback day{EVENT_DAY} served exposures, "
                      f"labels replay val days10-11, "
                      f"features cutoff day{FEATURE_CUTOFF_DAY}"),
        variant=old_bundle.variant,
        extra={"synthetic": True,
               "dataset_version": snapshot["dataset_version"],
               "inclusion_rule_version":
                   snapshot["inclusion_rule_version"],
               "sample_weight_policy":
                   snapshot["sample_weight_policy"],
               "negative_sampling": snapshot["negative_sampling"],
               "train_rows": snapshot["main_rows"],
               "train_positives": snapshot["main_positives"],
               "note": "candidate only; not auto-promoted, "
                       "shadow/gray in slice 8"})
    candidate.save(data_dir / "model_bundle_candidate_v2.json")
    print(f"candidate trained: rows={len(y_main)} "
          f"pos={int(y_main.sum())} logloss={model.train_logloss:.4f} "
          f"weights={np.round(model.weights, 4).tolist()} "
          f"bias={model.bias:.4f}")

    # ---- 回归对照（test 天12-13，切片4已打开，非冻结 holdout）----
    # 特征更新：train + 主集曝光 + 探针点击行
    fb_history = pd.concat([
        main_set[["user_id", "item_id", "category_id", "label"]],
        probe_set[probe_set["label"] == 1][
            ["user_id", "item_id", "category_id", "label"]],
    ]).rename(columns={"label": "clicked"})
    history_updated = pd.concat(
        [train[["user_id", "item_id", "category_id", "clicked"]],
         fb_history], ignore_index=True)
    stats_updated = build_feature_stats(history_updated, items, cfg)
    test_rel = relevant_new_clicks(test, R)
    X_pool_old = feature_matrix(pool, stats_old)
    X_pool_upd = feature_matrix(pool, stats_updated)
    ranked_old_ref = rank_pool(pool, old_bundle.predict_proba(X_pool_old))
    ranked_old = rank_pool(pool, old_bundle.predict_proba(X_pool_upd))
    ranked_new = rank_pool(pool, candidate.predict_proba(X_pool_upd))

    user_state = {r["user_id"]: r["user_state"] for r in responses}
    warm_users = [u for u, s in user_state.items() if s == "warm"]
    cold_users = [u for u, s in user_state.items() if s != "warm"]
    # 新物品段：test 相关里在 day10 仍是冷物品的
    cold_items = {i for i in range(cfg.n_items)
                  if service.item_state(i) in ("unseen_entity",
                                               "seen_no_positive")}
    new_item_rel = {u: rel & cold_items
                    for u, rel in test_rel.items() if rel & cold_items}

    def new_item_recall(ranked):
        if not new_item_rel:
            return None
        vals = [len(set(ranked.get(u, [])[:10]) & rel) / len(rel)
                for u, rel in new_item_rel.items()]
        return round(float(np.mean(vals)), 6)

    def top10_calibration(bundle, X_pool):
        scores = bundle.predict_proba(X_pool)
        ranked = rank_pool(pool, scores)
        score_map = {(int(u), int(i)): float(s) for u, i, s in
                     zip(pool["user_id"], pool["item_id"], scores)}
        ys, ps = [], []
        for u, lst in ranked.items():
            for item_id in lst[:10]:
                ys.append(1.0 if item_id in test_rel.get(u, set())
                          else 0.0)
                ps.append(score_map[(u, item_id)])
        return calibration(np.array(ys), np.array(ps))

    holdout = {
        "note": "test days12-13 already opened in slice 4; "
                "regression comparison only, not untouched holdout",
        "old_bundle_old_features_reference":
            segment_ndcg(ranked_old_ref, test_rel, list(test_rel)),
        "old_bundle_updated_features":
            segment_ndcg(ranked_old, test_rel, list(test_rel)),
        "candidate_updated_features":
            segment_ndcg(ranked_new, test_rel, list(test_rel)),
        "warm_segment": {
            "old": segment_ndcg(ranked_old, test_rel, warm_users),
            "candidate": segment_ndcg(ranked_new, test_rel, warm_users)},
        "cold_segment": {
            "old": segment_ndcg(ranked_old, test_rel, cold_users),
            "candidate": segment_ndcg(ranked_new, test_rel,
                                      cold_users)},
        "new_item_segment": {
            "n_eval_users": len(new_item_rel),
            "cold_items_at_day10": len(cold_items),
            "old_recall@10": new_item_recall(ranked_old),
            "candidate_recall@10": new_item_recall(ranked_new)},
        "calibration_top10": {
            "old": top10_calibration(old_bundle, X_pool_upd),
            "candidate": top10_calibration(candidate, X_pool_upd),
            "note": "label = test relevant hit; replay label "
                    "definition differs from click probability, "
                    "compare old vs candidate only"},
    }
    old_m = holdout["old_bundle_updated_features"]
    new_m = holdout["candidate_updated_features"]
    gate_checks = {
        "ndcg@10_not_worse_than_old_minus_tol":
            bool(new_m["ndcg@10"] >= old_m["ndcg@10"] - GATE_NDCG_TOL),
        "ece_not_worse_than_old_plus_tol":
            bool(holdout["calibration_top10"]["candidate"]["ece"]
                 <= holdout["calibration_top10"]["old"]["ece"]
                 + GATE_ECE_TOL),
        "new_item_recall_not_worse_than_old_minus_tol":
            bool((holdout["new_item_segment"]["candidate_recall@10"]
                  or 0.0)
                 >= (holdout["new_item_segment"]["old_recall@10"]
                     or 0.0) - GATE_NEW_ITEM_RECALL_TOL),
    }
    gate_passed = all(gate_checks.values())
    decision = ("candidate_ready_for_shadow" if gate_passed
                else "keep_old_bundle")
    print(f"holdout old={old_m} candidate={new_m}")
    print(f"gate checks={gate_checks} decision={decision}")

    summary = {
        "synthetic": True,
        "feedback_mode": "replay_simulation_val_clicks_not_online_traffic",
        "event_day": EVENT_DAY,
        "feature_cutoff_day": FEATURE_CUTOFF_DAY,
        "requests": len(responses),
        "exposures": int(len(exposures)),
        "control_no_probe_users": int(n_control),
        "exploration_slots": int(exposures["is_exploration"].sum()),
        "click_injection": injection,
        "audit_cutoff_day11": audit_early,
        "audit_cutoff_day12": audit,
        "snapshot": snapshot,
        "probe_by_slot": probe_stats,
        "probe_new_item_clicks": {str(int(k)): int(v) for k, v in
                                  new_item_clicks.items()},
        "ips_readiness": ips,
        "candidate": {
            "model_version": CANDIDATE_VERSION,
            "weights": [round(float(x), 6) for x in model.weights],
            "bias": round(float(model.bias), 6),
            "train_logloss": round(float(model.train_logloss), 6),
            "old_weights": [round(float(x), 6)
                            for x in old_bundle.weights],
            "old_bias": round(float(old_bundle.bias), 6),
        },
        "holdout_regression": holdout,
        "gate": {"tolerances": {"ndcg@10": GATE_NDCG_TOL,
                                "ece": GATE_ECE_TOL,
                                "new_item_recall@10":
                                    GATE_NEW_ITEM_RECALL_TOL},
                 "checks": gate_checks,
                 "passed": gate_passed,
                 "decision": decision,
                 "auto_promoted": False},
    }
    (data_dir / "feedback_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"wrote {data_dir}/feedback_summary.json and "
          f"model_bundle_candidate_v2.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

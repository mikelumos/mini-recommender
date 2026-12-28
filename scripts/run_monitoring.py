"""跑监控与回滚（切片 8）。

场景（合成数据 + 回放模拟，沿用切片 7 口径，不是真实流量）：
1. 截距影子候选：只在回流主集上拟合旧模型截距平移，
   test 天 12-13 只评估（回归对照，切片 4 已打开）；
   断言 top-10 与旧模型逐用户完全一致（截距不动名次）。
2. 影子对比：旧 vs v2 重训候选、旧 vs 截距候选的分数
   PSI / top10 重合（同快照同特征，影子输出不进回流）。
3. 硬门禁词典序：v2 候选（校准好但 NDCG 跌）应被拦；
   截距候选（NDCG 不变、ECE 修好）应过；cold/new_item
   segment 样本不足只报警。
4. 漂移 PSI：特征更新前后 + 故障注入（热门度特征 ×10）。
5. 故障注入矩阵：每个硬门禁配一个故障 + 健康基线防误拦；
   报警项故障只报警不拦。
6. 原子 bundle 回滚演练：注册旧版 → 切截距版 → 探针核对
   回显版本 → 回滚 → 再核对；latch + 人工复位。
7. 预注册性能回滚：判定点前不判、曝光不足不判、持续
   跌幅到点才回滚（模拟窗口，标注）。
8. 看板防假绿：正常行 / 日志缺失 unknown / 过期 stale。

用法（项目根目录）：PYTHONPATH=src python3 scripts/run_monitoring.py
"""

import copy
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_recommender.config import DEFAULT_CONFIG
from mini_recommender.evaluation import per_user_metrics, relevant_new_clicks
from mini_recommender.feedback import (
    assign_experiment_bucket,
    build_snapshot,
    calibration,
    flatten_responses,
    join_feedback,
)
from mini_recommender.monitoring import (
    DEFAULT_GATE,
    AlertManager,
    BundleRegistry,
    DeploymentBundle,
    dashboard_ratio,
    evaluate_gates,
    fit_intercept_shift,
    performance_rollback,
    psi,
    shadow_compare,
)
from mini_recommender.ranking import (
    FEATURE_NAMES,
    build_feature_stats,
    feature_matrix,
    rank_pool,
)
from mini_recommender.recall import build_click_matrix
from mini_recommender.serving import (
    FEATURE_VERSION,
    POLICY_VERSION,
    ModelBundle,
)

EVENT_DAY = 10
LABEL_WINDOW = 2
INTERCEPT_VERSION = "logreg_no_category_v1_intercept_calibrated"


def load_run_feedback():
    path = Path(__file__).resolve().parent / "run_feedback.py"
    spec = importlib.util.spec_from_file_location("run_feedback", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def replay_main_set(service, data_dir: Path):
    """与切片 7 完全相同的 day10 服务 + 回放点击 + 快照，
    保证截距在同一主集上拟合（同种子逐请求 rng）。"""
    cfg = DEFAULT_CONFIG
    train = pd.read_csv(data_dir / "train.csv")
    val = pd.read_csv(data_dir / "val.csv")
    responses = []
    for user_id in range(cfg.n_users):
        bucket = assign_experiment_bucket(user_id)
        responses.append(service.recommend(
            user_id, k=10, request_id=f"fb-day10-u{user_id}",
            event_time="simulated_day_10", event_day=EVENT_DAY,
            rng_seed=20261227 + user_id,
            probe_enabled=(bucket == "probe_enabled"),
            experiment_bucket=bucket))
    exposures = flatten_responses(responses)
    R = build_click_matrix(train, cfg)
    val_rel = relevant_new_clicks(val, R)
    first_click_day = (val[val["clicked"] == 1]
                       .groupby(["user_id", "item_id"])["day"].min())
    click_rows = []
    for row in exposures.itertuples():
        if row.item_id in val_rel.get(row.user_id, set()):
            click_rows.append({
                "request_id": row.request_id, "item_id": row.item_id,
                "click_day": int(first_click_day.loc[
                    (row.user_id, row.item_id)])})
    labeled, audit = join_feedback(exposures, pd.DataFrame(click_rows),
                                   cutoff_day=EVENT_DAY + LABEL_WINDOW)
    main_set, probe_set, snapshot = build_snapshot(
        labeled, cutoff_day=EVENT_DAY + LABEL_WINDOW)
    return responses, exposures, main_set, probe_set, snapshot, audit


def top10_calibration(bundle, pool, X_pool, test_rel):
    scores = bundle.predict_proba(X_pool)
    ranked = rank_pool(pool, scores)
    score_map = {(int(u), int(i)): float(s) for u, i, s in
                 zip(pool["user_id"], pool["item_id"], scores)}
    ys, ps = [], []
    for u, lst in ranked.items():
        for item_id in lst[:10]:
            ys.append(1.0 if item_id in test_rel.get(u, set()) else 0.0)
            ps.append(score_map[(u, item_id)])
    return calibration(np.array(ys), np.array(ps)), ranked, scores


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "processed"
    cfg = DEFAULT_CONFIG
    gate = DEFAULT_GATE
    rf = load_run_feedback()
    service = rf.build_service(data_dir)
    old_bundle = service.bundle
    stats_old = service.stats
    candidate_v2 = ModelBundle.load(
        data_dir / "model_bundle_candidate_v2.json")
    feedback_summary = json.loads(
        (data_dir / "feedback_summary.json").read_text(encoding="utf-8"))

    responses, exposures, main_set, probe_set, snapshot, audit = \
        replay_main_set(service, data_dir)
    assert snapshot["dataset_version"] == \
        feedback_summary["snapshot"]["dataset_version"], \
        "replay must reproduce slice 7 snapshot exactly"
    print(f"replay reproduced slice7 snapshot {snapshot['dataset_version']} "
          f"main={snapshot['main_rows']} pos={snapshot['main_positives']}")

    # ---- 1. 截距影子候选：主集 logreg 行拟合，test 只评估 ----
    logreg_rows = main_set[main_set["score_type"] == "logreg_probability"]
    p_main = np.clip(logreg_rows["score"].to_numpy(dtype=float),
                     1e-9, 1 - 1e-9)
    logits_main = np.log(p_main / (1 - p_main))
    y_main = logreg_rows["label"].to_numpy(dtype=float)
    delta = fit_intercept_shift(logits_main, y_main)
    intercept_bundle = ModelBundle(
        model_version=INTERCEPT_VERSION,
        feature_names=list(old_bundle.feature_names),
        weights=old_bundle.weights.copy(),
        bias=float(old_bundle.bias + delta),
        mean=old_bundle.mean.copy(), std=old_bundle.std.copy(),
        train_window=("intercept fitted on feedback main set "
                      f"{snapshot['dataset_version']}; weights frozen "
                      "from logreg_no_category_v1"),
        variant=old_bundle.variant,
        extra={"synthetic": True,
               "intercept_shift": round(delta, 6),
               "fit_rows": int(len(y_main)),
               "fit_positives": int(y_main.sum()),
               "note": "shadow candidate; ranking identical to v1 "
                       "by construction"})
    intercept_bundle.save(
        data_dir / "model_bundle_intercept_calibrated.json")
    print(f"intercept shift delta={delta:+.4f} "
          f"bias {old_bundle.bias:.4f} -> {intercept_bundle.bias:.4f} "
          f"(fit rows={len(y_main)} pos={int(y_main.sum())})")

    # 特征更新（与切片 7 同口径）+ test 回归对照
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    items = pd.read_csv(data_dir / "items.csv")
    pool = pd.read_csv(data_dir / "recall_candidates.csv")
    fb_history = pd.concat([
        main_set[["user_id", "item_id", "category_id", "label"]],
        probe_set[probe_set["label"] == 1][
            ["user_id", "item_id", "category_id", "label"]],
    ]).rename(columns={"label": "clicked"})
    history_updated = pd.concat(
        [train[["user_id", "item_id", "category_id", "clicked"]],
         fb_history], ignore_index=True)
    stats_updated = build_feature_stats(history_updated, items, cfg)
    R = build_click_matrix(train, cfg)
    test_rel = relevant_new_clicks(test, R)
    X_pool_old = feature_matrix(pool, stats_old)
    X_pool_upd = feature_matrix(pool, stats_updated)

    cal_old, ranked_old, scores_old = top10_calibration(
        old_bundle, pool, X_pool_upd, test_rel)
    cal_int, ranked_int, scores_int = top10_calibration(
        intercept_bundle, pool, X_pool_upd, test_rel)
    cal_v2, ranked_v2, scores_v2 = top10_calibration(
        candidate_v2, pool, X_pool_upd, test_rel)
    top10_identical = all(ranked_old[u][:10] == ranked_int[u][:10]
                          for u in ranked_old)
    assert top10_identical, "intercept shift must not change ranking"
    m_old = per_user_metrics(ranked_old, test_rel, ks=(10,))
    m_int = per_user_metrics(ranked_int, test_rel, ks=(10,))
    m_v2 = per_user_metrics(ranked_v2, test_rel, ks=(10,))
    ndcg_old = float(m_old["ndcg@10"].mean())
    ndcg_int = float(m_int["ndcg@10"].mean())
    ndcg_v2 = float(m_v2["ndcg@10"].mean())
    print(f"test regression: ndcg@10 old={ndcg_old:.4f} "
          f"intercept={ndcg_int:.4f} v2={ndcg_v2:.4f}; "
          f"ECE old={cal_old['ece']:.4f} intercept={cal_int['ece']:.4f} "
          f"v2={cal_v2['ece']:.4f}; top10 identical={top10_identical}")

    # ---- 2. 影子对比（同快照同特征；影子不进曝光/回流）----
    shadow_v2 = shadow_compare(scores_old, scores_v2,
                               ranked_old, ranked_v2)
    shadow_int = shadow_compare(scores_old, scores_int,
                                ranked_old, ranked_int)
    t0 = time.perf_counter()
    for _ in range(20):
        intercept_bundle.predict_proba(X_pool_upd)
    shadow_ms_per_pool = (time.perf_counter() - t0) / 20 * 1000
    print(f"shadow old->v2: {shadow_v2}")
    print(f"shadow old->intercept: {shadow_int} "
          f"extra scoring {shadow_ms_per_pool:.2f}ms/pool(17130 rows)")

    # ---- 3. 漂移 PSI：特征更新前后 + 故障注入 ----
    feature_psi = {}
    for j, name in enumerate(FEATURE_NAMES):
        feature_psi[name] = round(
            psi(X_pool_old[:, j], X_pool_upd[:, j]), 6)
    pop_idx = FEATURE_NAMES.index("item_pop_log")
    psi_fault = round(psi(X_pool_old[:, pop_idx],
                          X_pool_upd[:, pop_idx] * 10), 6)
    psi_max = max(feature_psi.values())
    print(f"feature PSI (stats update): {feature_psi} max={psi_max}")
    print(f"fault injection item_pop_log x10: PSI={psi_fault}")

    # ---- 4. 硬门禁：v2 应拦、截距应过 ----
    user_state = {r["user_id"]: r["user_state"] for r in responses}
    warm_users = [u for u, s in user_state.items() if s == "warm"]
    cold_users = [u for u, s in user_state.items() if s != "warm"]

    def seg_ndcg(ranked, users):
        sub = {u: test_rel[u] for u in users if u in test_rel}
        if not sub:
            return {"n_eval_users": 0, "ndcg10": None}
        m = per_user_metrics(ranked, sub, ks=(10,))
        return {"n_eval_users": len(sub),
                "ndcg10": float(m["ndcg@10"].mean())}

    cold_items = {i for i in range(cfg.n_items)
                  if service.item_state(i) in ("unseen_entity",
                                               "seen_no_positive")}
    new_item_rel = {u: rel & cold_items
                    for u, rel in test_rel.items() if rel & cold_items}
    latencies = np.array([r["latency_ms"] for r in responses])
    p99 = float(np.quantile(latencies, 0.99))
    missing_prop = float(exposures.loc[
        exposures["is_exploration"], "propensity"].isna().mean())
    base_metrics = {
        "data": {"leakage_rows": 0,
                 "missing_propensity_rate": missing_prop},
        "service": {"error_rate": 0.0, "p99_latency_ms": round(p99, 3)},
        "primary": {"old_ndcg10": ndcg_old, "new_ndcg10": ndcg_int},
        "segments": {
            "warm": {"old_ndcg10": seg_ndcg(ranked_old, warm_users)["ndcg10"],
                     "new_ndcg10": seg_ndcg(ranked_int, warm_users)["ndcg10"],
                     "n_eval_users": seg_ndcg(ranked_old, warm_users)["n_eval_users"]},
            "cold": {"old_ndcg10": seg_ndcg(ranked_old, cold_users)["ndcg10"],
                     "new_ndcg10": seg_ndcg(ranked_int, cold_users)["ndcg10"],
                     "n_eval_users": seg_ndcg(ranked_old, cold_users)["n_eval_users"]},
            "new_item": {"old_ndcg10": 0.0, "new_ndcg10": 0.0,
                         "n_eval_users": len(new_item_rel)},
        },
        "ece_new": cal_int["ece"],
        "alarms": {"feature_psi_max": psi_max,
                   "shadow_overlap": shadow_int["top10_overlap_mean"],
                   "ctr_rel_change": 0.0},
    }
    gate_intercept = evaluate_gates(base_metrics, gate)
    v2_metrics = copy.deepcopy(base_metrics)
    v2_metrics["primary"]["new_ndcg10"] = ndcg_v2
    v2_metrics["segments"]["warm"]["new_ndcg10"] = \
        seg_ndcg(ranked_v2, warm_users)["ndcg10"]
    v2_metrics["ece_new"] = cal_v2["ece"]
    v2_metrics["alarms"]["shadow_overlap"] = \
        shadow_v2["top10_overlap_mean"]
    gate_v2 = evaluate_gates(v2_metrics, gate)
    print(f"gate intercept candidate: {gate_intercept['decision']} "
          f"alarms={gate_intercept['alarms']}")
    print(f"gate v2 candidate: {gate_v2['decision']} "
          f"hard_failed={gate_v2['hard_failed']} "
          f"(ECE {cal_v2['ece']:.4f} passes ceiling but cannot "
          "offset NDCG drop)")

    # ---- 5. 故障注入矩阵 ----
    faults = {}

    def run_fault(name, mutate):
        m = copy.deepcopy(base_metrics)
        mutate(m)
        faults[name] = evaluate_gates(m, gate)["decision"]

    faults["healthy_baseline"] = gate_intercept["decision"]
    run_fault("data_leakage_rows_5",
              lambda m: m["data"].update(leakage_rows=5))
    run_fault("missing_propensity_2pct",
              lambda m: m["data"].update(missing_propensity_rate=0.02))
    run_fault("error_rate_5pct",
              lambda m: m["service"].update(error_rate=0.05))
    run_fault("p99_latency_900ms",
              lambda m: m["service"].update(p99_latency_ms=900.0))
    run_fault("primary_ndcg_drop_0.01",
              lambda m: m["primary"].update(
                  new_ndcg10=m["primary"]["old_ndcg10"] - 0.01))
    run_fault("warm_segment_drop_0.05",
              lambda m: m["segments"]["warm"].update(
                  new_ndcg10=m["segments"]["warm"]["old_ndcg10"] - 0.05))
    run_fault("cold_segment_drop_tiny_n",
              lambda m: m["segments"]["cold"].update(new_ndcg10=0.0))
    run_fault("ece_0.20",
              lambda m: m.update(ece_new=0.20))
    run_fault("drift_psi_fault_only",
              lambda m: m["alarms"].update(feature_psi_max=psi_fault))
    run_fault("ctr_drop_30pct_short_window",
              lambda m: m["alarms"].update(ctr_rel_change=-0.30))
    run_fault("missing_service_metrics",
              lambda m: m.update(service={}))
    print(f"fault injection: {faults}")

    # ---- 6. 原子 bundle 回滚演练 + latch ----
    def deployment(version, bundle, shift=0.0):
        return DeploymentBundle(
            deployment_version=version,
            model_bundle=bundle.to_dict(),
            feature_version=FEATURE_VERSION,
            policy_version=POLICY_VERSION,
            gate_config_version=gate.version,
            gate_config_hash=gate.content_hash(),
            intercept_shift=round(shift, 6))

    drill = {}
    with tempfile.TemporaryDirectory() as tmp:
        registry = BundleRegistry(tmp)
        registry.register(deployment("deploy_v1", old_bundle))
        registry.register(deployment("deploy_v1_intercept",
                                     intercept_bundle, delta))
        registry.switch("deploy_v1", expected_current=None)
        drill["initial"] = registry.verify_serving(
            lambda: registry.current()["deployment_version"])
        registry.switch("deploy_v1_intercept",
                        expected_current="deploy_v1")
        drill["after_switch"] = registry.verify_serving(
            lambda: registry.current()["deployment_version"])
        try:
            registry.switch("deploy_v1", expected_current="deploy_v1")
            drill["blind_switch_refused"] = False
        except ValueError:
            drill["blind_switch_refused"] = True
        registry.rollback()
        drill["after_rollback"] = registry.verify_serving(
            lambda: registry.current()["deployment_version"])
        drill["history"] = registry.current()["history"]
    alerts = AlertManager()
    fired = [alerts.fire("drift_psi", t) for t in (0, 60, 7200)]
    latch_first = alerts.trigger_rollback("service_safety drill")
    latch_second = alerts.trigger_rollback("again while latched")
    alerts.manual_reset()
    latch_after_reset = alerts.trigger_rollback("after manual reset")
    drill["alert_dedup"] = {"fired": fired,
                            "suppressed": alerts.suppressed_counts()}
    drill["latch"] = {"first": latch_first,
                      "second_while_latched": latch_second,
                      "after_manual_reset": latch_after_reset}
    print(f"rollback drill: {drill}")

    # ---- 7. 预注册性能回滚（模拟窗口）----
    bad_windows = [{"exposures": 12000, "ctr_rel_change": -0.15},
                   {"exposures": 12000, "ctr_rel_change": -0.12}]
    perf = {
        "before_decision_point": performance_rollback(
            bad_windows, decision_point_reached=False, cfg=gate),
        "at_decision_point_sustained_drop": performance_rollback(
            bad_windows, decision_point_reached=True, cfg=gate),
        "at_decision_point_one_window": performance_rollback(
            bad_windows[:1], decision_point_reached=True, cfg=gate),
        "synthetic_replay_exposures": performance_rollback(
            [{"exposures": int(len(exposures)),
              "ctr_rel_change": -0.15}] * 2,
            decision_point_reached=True, cfg=gate),
    }
    print(f"performance rollback (simulated windows): "
          f"{ {k: v['decision'] for k, v in perf.items()} }")

    # ---- 8. 看板防假绿 ----
    now = 1_000_000.0
    dashboard = [
        dashboard_ratio("ctr", int(audit["matched_clicks_in_window"]),
                        int(len(exposures)), window="simulated_day_10",
                        segment="all",
                        last_event_seconds=now - 60, now_seconds=now),
        dashboard_ratio("ctr_missing_logs", None, None,
                        window="simulated_day_10", segment="all",
                        last_event_seconds=None, now_seconds=now),
        dashboard_ratio("fallback_rate", 8, 300,
                        window="simulated_day_10", segment="all",
                        last_event_seconds=now - 7200, now_seconds=now),
        dashboard_ratio("probe_ctr", int(probe_set["label"].sum()),
                        int(len(probe_set)), window="simulated_day_10",
                        segment="probe",
                        last_event_seconds=now - 60, now_seconds=now),
    ]
    print(f"dashboard: {[(d['name'], d['value'], d['status']) for d in dashboard]}")

    # summary 不落易变的实测延迟数值（只落是否在预算内），
    # 保证同输入重跑 md5 不变；真实延迟打印在 stdout。
    import re as _re

    def scrub_gate(g):
        g = copy.deepcopy(g)
        for c in g["checks"]:
            c["detail"] = _re.sub(r"p99_latency_ms=[0-9.]+",
                                  "p99_latency_ms=<measured,see stdout>",
                                  c["detail"])
        return g

    summary = {
        "synthetic": True,
        "mode": "replay_simulation_plus_fault_injection_not_online",
        "gate_config_version": gate.version,
        "gate_config_hash": gate.content_hash(),
        "ece_bin_edges": list(__import__(
            "mini_recommender.monitoring", fromlist=["ECE_BIN_EDGES"]
        ).ECE_BIN_EDGES),
        "intercept_candidate": {
            "model_version": INTERCEPT_VERSION,
            "intercept_shift": round(delta, 6),
            "bias_old": round(float(old_bundle.bias), 6),
            "bias_new": round(float(intercept_bundle.bias), 6),
            "fit_dataset_version": snapshot["dataset_version"],
            "fit_rows": int(len(y_main)),
            "fit_positives": int(y_main.sum()),
            "top10_identical_to_old": top10_identical,
        },
        "test_regression": {
            "note": "test days12-13 opened in slice 4; regression "
                    "comparison only, not untouched holdout",
            "n_eval_users": len(test_rel),
            "ndcg@10": {"old": round(ndcg_old, 6),
                        "intercept": round(ndcg_int, 6),
                        "v2_candidate": round(ndcg_v2, 6)},
            "ece_top10": {"old": cal_old["ece"],
                          "intercept": cal_int["ece"],
                          "v2_candidate": cal_v2["ece"]},
            "ece_bins_intercept": cal_int["bins"],
        },
        "shadow": {"old_to_v2": shadow_v2,
                   "old_to_intercept": shadow_int,
                   "extra_scoring_note": "measured in stdout; "
                       "volatile latency not stored",
                   "isolation": "shadow scores computed offline on "
                                "same snapshot; never entered "
                                "exposures/propensity/feedback"},
        "drift_psi": {"feature_psi_stats_update": feature_psi,
                      "feature_psi_max": psi_max,
                      "fault_item_pop_log_x10": psi_fault},
        "gates": {"intercept_candidate": scrub_gate(gate_intercept),
                  "v2_candidate": scrub_gate(gate_v2)},
        "fault_injection_decisions": faults,
        "rollback_drill": drill,
        "performance_rollback_simulated": perf,
        "dashboard": dashboard,
        "service_observed": {
            "requests": len(responses),
            "exposures": int(len(exposures)),
            "p99_within_budget": bool(p99 <= gate.p99_latency_ms_max),
            "p99_budget_ms": gate.p99_latency_ms_max,
            "missing_propensity_rate_exploration": missing_prop,
        },
    }
    (data_dir / "monitoring_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"wrote {data_dir}/monitoring_summary.json and "
          "model_bundle_intercept_calibrated.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

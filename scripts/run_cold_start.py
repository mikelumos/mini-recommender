"""冷启动分层兜底评估（切片 6）：自然段审计 + 受控实体遮蔽模拟。

为什么要模拟：合成数据 train 期 300 用户/200 物品全部出现过，
零点击用户 1 人、零点击物品 13 个，val/test 里他们的点击行
几乎为 0——自然时间切分的冷启动段不可估，硬报 NDCG 是编数。
本脚本先把自然段样本量如实报出来，再用遮蔽模拟估效果：

遮蔽卫生（缺一条结论就不成立）：
- 被遮用户/物品按活跃度/热度分层抽（不是只抽热门或只抽冷门）；
- 遮蔽后热门榜、召回三路、共现/统计特征全部在遮蔽后历史重算；
- 排序模型在遮蔽后历史重训，标准化 mean/std 一并重算；
- 实体状态只用遮蔽后（打分时点前）计数判定；
- 5 个种子重复，报均值与种子间波动，不拿单种子当结论。

段定义（相关集 = val+test 天 10-13 的未来点击）：
- new_user：被遮用户，相关 = 未来点过的非被遮物品；
- new_item：未遮用户，相关 = 未来点过的被遮物品；
- both_new：被遮用户，相关 = 未来点过的被遮物品；
- warm_guardrail：未遮用户，相关 = 未来点过的非被遮物品，
  比「logreg+1 格探针」vs「纯 logreg」，量探针的暖用户成本。
每段只和同段热门基线配对比较（同一批用户、同一相关集）；
热门基线 = 遮蔽后热门榜（排除该用户遮蔽后历史点过的）。
候选覆盖率 = 相关物品进召回候选池的比例（排序前）；
coverage@10 = 前 10 名不同物品数 / 全库。
合成数据；模拟数字不代表真实冷启动收益。
用法（项目根目录）：PYTHONPATH=src python3 scripts/run_cold_start.py
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_recommender.cold_start import (  # noqa: E402
    classify_entity,
    history_counts,
    ndcg_at_k,
    stratified_sample,
)
from mini_recommender.config import DEFAULT_CONFIG  # noqa: E402
from mini_recommender.ranking import (  # noqa: E402
    DEFAULT_RANK,
    FEATURE_NAMES,
    RankConfig,
    build_feature_stats,
    feature_matrix,
    train_logreg,
)
from mini_recommender.recall import (  # noqa: E402
    build_candidate_pool,
    build_click_matrix,
)
from mini_recommender.serving import ModelBundle, RecommenderService  # noqa: E402

SELECTED = ["item_pop_log", "item_ctr_smooth",
            "rr_popularity", "rr_itemcf", "rr_mf"]  # 切片 3 val 选型，不重选
SEEDS = [20261226 + i for i in range(5)]
N_MASK_USERS = 30   # 10%
N_MASK_ITEMS = 20   # 10%
K = 10


def natural_audit(train, future, cfg) -> dict:
    counts = history_counts(train, cfg.n_users, cfg.n_items,
                            cfg.n_categories)
    user_states = [classify_entity(int(counts["user_impressions"][u]),
                                   int(counts["user_click_counts"][u]))
                   for u in range(cfg.n_users)]
    item_states = [classify_entity(int(counts["item_impressions"][i]),
                                   int(counts["item_click_counts"][i]))
                   for i in range(cfg.n_items)]
    cold_users = {u for u, s in enumerate(user_states) if s != "warm"}
    cold_items = {i for i, s in enumerate(item_states) if s != "warm"}
    zero_users = {u for u, s in enumerate(user_states)
                  if s == "seen_no_positive"}
    zero_items = {i for i, s in enumerate(item_states)
                  if s == "seen_no_positive"}
    clicks = future[future["clicked"] == 1]
    return {
        "train_users_seen": int((counts["user_impressions"] > 0).sum()),
        "train_items_seen": int((counts["item_impressions"] > 0).sum()),
        "unseen_users": user_states.count("unseen_entity"),
        "seen_no_positive_users": user_states.count("seen_no_positive"),
        "short_history_users": user_states.count("short_history"),
        "unseen_items": item_states.count("unseen_entity"),
        "seen_no_positive_items": item_states.count("seen_no_positive"),
        "short_history_items": item_states.count("short_history"),
        "future_clicks_by_cold_users":
            int(clicks["user_id"].isin(cold_users).sum()),
        "future_clicks_on_cold_items":
            int(clicks["item_id"].isin(cold_items).sum()),
        "future_clicks_by_seen_no_positive_users":
            int(clicks["user_id"].isin(zero_users).sum()),
        "future_clicks_on_seen_no_positive_items":
            int(clicks["item_id"].isin(zero_items).sum()),
        "verdict": "natural cold segments too small to estimate; "
                   "masked simulation used instead",
    }


def build_masked_service(train_masked, items, cfg, enable_warm_probe=True):
    """遮蔽后全重算：特征/召回/热门/模型 mean-std 一样不落。"""
    stats = build_feature_stats(train_masked, items, cfg, DEFAULT_RANK)
    R = build_click_matrix(train_masked, cfg)
    pool = build_candidate_pool(stats.route_scores, R)
    # 排序模型重训：标签天 7-9、特征天 0-6（均遮蔽后），选型不重选
    hist = train_masked[train_masked["day"] < DEFAULT_RANK.hist_end_day]
    labels = train_masked[train_masked["day"] >= DEFAULT_RANK.hist_end_day]
    hist_stats = build_feature_stats(hist, items, cfg, DEFAULT_RANK)
    X = feature_matrix(labels, hist_stats)
    cols = [FEATURE_NAMES.index(f) for f in SELECTED]
    model = train_logreg(X[:, cols], labels["clicked"].to_numpy(dtype=float),
                         RankConfig(l2=0.0))
    bundle = ModelBundle.from_model(
        model, SELECTED, model_version="logreg_no_category_masked_sim",
        variant="no_category")
    clicked = (train_masked[train_masked["clicked"] == 1]
               .groupby("user_id")["item_id"].apply(set).to_dict())
    counts = history_counts(train_masked, cfg.n_users, cfg.n_items,
                            cfg.n_categories)
    service = RecommenderService(
        bundle, stats, pool,
        known_users=set(range(cfg.n_users)),
        clicked_by_user={int(u): set(v) for u, v in clicked.items()},
        feature_as_of="masked_train_days_0-9",
        enable_warm_probe=enable_warm_probe, **counts)
    return service, pool


def segment_metrics(users, relevant, lists, baseline_lists, pool_by_user,
                    fallback_flags, exploration_flags, n_items):
    """一段的指标：样本量/fallback 率/候选覆盖/NDCG 配对差。"""
    eval_users = [u for u in users if relevant.get(u)]
    if not eval_users:
        return {"n_segment": len(users), "n_eval": 0}
    ndcg = np.array([ndcg_at_k(lists[u], relevant[u], K)
                     for u in eval_users])
    base = np.array([ndcg_at_k(baseline_lists[u], relevant[u], K)
                     for u in eval_users])
    pool_cov = np.mean([len(pool_by_user.get(u, set()) & relevant[u])
                        / len(relevant[u]) for u in eval_users])
    top_items = {i for u in eval_users for i in lists[u][:K]}
    return {
        "n_segment": len(users),
        "n_eval": len(eval_users),
        "relevant_total": int(sum(len(relevant[u]) for u in eval_users)),
        "fallback_rate": float(np.mean([fallback_flags[u]
                                        for u in eval_users])),
        "exploration_rate": float(np.mean([exploration_flags[u]
                                           for u in eval_users])),
        "pool_coverage": float(pool_cov),
        "coverage@10": len(top_items) / n_items,
        "ndcg@10": float(ndcg.mean()),
        "popularity_ndcg@10": float(base.mean()),
        "paired_diff": float((ndcg - base).mean()),
    }


def run_seed(seed, train, future, items, cfg):
    rng = np.random.default_rng(seed)
    counts = history_counts(train, cfg.n_users, cfg.n_items,
                            cfg.n_categories)
    masked_users = stratified_sample(counts["user_click_counts"],
                                     N_MASK_USERS, rng)
    masked_items = stratified_sample(counts["item_click_counts"],
                                     N_MASK_ITEMS, rng)
    mu, mi = set(masked_users), set(masked_items)
    train_masked = train[~train["user_id"].isin(mu)
                         & ~train["item_id"].isin(mi)]
    service, pool = build_masked_service(train_masked, items, cfg)
    pure_service = copy.copy(service)  # 同一遮蔽后快照，只关探针
    pure_service.enable_warm_probe = False
    pool_by_user = pool.groupby("user_id")["item_id"].apply(set).to_dict()

    lists, baseline, pure_lists = {}, {}, {}
    fallback_flags, exploration_flags = {}, {}
    for u in range(cfg.n_users):
        resp = service.recommend(u, k=K, request_id=f"sim-{seed}-{u}",
                                 rng_seed=seed * 1000 + u)  # 固定种子：模拟可复现
        lists[u] = [it["item_id"] for it in resp["items"]]
        fallback_flags[u] = resp["fallback_reason"] is not None
        exploration_flags[u] = resp["exploration_slots"] > 0
        baseline[u] = [it["item_id"]
                       for it in service._hot_items_for(u, K)]
        pure = pure_service.recommend(u, k=K, rng_seed=seed * 1000 + u)
        pure_lists[u] = [it["item_id"] for it in pure["items"]]

    future_clicks = (future[future["clicked"] == 1]
                     .groupby("user_id")["item_id"].apply(set).to_dict())
    rel = {
        "new_user": {u: future_clicks.get(u, set()) - mi
                     for u in masked_users},
        "new_item": {u: future_clicks.get(u, set()) & mi
                     for u in range(cfg.n_users) if u not in mu},
        "both_new": {u: future_clicks.get(u, set()) & mi
                     for u in masked_users},
        "warm_guardrail": {u: future_clicks.get(u, set()) - mi
                           for u in range(cfg.n_users) if u not in mu},
    }
    out = {}
    for name in ("new_user", "new_item", "both_new"):
        out[name] = segment_metrics(
            list(rel[name]), rel[name], lists, baseline, pool_by_user,
            fallback_flags, exploration_flags, cfg.n_items)
    # 暖护栏：基线换成纯 logreg（量探针成本），热门数另记
    guard = segment_metrics(
        list(rel["warm_guardrail"]), rel["warm_guardrail"], lists,
        pure_lists, pool_by_user, fallback_flags, exploration_flags,
        cfg.n_items)
    guard["pure_logreg_ndcg@10"] = guard.pop("popularity_ndcg@10")
    guard["probe_cost_diff"] = guard.pop("paired_diff")
    out["warm_guardrail"] = guard
    out["masked_users"] = masked_users
    out["masked_items"] = masked_items
    return out


def aggregate(per_seed, segment):
    keys = ["n_eval", "relevant_total", "fallback_rate",
            "exploration_rate", "pool_coverage", "coverage@10",
            "ndcg@10"]
    agg = {}
    for key in keys:
        vals = [s[segment][key] for s in per_seed if s[segment]["n_eval"]]
        agg[key] = {"mean": float(np.mean(vals)),
                    "seed_std": float(np.std(vals))}
    base_key = ("pure_logreg_ndcg@10" if segment == "warm_guardrail"
                else "popularity_ndcg@10")
    diff_key = ("probe_cost_diff" if segment == "warm_guardrail"
                else "paired_diff")
    for key in (base_key, diff_key):
        vals = [s[segment][key] for s in per_seed if s[segment]["n_eval"]]
        agg[key] = {"mean": float(np.mean(vals)),
                    "seed_std": float(np.std(vals)),
                    "per_seed": [float(v) for v in vals]}
    return agg


def main() -> int:
    cfg = DEFAULT_CONFIG
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "processed"
    train = pd.read_csv(data_dir / "train.csv")
    future = pd.concat([pd.read_csv(data_dir / "val.csv"),
                        pd.read_csv(data_dir / "test.csv")],
                       ignore_index=True)
    items = pd.read_csv(data_dir / "items.csv")

    # 真实快照演示：三类用户的分层结果长什么样
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_serving import build_service
    demo = build_service(data_dir)
    for label, uid in (("unseen user 9999", 9999),
                       ("seen_no_positive user 239", 239),
                       ("warm user 0", 0)):
        resp = demo.recommend(uid, k=K)
        tiers = "+".join(it["tier"] for it in resp["items"])
        print(f"demo {label}: served_by={resp['served_by']} "
              f"fallback={resp['fallback_reason']} "
              f"exploration_slots={resp['exploration_slots']}")
        print(f"  tiers={tiers}")
        print(f"  items={[it['item_id'] for it in resp['items']]}")
    print()
    audit = natural_audit(train, future, cfg)
    print("natural segments (train days 0-9 -> future days 10-13):")
    for key, val in audit.items():
        print(f"  {key}={val}")

    per_seed = []
    for seed in SEEDS:
        result = run_seed(seed, train, future, items, cfg)
        per_seed.append(result)
        print(f"\nseed={seed} masked_users={len(result['masked_users'])} "
              f"masked_items={len(result['masked_items'])}")
        for name in ("new_user", "new_item", "both_new", "warm_guardrail"):
            m = result[name]
            if not m["n_eval"]:
                print(f"  {name}: n_eval=0")
                continue
            base = m.get("popularity_ndcg@10",
                         m.get("pure_logreg_ndcg@10"))
            diff = m.get("paired_diff", m.get("probe_cost_diff"))
            print(f"  {name}: n_eval={m['n_eval']} rel={m['relevant_total']} "
                  f"fallback={m['fallback_rate']:.3f} "
                  f"explore={m['exploration_rate']:.3f} "
                  f"pool_cov={m['pool_coverage']:.4f} "
                  f"cov@10={m['coverage@10']:.4f} "
                  f"NDCG@10={m['ndcg@10']:.4f} base={base:.4f} "
                  f"diff={diff:+.4f}")

    summary = {
        "synthetic": True,
        "note": "natural cold segments inestimable (see audit); effect "
                "estimated by stratified entity-masking simulation, "
                "all statistics/model recomputed after masking; "
                "not a real-platform cold-start gain",
        "seeds": SEEDS,
        "n_mask_users": N_MASK_USERS,
        "n_mask_items": N_MASK_ITEMS,
        "natural_audit": audit,
        "segments": {name: aggregate(per_seed, name)
                     for name in ("new_user", "new_item", "both_new",
                                  "warm_guardrail")},
    }
    print("\naggregate over 5 seeds (mean +- seed_std):")
    for name, agg in summary["segments"].items():
        diff_key = ("probe_cost_diff" if name == "warm_guardrail"
                    else "paired_diff")
        print(f"  {name}: n_eval={agg['n_eval']['mean']:.1f} "
              f"NDCG@10={agg['ndcg@10']['mean']:.4f}"
              f"+-{agg['ndcg@10']['seed_std']:.4f} "
              f"diff={agg[diff_key]['mean']:+.4f}"
              f"+-{agg[diff_key]['seed_std']:.4f} "
              f"pool_cov={agg['pool_coverage']['mean']:.4f} "
              f"cov@10={agg['coverage@10']['mean']:.4f}")
    (data_dir / "cold_start_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {data_dir}/cold_start_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

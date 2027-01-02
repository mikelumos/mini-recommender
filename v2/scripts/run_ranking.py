#!/usr/bin/env python3
"""v2 切片4：排序复跑与 v1 对照（MovieLens ml-latest-small 真实数据）。

口径（cocoo 2027-01-01 晚与晚风的 Muse 互评后采纳、2027-01-02 晨
定死数值，非小A stated 的选择；小A未回复，沉默不等于认可）：
① 排序训练标签只用 train 内每用户按时间 80/20 内切构造（前 80%
   为历史、后 20% 为标签，正例 rating>=4、负例 rating<4 是明确
   低分不是曝光负样本），不拿 val 正例训练；训练特征只用内切
   时点前信息（内切历史重算 ALS/ItemCF/统计），给候选池打分时
   特征用全 train 重算（定义不变，同 v1 切片3做法）。
② 主指标 NDCG@10 分母保留全部 val 正例（含 424 个 train 未见
   新电影事件，池内结构性不可命中），同表报候选池 NDCG 上限与
   新电影分段；脚本断言任何变体结果不得超过上限。
③ 候选池用切片3并集池（recall_candidates.csv），排除 train 全部
   已评分电影（脚本逐行断言）。
④ 判定门槛：NDCG@10 差值 >=0.005 且配对 bootstrap 95%CI 不含零，
   才算有实际意义的差异；不到门槛只报数字不下谁更好的结论。
⑤ val 上比较的变体上限 6 个：popularity / rrf / als_only /
   lr_full / lr_no_category / lr_no_personalized。超参写死不用
   val 选：LR 为手写 NumPy IRLS（本机无 sklearn，不假装跑过），
   L2 lambda=1.0（sum-loss 口径）；ALS reg=10、ItemCF shrink=0
   沿切片3 val 选型值；RRF k=60。
⑥ test 留切片5，本脚本只读 train/val/候选池/movies，不读 test。

特征（8 个，训练/打分同定义）：als_score、itemcf_score_log1p、
item_pop_log1p（正反馈计数）、item_mean_rating、genre_affinity
（用户在该电影各类别上的正反馈率均值，无历史类别用用户整体
正反馈率）、user_pos_rate、user_mean_rating、
item_rating_count_log1p。lr_no_category 去掉 genre_affinity
（对 v1「类目特征帮倒忙」）；lr_no_personalized 去掉
als/itemcf/genre 三个个性化特征。
并列分数按 movieId 升序。

用法: python3 v2/scripts/run_ranking.py
产出: v2/data/ranking_summary.json（进仓验收记录）
      v2/data/processed/ranked_candidates.csv（大文件不进仓，md5 记 summary）
"""
import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_recall import als_scores, itemcf_scores, load_rows  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
PROC = os.path.join(ROOT, "data", "processed")
POSITIVE_RATING = 4.0
K = 10
RRF_K = 60
LR_L2 = 1.0
BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 20270102
DIFF_THRESHOLD = 0.005
FEATURE_NAMES = ["als_score", "itemcf_score_log1p", "item_pop_log1p",
                 "item_mean_rating", "genre_affinity", "user_pos_rate",
                 "user_mean_rating", "item_rating_count_log1p"]
VARIANTS = ["popularity", "rrf", "als_only", "lr_full",
            "lr_no_category", "lr_no_personalized"]


def ndcg_at_k(ranked, rel, k=K):
    """ranked: 排序后物品 id 列表；rel: 相关集。IDCG 按全部相关数算。"""
    if not rel:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 2) for r, i in enumerate(ranked[:k]) if i in rel)
    idcg = sum(1.0 / math.log2(r + 2) for r in range(min(k, len(rel))))
    return dcg / idcg


def ceiling_ndcg(n_rel, pool_hits, k=K):
    """候选池上限：池内命中的相关物品全排进前 k 时的 NDCG。"""
    if n_rel == 0:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 2)
              for r in range(min(k, pool_hits, n_rel)))
    idcg = sum(1.0 / math.log2(r + 2) for r in range(min(k, n_rel)))
    return dcg / idcg


def rrf_score(ranks, k=RRF_K):
    return sum(1.0 / (k + r) for r in ranks if r)


def train_logreg_irls(X, y, l2=LR_L2, iters=50):
    """手写 NumPy IRLS 逻辑回归；X 已标准化，截距不惩罚。"""
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(d + 1)
    pen = np.eye(d + 1) * l2
    pen[0, 0] = 0.0
    for _ in range(iters):
        z = Xb @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        W = np.clip(p * (1 - p), 1e-9, None)
        grad = Xb.T @ (p - y) + pen @ w
        hess = (Xb.T * W) @ Xb + pen
        step = np.linalg.solve(hess, grad)
        w = w - step
        if np.max(np.abs(step)) < 1e-10:
            break
    return w


def auc_score(y, s):
    """Mann-Whitney AUC，并列取平均秩。"""
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    # 并列平均
    s_sorted = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    pos = y > 0.5
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def inner_split(rows_by_user):
    """每用户按时间 80/20 内切，返回 (history_rows, label_rows)。"""
    history, labels = [], []
    for rows in rows_by_user.values():
        rows = sorted(rows, key=lambda r: (r["timestamp"], r["movieId"]))
        n = len(rows)
        cut = min(max(1, int(0.8 * n)), n - 1) if n >= 2 else n
        history.extend(rows[:cut])
        labels.extend(rows[cut:])
    return history, labels


def build_features(history, pairs, users, items, genres_of):
    """pairs: [(userId, movieId)]；特征只用 history 统计。返回 (len(pairs),8)。"""
    uidx = {u: i for i, u in enumerate(users)}
    iidx = {m: i for i, m in enumerate(items)}
    n_users, n_items = len(users), len(items)
    R = np.zeros((n_users, n_items), dtype=np.float32)
    item_rating_sum = np.zeros(n_items)
    item_rating_cnt = np.zeros(n_items)
    user_rating_sum = np.zeros(n_users)
    user_rating_cnt = np.zeros(n_users)
    user_pos_cnt = np.zeros(n_users)
    genre_rated = defaultdict(lambda: defaultdict(int))   # u -> genre -> rated
    genre_pos = defaultdict(lambda: defaultdict(int))
    for r in history:
        u, i = uidx[r["userId"]], iidx[r["movieId"]]
        item_rating_sum[i] += r["rating"]
        item_rating_cnt[i] += 1
        user_rating_sum[u] += r["rating"]
        user_rating_cnt[u] += 1
        for g in genres_of.get(r["movieId"], ()):
            genre_rated[u][g] += 1
            if r["rating"] >= POSITIVE_RATING:
                genre_pos[u][g] += 1
        if r["rating"] >= POSITIVE_RATING:
            R[u, i] = 1.0
            user_pos_cnt[u] += 1
    global_mean = float(item_rating_sum.sum() / max(item_rating_cnt.sum(), 1))
    print(f"  ALS/ItemCF on history rows={len(history)} positives={int(R.sum())}")
    als = als_scores(R, reg=10.0)
    icf = itemcf_scores(R, shrink=0.0)
    pop_cnt = R.sum(axis=0)
    X = np.zeros((len(pairs), len(FEATURE_NAMES)))
    for row, (uid, mid) in enumerate(pairs):
        u, i = uidx[uid], iidx[mid]
        user_pos_rate = (user_pos_cnt[u] / user_rating_cnt[u]
                         if user_rating_cnt[u] else 0.0)
        gs = genres_of.get(mid, ())
        if gs:
            aff = np.mean([
                genre_pos[u][g] / genre_rated[u][g] if genre_rated[u][g]
                else user_pos_rate for g in gs])
        else:
            aff = user_pos_rate
        X[row] = [
            float(als[u, i]),
            math.log1p(max(float(icf[u, i]), 0.0)),
            math.log1p(float(pop_cnt[i])),
            (item_rating_sum[i] / item_rating_cnt[i]
             if item_rating_cnt[i] else global_mean),
            float(aff),
            float(user_pos_rate),
            (user_rating_sum[u] / user_rating_cnt[u]
             if user_rating_cnt[u] else global_mean),
            math.log1p(float(item_rating_cnt[i])),
        ]
    return X


def main():
    train, val = load_rows("train.csv"), load_rows("val.csv")
    users = sorted({r["userId"] for r in train})
    items = sorted({r["movieId"] for r in train})
    genres_of = {}
    with open(os.path.join(ROOT, "data", "ml-latest-small", "movies.csv"),
              newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            g = r["genres"]
            genres_of[int(r["movieId"])] = ([] if g == "(no genres listed)"
                                           else g.split("|"))

    # 候选池（切片3并集）+ 排除断言
    pool = []  # (userId, movieId, ranks dict)
    with open(os.path.join(PROC, "recall_candidates.csv"),
              newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ranks = {name: (int(r[f"rank_{name}"]) if r[f"rank_{name}"] else None)
                     for name in ("popularity", "itemcf", "als")}
            pool.append((int(r["userId"]), int(r["movieId"]), ranks))
    train_rated = defaultdict(set)
    for r in train:
        train_rated[r["userId"]].add(r["movieId"])
    assert all(mid not in train_rated[uid] for uid, mid, _ in pool), \
        "pool contains train-rated movie"
    pool_by_user = defaultdict(list)
    for idx, (uid, mid, _) in enumerate(pool):
        pool_by_user[uid].append(idx)
    print(f"pool rows={len(pool)} users={len(pool_by_user)}")

    # val 相关集：分母保留未见新电影
    item_set = set(items)
    rel_all, rel_seen = defaultdict(set), defaultdict(set)
    unseen_events = 0
    for r in val:
        if r["rating"] < POSITIVE_RATING:
            continue
        rel_all[r["userId"]].add(r["movieId"])
        if r["movieId"] in item_set:
            rel_seen[r["userId"]].add(r["movieId"])
        else:
            unseen_events += 1
    eval_users = sorted(rel_all)
    total_rel = sum(len(rel_all[u]) for u in eval_users)
    assert (total_rel, unseen_events, len(eval_users)) == (6872, 424, 584), \
        (total_rel, unseen_events, len(eval_users))

    # ① 内切训练：标签后20%，特征只用前80%历史
    rows_by_user = defaultdict(list)
    for r in train:
        rows_by_user[r["userId"]].append(r)
    history, labels = inner_split(rows_by_user)
    label_pairs = [(r["userId"], r["movieId"]) for r in labels]
    y = np.array([1.0 if r["rating"] >= POSITIVE_RATING else 0.0
                  for r in labels])
    print(f"inner split: history={len(history)} labels={len(labels)} "
          f"label_pos_rate={y.mean():.4f}")
    print("building inner features (pre-cutoff only)...")
    X_train = build_features(history, label_pairs, users, items, genres_of)
    print("building pool features (full train)...")
    pool_pairs = [(uid, mid) for uid, mid, _ in pool]
    X_pool = build_features(train, pool_pairs, users, items, genres_of)

    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    Xs_train = (X_train - mean) / std
    Xs_pool = (X_pool - mean) / std

    feature_sets = {
        "lr_full": list(range(8)),
        "lr_no_category": [i for i in range(8) if i != 4],
        "lr_no_personalized": [2, 3, 5, 6, 7],
    }
    lr_scores, lr_weights = {}, {}
    for name, cols in feature_sets.items():
        w = train_logreg_irls(Xs_train[:, cols], y)
        lr_scores[name] = w[0] + Xs_pool[:, cols] @ w[1:]
        lr_weights[name] = {FEATURE_NAMES[c]: round(float(wi), 4)
                            for c, wi in zip(cols, w[1:])}
        lr_weights[name]["bias"] = round(float(w[0]), 4)
        print(f"{name} weights={lr_weights[name]}")
    w_full = train_logreg_irls(Xs_train, y)
    p_train = 1.0 / (1.0 + np.exp(-(w_full[0] + Xs_train @ w_full[1:])))
    train_auc = auc_score(y, p_train)
    print(f"lr_full inner-train AUC={train_auc:.4f} (in-sample, labels=inner 20%)")

    # 六变体打分（池内逐行）
    pop_by_movie = defaultdict(int)
    for r in train:
        if r["rating"] >= POSITIVE_RATING:
            pop_by_movie[r["movieId"]] += 1
    variant_scores = {
        "popularity": np.array([pop_by_movie[mid] for _, mid, _ in pool],
                               dtype=float),
        "rrf": np.array([rrf_score([rk["popularity"], rk["itemcf"], rk["als"]])
                         for _, _, rk in pool]),
        "als_only": X_pool[:, 0].copy(),
        **lr_scores,
    }
    assert sorted(variant_scores) == sorted(VARIANTS) and len(VARIANTS) <= 6

    # ② 评估：NDCG@10 分母含新电影 + 池上限 + 新电影分段 + 已见条件
    per_user_ndcg = {name: {} for name in VARIANTS}
    per_user_recall = {name: {} for name in VARIANTS}
    per_user_ndcg_seen = {name: {} for name in VARIANTS}
    ceilings, pool_hits_by_user = {}, {}
    for uid in eval_users:
        idxs = pool_by_user[uid]
        pool_movies = {pool[i][1] for i in idxs}
        hits = len(pool_movies & rel_all[uid])
        pool_hits_by_user[uid] = hits
        ceilings[uid] = ceiling_ndcg(len(rel_all[uid]), hits)
        for name in VARIANTS:
            ranked = [pool[i][1] for i in sorted(
                idxs, key=lambda i: (-variant_scores[name][i], pool[i][1]))]
            per_user_ndcg[name][uid] = ndcg_at_k(ranked, rel_all[uid])
            per_user_recall[name][uid] = (
                len(set(ranked[:K]) & rel_all[uid]) / len(rel_all[uid]))
            if rel_seen[uid]:
                per_user_ndcg_seen[name][uid] = ndcg_at_k(ranked, rel_seen[uid])
    ceiling_macro = float(np.mean(list(ceilings.values())))
    results = {}
    for name in VARIANTS:
        ndcg_macro = float(np.mean(list(per_user_ndcg[name].values())))
        assert ndcg_macro <= ceiling_macro + 1e-9, (name, ndcg_macro, ceiling_macro)
        results[name] = {
            "ndcg@10": round(ndcg_macro, 4),
            "recall@10": round(float(np.mean(
                list(per_user_recall[name].values()))), 4),
            "ndcg@10_seen_conditional": round(float(np.mean(
                list(per_user_ndcg_seen[name].values()))), 4),
            "seen_conditional_users": len(per_user_ndcg_seen[name]),
        }
        print(f"{name:<20} NDCG@10={results[name]['ndcg@10']:.4f} "
              f"Recall@10={results[name]['recall@10']:.4f} "
              f"seen-cond={results[name]['ndcg@10_seen_conditional']:.4f}")
    print(f"pool NDCG@10 ceiling macro={ceiling_macro:.4f}")

    # ④ 配对 bootstrap + 判定门槛
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    comparisons = {}
    for other in ("popularity", "rrf", "als_only", "lr_no_category"):
        diffs = np.array([per_user_ndcg["lr_full"][u] - per_user_ndcg[other][u]
                          for u in eval_users])
        boot = diffs[rng.integers(0, len(diffs),
                                  size=(BOOTSTRAP_N, len(diffs)))].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        mean_diff = float(diffs.mean())
        meaningful = bool(abs(mean_diff) >= DIFF_THRESHOLD
                          and (lo > 0 or hi < 0))
        comparisons[f"lr_full_minus_{other}"] = {
            "mean_diff": round(mean_diff, 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "meaningful_by_threshold": meaningful,
        }
        print(f"lr_full - {other}: {mean_diff:+.4f} CI[{lo:+.4f},{hi:+.4f}] "
              f"meaningful={meaningful}")

    # 落盘排序后候选池（lr_full 分数与名次）
    ranked_path = os.path.join(PROC, "ranked_candidates.csv")
    with open(ranked_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["userId", "movieId", "lr_full_score", "lr_full_rank"])
        for uid in sorted(pool_by_user):
            idxs = sorted(pool_by_user[uid],
                          key=lambda i: (-variant_scores["lr_full"][i],
                                         pool[i][1]))
            for rank, i in enumerate(idxs, start=1):
                w.writerow([uid, pool[i][1],
                            f"{variant_scores['lr_full'][i]:.6f}", rank])
    with open(ranked_path, "rb") as f:
        ranked_md5 = hashlib.md5(f.read()).hexdigest()

    summary = {
        "slice": "v2-4 ranking rerun on real data (MovieLens ml-latest-small)",
        "synthetic": False,
        "protocol": {
            "training_labels": "train inner per-user chronological 80/20; "
                               "labels=last 20% rated, pos rating>=4, "
                               "neg rating<4 (explicit low rating, not "
                               "exposure negative); val positives never trained on",
            "features": "training features from pre-inner-cutoff history only; "
                        "pool features from full train, same definitions",
            "candidate_pool": "slice-3 union pool, excludes all train-rated "
                              "movies (asserted row by row)",
            "metric": "NDCG@10 macro over 584 val users, denominator keeps "
                      "all 6872 val positives incl. 424 train-unseen new-movie "
                      "events; pool ceiling and new-movie segment reported",
            "threshold": f"|diff|>={DIFF_THRESHOLD} and paired bootstrap 95% CI "
                         "excludes 0 => meaningful difference",
            "variants_max_6": VARIANTS,
            "hyperparams_fixed_not_val_selected": {
                "lr": f"hand-written NumPy IRLS, L2 lambda={LR_L2} (sum loss)",
                "als_reg": 10.0, "itemcf_shrink": 0.0, "rrf_k": RRF_K,
                "note": "als/itemcf values from slice-3 val selection",
            },
            "test": "untouched, reserved for slice 5",
            "protocol_source": "adopted by cocoo after mutual review with "
                               "晚风's Muse 2027-01-01/02, not 小A's stated choice",
        },
        "counts": {
            "inner_history_rows": len(history),
            "inner_label_rows": len(labels),
            "inner_label_pos_rate": round(float(y.mean()), 4),
            "pool_rows": len(pool),
            "val_eval_users": len(eval_users),
            "val_positives": total_rel,
            "val_unseen_new_movie_events": unseen_events,
        },
        "feature_names": FEATURE_NAMES,
        "lr_weights_standardized": lr_weights,
        "lr_full_inner_train_auc": round(train_auc, 4),
        "pool_ndcg@10_ceiling_macro": round(ceiling_macro, 4),
        "new_movie_segment": {
            "events": unseen_events,
            "ndcg_contribution": 0.0,
            "note": "pool only contains train-universe movies; new-movie "
                    "positives are structurally unreachable in this slice",
        },
        "results_val": results,
        "comparisons_paired_bootstrap": comparisons,
        "ranked_candidates_csv_md5": ranked_md5,
        "ranked_candidates_csv_in_repo": False,
    }
    out = os.path.join(ROOT, "data", "ranking_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(f"wrote {out} + {ranked_path} (md5 {ranked_md5})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

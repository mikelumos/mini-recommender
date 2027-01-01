#!/usr/bin/env python3
"""v2 切片3：召回在真实数据（MovieLens ml-latest-small）复跑。

预注册（2027-01-01 开跑前写死，口径源自 cocoo 2026-12-31 晚与
chrispaulll1028@gmail.com 的 Muse 互评后采纳，非小A stated 的选择；
小A未回复，沉默不等于认可）：
- 主切分 = 每用户按时间 70/15/15（切片2）。这是只看数据结构、
  未看任何模型/test 指标时做的修订，原文与理由保留在
  docs/v2-split.md，带日期的修订记录在 docs/v2-recall.md。
  estimand = 给定用户自身历史预测其后续偏好，不是日历时间上线效果。
- 相关集 rating>=4 为正反馈；低分不是曝光负样本（切片2预注册）。
  val 选型，test 不碰（本脚本只读 train/val 两个文件）。
- 候选宇宙 = train 段出现过的电影；候选排除用户 train 段全部
  已评分电影（不限正反馈）。主指标 Recall@K 分母保留 val 正例中
  train 未见电影（纯 ID 召回结构性为零），另报召回上限
  （macro/micro）、已见电影条件指标、新电影分段。
- 三路同 v1：热门（train 正反馈计数）/ ItemCF（余弦+收缩）/
  ALS 隐式反馈矩阵分解（手写 NumPy，本机无 implicit/sklearn，
  不假装跑过原框架）。
- ALS 隐式反馈构造（val 选型前预注册）：p_ui=1 当且仅当 train
  段 rating>=4；低分与未评分同为 p=0（未观测，不冒充负样本，
  这是已知局限）；置信 c_ui=1+alpha*p_ui，alpha=5；dim=16，
  iters=15，初始化 rng seed=20270101 正态(0,0.1)；
  reg 只在网格 (0.1,1,10,50,100,500) 内用 val Recall@50 选。
- ItemCF shrink 只在网格 (0,5,10,20,40,80) 内用 val Recall@50 选。
- 敏感性（与主结果并列报）：热门另报精确每用户时间截断版
  （只数时间戳 <= 该用户 train 段最后一条评分时刻的正反馈）；
  ItemCF/ALS 另报分桶截断版（用户按 train 结束时刻四分位分桶，
  每桶用 <= 桶内最大 train 结束时刻的正反馈重训）与全局截断版
  （只用 <= 全体用户 train 结束时刻中位数的正反馈重训）。
  截断版用主选型超参，不重新选型。若截断后热门优势明显缩小，
  结论必须写明基线含未来信息。
- 并列分数按 movieId 从小到大（物品索引即 movieId 升序，stable 排序）。

用法: python3 v2/scripts/run_recall.py
产出: v2/data/recall_summary.json（进仓验收记录）
      v2/data/processed/recall_candidates.csv（大文件不进仓，md5 记 summary）
"""
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
PROC = os.path.join(ROOT, "data", "processed")
POSITIVE_RATING = 4.0
KS = (10, 20, 50)
ROUTE_TOPK = 50
ITEMCF_SHRINK_GRID = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0)
ALS_DIM, ALS_ALPHA, ALS_ITERS, ALS_SEED = 16, 5.0, 15, 20270101
ALS_REG_GRID = (0.1, 1.0, 10.0, 50.0, 100.0, 500.0)
ALL_MOVIES = 9742  # movies.csv 总数（切片1校验），覆盖率分母之一


def load_rows(name):
    with open(os.path.join(PROC, name), newline="", encoding="utf-8") as f:
        return [{"userId": int(r["userId"]), "movieId": int(r["movieId"]),
                 "rating": float(r["rating"]), "timestamp": int(r["timestamp"])}
                for r in csv.DictReader(f)]


def topk_indices(scores, seen_mask, k):
    """每行 top-k 物品索引：排除 seen，并列按索引（=movieId）升序。"""
    masked = np.where(seen_mask, -np.inf, scores)
    order = np.argsort(-masked, axis=1, kind="stable")
    return order[:, :k]


def per_user_recall(topk, rel_sets, user_rows, ks=KS):
    """返回 {k: {user_row: recall}}，rel_sets 以 user_row 为键（物品索引集）。"""
    out = {k: {} for k in ks}
    for u in user_rows:
        rel = rel_sets[u]
        ranked = topk[u].tolist()
        for k in ks:
            out[k][u] = len(set(ranked[:k]) & rel) / len(rel)
    return out


def macro(d):
    return float(np.mean(list(d.values()))) if d else 0.0


def exact_truncated_popularity(pos_events, cutoffs, n_items):
    """pos_events: (ts, item_idx) 已按 ts 排序；cutoffs: 每用户截断时刻。
    返回 (n_users, n_items) 计数矩阵：第 u 行只数 ts<=cutoffs[u] 的正反馈。"""
    order = np.argsort(cutoffs, kind="stable")
    out = np.zeros((len(cutoffs), n_items), dtype=np.float32)
    counts = np.zeros(n_items, dtype=np.float32)
    p = 0
    for u in order:
        while p < len(pos_events) and pos_events[p][0] <= cutoffs[u]:
            counts[pos_events[p][1]] += 1
            p += 1
        out[u] = counts
    return out


def itemcf_scores(R, shrink, co=None):
    """R: 0/1 正反馈矩阵 float32。sim=共现/(sqrt(ni*nj)+shrink)，对角 0。"""
    if co is None:
        co = R.T @ R
    co = co.copy()
    norm = np.sqrt(np.diag(co).astype(np.float64)).astype(np.float32)
    denom = np.outer(norm, norm)
    denom += np.float32(shrink)
    np.divide(co, denom, out=co, where=denom > 0)
    np.fill_diagonal(co, 0.0)
    return R @ co


def _als_update(other, pair_self, pair_other, n_self, alpha, reg):
    """固定 other 解 self：A = other^T other + alpha*sum_pos outer + reg I，
    b = (1+alpha)*sum_pos other[pair_other]。pair_* 为正反馈对的索引数组。"""
    d = other.shape[1]
    A = np.tile(other.T @ other + reg * np.eye(d), (n_self, 1, 1))
    vecs = other[pair_other]
    np.add.at(A, pair_self, alpha * np.einsum("pi,pj->pij", vecs, vecs))
    b = np.zeros((n_self, d))
    np.add.at(b, pair_self, (1.0 + alpha) * vecs)
    return np.linalg.solve(A, b[..., None])[..., 0]


def als_scores(R, reg, dim=ALS_DIM, alpha=ALS_ALPHA, iters=ALS_ITERS, seed=ALS_SEED):
    """隐式反馈 ALS（Hu-Koren-Volinsky 手写 NumPy 版），口径见文件头预注册。"""
    rng = np.random.default_rng(seed)
    n_users, n_items = R.shape
    X = rng.normal(0.0, 0.1, size=(n_users, dim))
    Y = rng.normal(0.0, 0.1, size=(n_items, dim))
    pu, pi = np.nonzero(R > 0)
    for _ in range(iters):
        X = _als_update(Y, pu, pi, n_users, alpha, reg)
        Y = _als_update(X, pi, pu, n_items, alpha, reg)
    return (X @ Y.T).astype(np.float32)


def evaluate(scores, seen_mask, rel_all, rel_seen, eval_rows, warm_rows):
    """主指标（分母含未见电影）+ 已见条件指标 + 覆盖率。rel_* 以行号为键，
    值为物品索引集；未见电影不在宇宙内，不进 rel_seen。"""
    topk = topk_indices(scores, seen_mask, ROUTE_TOPK)
    rec = per_user_recall(topk, rel_all, eval_rows)
    seen_rows = [u for u in eval_rows if rel_seen[u]]
    rec_seen = per_user_recall(topk, rel_seen, seen_rows, ks=(50,))
    hits50 = sum(len(set(topk[u].tolist()) & rel_all[u]) for u in eval_rows)
    total_rel = sum(len(rel_all[u]) for u in eval_rows)
    covered = set()
    for u in warm_rows:
        covered.update(topk[u].tolist())
    return {
        **{f"recall@{k}": round(macro(rec[k]), 4) for k in KS},
        "recall@50_micro": round(hits50 / total_rel, 4),
        "recall@50_seen_conditional": round(macro(rec_seen[50]), 4),
        "seen_conditional_users": len(seen_rows),
        "coverage@50_of_all_movies": round(len(covered) / ALL_MOVIES, 4),
        "coverage@50_of_train_universe": round(len(covered) / scores.shape[1], 4),
    }, topk


def main():
    train, val = load_rows("train.csv"), load_rows("val.csv")
    users = sorted({r["userId"] for r in train})
    items = sorted({r["movieId"] for r in train})  # 候选宇宙=train 出现过的电影
    uidx = {u: i for i, u in enumerate(users)}
    iidx = {m: i for i, m in enumerate(items)}
    n_users, n_items = len(users), len(items)

    R = np.zeros((n_users, n_items), dtype=np.float32)       # 正反馈矩阵
    seen_mask = np.zeros((n_users, n_items), dtype=bool)     # train 全部已评分
    train_end = np.zeros(n_users, dtype=np.int64)
    pos_events = []                                          # (ts, user_row, item_idx)
    for r in train:
        u, i = uidx[r["userId"]], iidx[r["movieId"]]
        seen_mask[u, i] = True
        train_end[u] = max(train_end[u], r["timestamp"])
        if r["rating"] >= POSITIVE_RATING:
            R[u, i] = 1.0
            pos_events.append((r["timestamp"], u, i))
    pos_events.sort()

    # val 相关集：rating>=4；分母保留未见电影（rel_all 含其占位负索引不可达）
    rel_all, rel_seen = defaultdict(set), defaultdict(set)
    unseen_events = 0
    for r in val:
        if r["rating"] < POSITIVE_RATING:
            continue
        u = uidx[r["userId"]]
        if r["movieId"] in iidx:
            rel_all[u].add(iidx[r["movieId"]])
            rel_seen[u].add(iidx[r["movieId"]])
        else:
            unseen_events += 1
            rel_all[u].add(-1 - r["movieId"])  # 不在宇宙内，结构性不可命中
    eval_rows = sorted(rel_all)
    total_rel = sum(len(rel_all[u]) for u in eval_rows)
    total_seen_rel = sum(len(rel_seen[u]) for u in eval_rows)
    assert total_rel == 6872 and unseen_events == 424 and len(eval_rows) == 584, \
        (total_rel, unseen_events, len(eval_rows))
    warm_rows = [u for u in range(n_users) if R[u].sum() > 0]
    ceiling = {
        "macro": round(macro({u: len(rel_seen[u]) / len(rel_all[u]) for u in eval_rows}), 4),
        "micro": round(total_seen_rel / total_rel, 4),
        "unseen_positive_events": unseen_events,
        "total_positive_events": total_rel,
        "note": "train 未见电影的 val 正例对纯 ID 召回结构性不可达；"
                "test 段同类数字 580/7258（切片2审计，本切片不读 test）",
    }
    print(f"users={n_users} universe(train movies)={n_items} train positives={int(R.sum())} "
          f"eval_users={len(eval_rows)} val positives={total_rel} unseen={unseen_events}")
    print(f"recall ceiling macro={ceiling['macro']} micro={ceiling['micro']}")

    # ---- 主三路 + val 选型（网格预注册，见文件头） ----
    pop_scores = np.tile(R.sum(axis=0), (n_users, 1))
    co = R.T @ R
    shrink_scan = {}
    for shrink in ITEMCF_SHRINK_GRID:
        s = itemcf_scores(R, shrink, co=co)
        topk = topk_indices(s, seen_mask, ROUTE_TOPK)
        shrink_scan[shrink] = macro(per_user_recall(topk, rel_all, eval_rows, ks=(50,))[50])
        print(f"itemcf shrink={shrink:g} val Recall@50={shrink_scan[shrink]:.4f}")
    best_shrink = max(ITEMCF_SHRINK_GRID, key=lambda v: shrink_scan[v])
    reg_scan = {}
    for reg in ALS_REG_GRID:
        s = als_scores(R, reg)
        topk = topk_indices(s, seen_mask, ROUTE_TOPK)
        reg_scan[reg] = macro(per_user_recall(topk, rel_all, eval_rows, ks=(50,))[50])
        print(f"als reg={reg:g} val Recall@50={reg_scan[reg]:.4f}")
    best_reg = max(ALS_REG_GRID, key=lambda v: reg_scan[v])
    print(f"selected on val: itemcf_shrink={best_shrink:g} als_reg={best_reg:g}")

    routes = {
        "popularity": pop_scores,
        "itemcf": itemcf_scores(R, best_shrink, co=co),
        "als": als_scores(R, best_reg),
    }
    route_metrics, route_topk = {}, {}
    for name, scores in routes.items():
        route_metrics[name], route_topk[name] = evaluate(
            scores, seen_mask, rel_all, rel_seen, eval_rows, warm_rows)
        m = route_metrics[name]
        print(f"{name:<12} Recall@10={m['recall@10']:.4f} @20={m['recall@20']:.4f} "
              f"@50={m['recall@50']:.4f} seen-cond@50={m['recall@50_seen_conditional']:.4f} "
              f"cov@50(all)={m['coverage@50_of_all_movies']:.4f}")

    # ---- 敏感性：时间截断（与主结果并列） ----
    sensitivity = {}
    exact_pop = exact_truncated_popularity(
        [(ts, i) for ts, _, i in pos_events], train_end, n_items)
    m, _ = evaluate(exact_pop, seen_mask, rel_all, rel_seen, eval_rows, warm_rows)
    sensitivity["popularity_exact_per_user_truncation"] = m
    print(f"popularity exact-truncated Recall@50={m['recall@50']:.4f} "
          f"(main {route_metrics['popularity']['recall@50']:.4f})")

    def truncated_R(cutoff):
        Rt = np.zeros_like(R)
        kept = 0
        for ts, u, i in pos_events:
            if ts <= cutoff:
                Rt[u, i] = 1.0
                kept += 1
        return Rt, kept

    def recall50_for_rows(scores, rows):
        topk = topk_indices(scores, seen_mask, ROUTE_TOPK)
        return per_user_recall(topk, rel_all, rows, ks=(50,))[50]

    # 分桶：train 结束时刻四分位，每桶 cutoff=桶内最大 train 结束时刻
    order = np.argsort(train_end, kind="stable")
    buckets = np.array_split(order, 4)
    bucket_info = []
    bucket_recall = {"itemcf": {}, "als": {}}
    for b, rows in enumerate(buckets):
        cutoff = int(train_end[rows].max())
        Rt, kept = truncated_R(cutoff)
        eval_in_bucket = [int(u) for u in rows if u in rel_all]
        bucket_info.append({
            "bucket": b, "users": len(rows), "eval_users": len(eval_in_bucket),
            "cutoff_utc": datetime.fromtimestamp(cutoff, timezone.utc).isoformat(),
            "train_positives_kept": kept,
            "kept_frac": round(kept / len(pos_events), 4),
        })
        bucket_recall["itemcf"].update(recall50_for_rows(
            itemcf_scores(Rt, best_shrink), eval_in_bucket))
        bucket_recall["als"].update(recall50_for_rows(
            als_scores(Rt, best_reg), eval_in_bucket))
        print(f"bucket{b} cutoff={bucket_info[-1]['cutoff_utc']} kept={kept} "
              f"({bucket_info[-1]['kept_frac']:.1%}) eval_users={len(eval_in_bucket)}")
    for name in ("itemcf", "als"):
        sensitivity[f"{name}_bucket_truncation"] = {
            "recall@50": round(macro(bucket_recall[name]), 4),
            "eval_users": len(bucket_recall[name]),
        }
        print(f"{name} bucket-truncated Recall@50={sensitivity[f'{name}_bucket_truncation']['recall@50']:.4f} "
              f"(main {route_metrics[name]['recall@50']:.4f})")

    # 全局截断：cutoff=全体 train 结束时刻中位数
    global_cutoff = int(np.median(train_end))
    Rt, kept = truncated_R(global_cutoff)
    sensitivity["global_truncation"] = {
        "cutoff_utc": datetime.fromtimestamp(global_cutoff, timezone.utc).isoformat(),
        "train_positives_kept": kept,
        "kept_frac": round(kept / len(pos_events), 4),
    }
    for name, scores in (("itemcf", itemcf_scores(Rt, best_shrink)),
                         ("als", als_scores(Rt, best_reg))):
        r50 = macro(recall50_for_rows(scores, eval_rows))
        sensitivity["global_truncation"][f"{name}_recall@50"] = round(r50, 4)
        print(f"{name} global-truncated Recall@50={r50:.4f} "
              f"(kept {kept}/{len(pos_events)})")

    # ---- 并集候选池（给切片4排序；无正反馈用户只走热门，同 v1） ----
    pool_rows = []
    pool_by_user = {}
    for u in range(n_users):
        per_item = {}
        for name, topk in route_topk.items():
            if R[u].sum() == 0 and name != "popularity":
                continue
            for rank, i in enumerate(topk[u].tolist(), start=1):
                per_item.setdefault(i, {})[name] = rank
        pool_by_user[u] = set(per_item)
        for i in sorted(per_item):
            ranks = per_item[i]
            pool_rows.append({
                "userId": users[u], "movieId": items[i],
                "sources": "+".join(sorted(ranks)),
                "rank_popularity": ranks.get("popularity", ""),
                "rank_itemcf": ranks.get("itemcf", ""),
                "rank_als": ranks.get("als", ""),
            })
    pool_recall_macro = macro({u: len(pool_by_user[u] & rel_all[u]) / len(rel_all[u])
                               for u in eval_rows})
    pool_hits = sum(len(pool_by_user[u] & rel_all[u]) for u in eval_rows)
    pool_sizes = [len(pool_by_user[u]) for u in range(n_users)]
    pool_cov = len(set().union(*pool_by_user.values())) if pool_by_user else 0
    pool_path = os.path.join(PROC, "recall_candidates.csv")
    with open(pool_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["userId", "movieId", "sources",
                                          "rank_popularity", "rank_itemcf", "rank_als"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(pool_rows)
    with open(pool_path, "rb") as f:
        pool_md5 = hashlib.md5(f.read()).hexdigest()
    print(f"pool rows={len(pool_rows)} avg/user={np.mean(pool_sizes):.1f} "
          f"pool_recall(val) macro={pool_recall_macro:.4f} micro={pool_hits/total_rel:.4f}")

    summary = {
        "slice": "v2-3 recall on real data (MovieLens ml-latest-small)",
        "synthetic": False,
        "protocol": {
            "split": "per-user chronological 70/15/15 (slice 2); estimand: predict a "
                     "user's later preference given own history, not calendar-time launch effect",
            "relevant": "val rating>=4; denominator keeps train-unseen movies",
            "candidates_exclude": "all train-rated movies of the user",
            "candidate_universe": "movies appearing in train segment",
            "selection": "val Recall@50 macro over pre-registered grids; test untouched",
            "als_construction": "p=1 iff train rating>=4; low ratings = unobserved (p=0); "
                                f"c=1+{ALS_ALPHA:g}*p; dim={ALS_DIM}; iters={ALS_ITERS}; seed={ALS_SEED}",
            "sensitivity": "popularity exact per-user time truncation; itemcf/als bucket "
                           "(train-end quartiles, cutoff=bucket max) and global "
                           "(cutoff=median train-end) truncation, main hyperparams reused",
        },
        "counts": {
            "users": n_users, "candidate_universe_movies": n_items,
            "all_movies": ALL_MOVIES, "train_positives": int(R.sum()),
            "users_without_train_positive": n_users - len(warm_rows),
            "val_eval_users": len(eval_rows), "val_positives": total_rel,
        },
        "recall_ceiling": ceiling,
        "hyperparameter_scan_val_recall@50": {
            "itemcf_shrink": {str(k): round(v, 4) for k, v in shrink_scan.items()},
            "als_reg": {str(k): round(v, 4) for k, v in reg_scan.items()},
            "selected": {"itemcf_shrink": best_shrink, "als_reg": best_reg},
        },
        "routes": route_metrics,
        "sensitivity": sensitivity,
        "bucket_truncation_buckets": bucket_info,
        "candidate_pool": {
            "rows": len(pool_rows),
            "avg_per_user": round(float(np.mean(pool_sizes)), 2),
            "min_per_user": int(min(pool_sizes)), "max_per_user": int(max(pool_sizes)),
            "pool_recall_val_macro": round(pool_recall_macro, 4),
            "pool_recall_val_micro": round(pool_hits / total_rel, 4),
            "coverage_of_all_movies": round(pool_cov / ALL_MOVIES, 4),
            "csv_md5": pool_md5,
            "csv_in_repo": False,
        },
    }
    out = os.path.join(ROOT, "data", "recall_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(f"wrote {out} + {pool_path} (md5 {pool_md5})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""离线评估层：指标到底怎么算，写死在代码里，不靠口头约定。

口径（切片 4，依据笔记 Day278 离线门禁 + Day286 指标口径五问）：

- 相关集：评估期内点过、且 train 期没点过的新物品（二值相关，
  点过=1、没点=0，不分点击次数）。排除 train 已点过的，因为候选池
  也排除它们——分母里放够不着的物品，Recall 会被人为压低。
- 只对至少有 1 个相关物品的用户算 Recall/NDCG 并宏平均（先逐用户
  算、再对用户取平均，每个用户权重相等）。没有新点击的用户没法算
  Recall，单独报人数，不悄悄塞进分母也不假装他们是 0 分。
- Recall@K = 前 K 名命中的相关物品数 / 该用户相关物品总数。
  另报微平均（全部命中数 / 全部相关数）作对照：相关物品多的用户
  在微平均里权重更大，两个数不一样是正常的，报数必须说清是哪种。
- NDCG@K：命中越靠前分越高，第 r 名（1 起）命中得 1/log2(r+1)，
  再除以理想排序（相关物品全排最前）的得分，落在 [0, 1]。
- coverage@K = 所有被服务用户前 K 名出现过的不同物品数 / 全库物品数，
  防「只推热门那几样」。这里按全部用户算（含冷用户，他们也被服务、
  也占曝光），和召回切片排除冷用户的口径不同，文档里标明。
- AUC（在 ranking.py）：评估期曝光上随机抽一正一负，正样本分更高
  的概率。它看的是曝光分布上的逐条区分度，和池内 top-K 名单质量
  不是一回事（切片 3 已实测两者会打架），只作次指标报告。

不确定性：逐用户指标做配对 bootstrap（同一批用户重抽样，比较两个
方法的差），固定 seed 可复现。注意它只刻画「换一批用户」的抽样
噪声，不刻画换一颗数据生成 seed 的波动——后者本项目没测，不假装。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def relevant_new_clicks(period: pd.DataFrame,
                        R: np.ndarray) -> dict[int, set[int]]:
    """评估期相关集：期内点过、train 期（R）没点过的新物品。

    与召回切片 relevant_from_val 同一逻辑，泛化到任意评估期
    （val / test 都能用），保证两个时期的口径逐字一致。
    """
    rel: dict[int, set[int]] = {}
    for u, group in period[period["clicked"] == 1].groupby("user_id"):
        new = set(group["item_id"].tolist()) - set(np.where(R[u] > 0)[0].tolist())
        if new:
            rel[int(u)] = new
    return rel


def per_user_metrics(ranked: dict[int, list[int]],
                     rel: dict[int, set[int]],
                     ks: tuple[int, ...] = (10, 20)) -> dict[str, np.ndarray]:
    """逐用户 Recall@K / NDCG@K，返回与 sorted(rel) 对齐的数组。

    宏平均就是对这些数组取 mean；配对 bootstrap 直接重抽这些数组，
    保证「报的均值」和「算 CI 的原始量」是同一份数。
    """
    users = sorted(rel)
    out: dict[str, np.ndarray] = {}
    for k in ks:
        recalls = np.empty(len(users))
        ndcgs = np.empty(len(users))
        for idx, u in enumerate(users):
            relevant = rel[u]
            topk = ranked.get(u, [])[:k]
            hits = [1.0 if item in relevant else 0.0 for item in topk]
            recalls[idx] = sum(hits) / len(relevant)
            dcg = sum(h / np.log2(rank + 2) for rank, h in enumerate(hits))
            ideal = sum(1.0 / np.log2(rank + 2)
                        for rank in range(min(k, len(relevant))))
            ndcgs[idx] = dcg / ideal if ideal > 0 else 0.0
        out[f"recall@{k}"] = recalls
        out[f"ndcg@{k}"] = ndcgs
    return out


def micro_recall(ranked: dict[int, list[int]], rel: dict[int, set[int]],
                 k: int) -> float:
    """微平均 Recall@K：全部命中 / 全部相关（相关多的用户权重更大）。"""
    hits = sum(len(set(ranked.get(u, [])[:k]) & relevant)
               for u, relevant in rel.items())
    total = sum(len(relevant) for relevant in rel.values())
    return hits / total if total else 0.0


def coverage_at_k(ranked: dict[int, list[int]], k: int, n_items: int) -> float:
    """coverage@K：所有被服务用户前 K 名的不同物品数 / 全库物品数。"""
    seen: set[int] = set()
    for items in ranked.values():
        seen.update(items[:k])
    return len(seen) / n_items if n_items else 0.0


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 10000,
                      seed: int = 20261224) -> tuple[float, float]:
    """逐用户指标均值的 bootstrap 95% 百分位区间（固定 seed 可复现）。"""
    rng = np.random.default_rng(seed)
    n = len(values)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray,
                          n_boot: int = 10000,
                          seed: int = 20261224) -> dict[str, float]:
    """配对 bootstrap：同一批用户上 a-b 的均值差、95% CI、差>0 的比例。

    配对的关键：每次重抽样抽的是用户下标，a 和 b 用同一批下标——
    两个方法面对同一批人，用户难易的共同波动被抵消，差的噪声
    比各自 CI 相减要小得多。
    """
    if len(a) != len(b):
        raise ValueError("paired bootstrap needs aligned per-user arrays")
    diff = a - b
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "diff": float(diff.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "prob_diff_positive": float((means > 0).mean()),
    }


def decide_default_ranking(primary: dict[str, float],
                           candidate: str = "logreg_ranking",
                           baselines: tuple[str, ...] = ("popularity",
                                                          "rrf_fusion"),
                           fallback: str = "rrf_fusion") -> str:
    """预注册验收线（2026-12-24 08:40 打开 test 前定死，见进度记录）：

    主指标 NDCG@10 上候选方法必须**同时严格高于**每个基线，
    才留作默认排序；输给或打平任一个，默认退回更简单的 fallback，
    候选保留为实验记录。次指标不推翻这个判定。
    """
    if all(primary[candidate] > primary[b] for b in baselines):
        return candidate
    return fallback

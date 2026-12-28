"""排序层：召回池里几十个候选，谁排前面？

做法（pointwise 逻辑回归，手写 NumPy 梯度下降；本机无 sklearn，
不假装跑过原框架）：把「用户会不会点这个物品」当二分类，
特征只用**标签期之前**的历史算，绝不偷看标签期本身：

- 训练样本：train 期后段曝光（天 7-9，6000 条），标签 = clicked；
  特征统计只用天 0-6 的历史。同一物品在标签期被点没点，
  不会进入它自己的特征（防泄漏，笔记 Day276/277 的时间纪律）。
- 给 val 候选池打分时，特征统计换成全 train 期（天 0-9）——
  特征**定义**一模一样，只是历史窗口更新。这正是线上每天
  用最新历史给明天打分的样子；定义不一致就是 training-serving
  skew（Day277 实测 AUC 掉 0.12），所以特征只在这里定义一次，
  训练和打分共用同一份代码。
- val 期（天 10-11）只做评估与选 L2 正则，test 期（天 12-13）
  本切片不碰，留给离线评估切片做最终验收。

特征（8 个，顺序写死在 FEATURE_NAMES，权重和这个顺序绑死）：
1. cat_affinity      用户历史点击里该类目占比（拉普拉斯平滑，
                     冷用户 = 1/8 均匀先验，不给假信号）
2. user_cat_ctr      用户对该类目的历史点击率（平滑到全局 CTR）
3. item_pop_log      物品历史点击数 log1p（热门度）
4. item_ctr_smooth   物品历史点击率（平滑，曝光少的物品不虚高）
5. user_activity_log 用户历史点击数 log1p
6. rr_popularity     物品在热门路的倒数名次 1/rank
7. rr_itemcf         物品在 ItemCF 路的倒数名次
8. rr_mf             物品在矩阵分解路的倒数名次

故意不用的特征：
- position（展示位置）：打分时还不知道排第几，且它带位置偏置，
  用了等于学「排前面就点」，不是学喜好。
- 是否点过该物品：候选池已排除 train 点过的，线上恒为 0，
  训练里却不恒为 0——典型的训练/线上不一致，直接不用。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG, DataConfig
from .recall import (
    DEFAULT_RECALL,
    als_mf_scores,
    build_click_matrix,
    itemcf_scores,
    popularity_scores,
)

FEATURE_NAMES = [
    "cat_affinity",
    "user_cat_ctr",
    "item_pop_log",
    "item_ctr_smooth",
    "user_activity_log",
    "rr_popularity",
    "rr_itemcf",
    "rr_mf",
]


@dataclass(frozen=True)
class RankConfig:
    """排序超参。l2 由 val 期 NDCG@10 在小网格里选（见脚本输出）。"""

    hist_end_day: int = 7      # 特征历史窗口 [0,7)，标签窗口 [7,10)
    l2: float = 0.01           # L2 正则强度（对标准化后的权重）
    lr: float = 0.5            # 全批量梯度下降步长（特征已标准化）
    iters: int = 1000
    item_ctr_prior: float = 20.0   # 物品 CTR 平滑先验强度（伪曝光数）
    user_cat_prior: float = 10.0   # 用户-类目 CTR 平滑先验强度


DEFAULT_RANK = RankConfig()


@dataclass
class FeatureStats:
    """一个历史窗口算出的全部特征原料。训练/打分各建一份，定义共用。"""

    item_category: np.ndarray        # [item] -> category
    cat_affinity: np.ndarray         # [user, category] 平滑占比
    user_cat_ctr: np.ndarray         # [user, category] 平滑点击率
    item_pop_log: np.ndarray         # [item]
    item_ctr_smooth: np.ndarray      # [item]
    user_activity_log: np.ndarray    # [user]
    rr: dict[str, np.ndarray]        # route -> [user, item] 倒数名次
    route_scores: dict[str, np.ndarray]  # route -> [user, item] 原始分（基线用）


def _reciprocal_ranks(scores: np.ndarray) -> np.ndarray:
    """每行按分数降序排名（并列按 item_id 升序），返回 1/rank。

    名次在全库 200 个物品上算，训练样本和候选池同一口径；
    不用候选池里 top50 的截断名次，避免两边定义不一致。
    """
    order = np.argsort(-scores, axis=1, kind="stable")  # [user, rank-1] -> item
    ranks = np.empty_like(order)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, scores.shape[1] + 1)[None, :]
    return 1.0 / ranks


def build_feature_stats(history: pd.DataFrame, items: pd.DataFrame,
                        cfg: DataConfig = DEFAULT_CONFIG,
                        rcfg: RankConfig = DEFAULT_RANK) -> FeatureStats:
    """只用 history 窗口的曝光/点击，算出全部特征原料。

    调用方负责保证 history 严格早于标签期——本函数不看 day 列，
    时间纪律在脚本里切分时保证，测试里单独验。
    """
    item_category = (items.sort_values("item_id")["category_id"]
                     .to_numpy(dtype=int))
    global_ctr = float(history["clicked"].mean()) if len(history) else 0.0

    clicks = history[history["clicked"] == 1]
    # 用户-类目点击数 / 曝光数
    uc_click = np.zeros((cfg.n_users, cfg.n_categories))
    uc_impr = np.zeros((cfg.n_users, cfg.n_categories))
    np.add.at(uc_click, (clicks["user_id"].to_numpy(),
                         clicks["category_id"].to_numpy()), 1.0)
    np.add.at(uc_impr, (history["user_id"].to_numpy(),
                        history["category_id"].to_numpy()), 1.0)
    # 类目亲和：点击占比 + 每类 1 个伪点击（冷用户得到均匀 1/8）
    cat_affinity = (uc_click + 1.0) / (uc_click.sum(axis=1, keepdims=True)
                                        + cfg.n_categories)
    user_cat_ctr = ((uc_click + rcfg.user_cat_prior * global_ctr)
                    / (uc_impr + rcfg.user_cat_prior))

    item_clicks = np.zeros(cfg.n_items)
    item_imprs = np.zeros(cfg.n_items)
    np.add.at(item_clicks, clicks["item_id"].to_numpy(), 1.0)
    np.add.at(item_imprs, history["item_id"].to_numpy(), 1.0)
    item_pop_log = np.log1p(item_clicks)
    item_ctr_smooth = ((item_clicks + rcfg.item_ctr_prior * global_ctr)
                       / (item_imprs + rcfg.item_ctr_prior))

    user_clicks = np.zeros(cfg.n_users)
    np.add.at(user_clicks, clicks["user_id"].to_numpy(), 1.0)
    user_activity_log = np.log1p(user_clicks)

    # 三路召回分数在同一历史窗口上重算（和召回切片同一套函数/超参）
    R = build_click_matrix(history, cfg)
    route_scores = {
        "popularity": popularity_scores(R),
        "itemcf": itemcf_scores(R, DEFAULT_RECALL.itemcf_shrink),
        "mf": als_mf_scores(R, DEFAULT_RECALL),
    }
    rr = {name: _reciprocal_ranks(s) for name, s in route_scores.items()}

    return FeatureStats(
        item_category=item_category,
        cat_affinity=cat_affinity,
        user_cat_ctr=user_cat_ctr,
        item_pop_log=item_pop_log,
        item_ctr_smooth=item_ctr_smooth,
        user_activity_log=user_activity_log,
        rr=rr,
        route_scores=route_scores,
    )


def feature_matrix(pairs: pd.DataFrame, stats: FeatureStats) -> np.ndarray:
    """(user_id, item_id) 表 -> 特征矩阵，列顺序 = FEATURE_NAMES。"""
    u = pairs["user_id"].to_numpy(dtype=int)
    i = pairs["item_id"].to_numpy(dtype=int)
    c = stats.item_category[i]
    return np.column_stack([
        stats.cat_affinity[u, c],
        stats.user_cat_ctr[u, c],
        stats.item_pop_log[i],
        stats.item_ctr_smooth[i],
        stats.user_activity_log[u],
        stats.rr["popularity"][u, i],
        stats.rr["itemcf"][u, i],
        stats.rr["mf"][u, i],
    ])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # 分段算，避免 exp 溢出
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


@dataclass
class LogRegModel:
    weights: np.ndarray      # 标准化空间里的权重，与 FEATURE_NAMES 对应
    bias: float
    mean: np.ndarray         # 训练样本特征均值（打分时必须用同一份）
    std: np.ndarray
    train_logloss: float     # 训练结束时的平均对数损失（含不含正则见函数）


def train_logreg(X: np.ndarray, y: np.ndarray,
                 rcfg: RankConfig = DEFAULT_RANK,
                 sample_weight: np.ndarray | None = None) -> LogRegModel:
    """全批量梯度下降训逻辑回归：标准化 -> 迭代 -> 返回模型。

    损失 = 加权平均对数损失 + l2 * |w|^2（偏置不正则化）；
    sample_weight 为 None 时等价于全 1（切片 7 回流 v1 主训练集
    权重全 1，IPS 权重留待样本够了再用，接口先备好并留档）。
    零初始化 + 固定步长，同数据重跑逐字一致。
    """
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std == 0.0, 1.0, std)   # 常量特征不除零
    Xs = (X - mean) / std
    w = np.zeros(X.shape[1])
    b = 0.0
    if sample_weight is None:
        sw = np.ones(len(y))
    else:
        sw = np.asarray(sample_weight, dtype=float)
        if sw.shape != (len(y),) or (sw < 0).any() or sw.sum() <= 0:
            raise ValueError("sample_weight must be non-negative, "
                             "same length as y, positive sum")
    total = sw.sum()
    for _ in range(rcfg.iters):
        p = _sigmoid(Xs @ w + b)
        err = sw * (p - y)
        grad_w = Xs.T @ err / total + 2.0 * rcfg.l2 * w
        grad_b = err.sum() / total
        w -= rcfg.lr * grad_w
        b -= rcfg.lr * grad_b
    return LogRegModel(weights=w, bias=float(b), mean=mean, std=std,
                       train_logloss=logloss(y, _sigmoid(Xs @ w + b)))


def predict_proba(model: LogRegModel, X: np.ndarray) -> np.ndarray:
    """用训练时的 mean/std 标准化后打分（skew 防线：不许用打分批自己的）。"""
    return _sigmoid(((X - model.mean) / model.std) @ model.weights + model.bias)


def logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def auc(y: np.ndarray, scores: np.ndarray) -> float:
    """AUC（Mann-Whitney 秩法，并列取平均秩）：随机抽一正一负，
    正样本分更高的概率。0.5 = 瞎猜。"""
    y = np.asarray(y)
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0   # 平均秩（1 起）
        i = j + 1
    n_pos = int((y == 1).sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


def ranking_metrics(ranked: dict[int, list[int]],
                    rel: dict[int, set[int]],
                    ks: tuple[int, ...] = (10, 20)) -> dict[str, float]:
    """在候选池排序结果上算 Recall@K 与 NDCG@K（对用户宏平均）。

    ranked[u] = 该用户候选池按分数降序的 item 列表；
    rel 与召回切片同一口径（val 新点击）。NDCG 把命中位置算进去：
    命中越靠前分越高，折扣 1/log2(名次+1)，再除以理想排序的 DCG。
    """
    out: dict[str, float] = {}
    for k in ks:
        recalls, ndcgs = [], []
        for u, relevant in rel.items():
            topk = ranked.get(u, [])[:k]
            hits = [1.0 if item in relevant else 0.0 for item in topk]
            recalls.append(sum(hits) / len(relevant))
            dcg = sum(h / np.log2(rank + 2) for rank, h in enumerate(hits))
            ideal = sum(1.0 / np.log2(rank + 2)
                        for rank in range(min(k, len(relevant))))
            ndcgs.append(dcg / ideal if ideal > 0 else 0.0)
        out[f"recall@{k}"] = float(np.mean(recalls)) if recalls else 0.0
        out[f"ndcg@{k}"] = float(np.mean(ndcgs)) if ndcgs else 0.0
    return out


def rank_pool(pool: pd.DataFrame, scores: np.ndarray) -> dict[int, list[int]]:
    """候选池按给定分数逐用户排序（并列按 item_id 升序，可复现）。"""
    df = pool[["user_id", "item_id"]].copy()
    df["score"] = scores
    df = df.sort_values(["user_id", "score", "item_id"],
                        ascending=[True, False, True], kind="stable")
    return {int(u): g["item_id"].astype(int).tolist()
            for u, g in df.groupby("user_id")}

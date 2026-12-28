"""冷启动分层兜底与探索预算（切片 6，依据笔记 Day305）。

Day305 的施工顺序：诊断分三类、兜底分四层、探索给预算、
验收看切片、老用户不陪跑。落到本项目：

实体状态只用**打分时点之前**的历史判定（特征快照窗口内）：
- ``unseen_entity``     从未在历史里出现过（曝光数 = 0）；
- ``seen_no_positive``  出现过但一次正反馈都没有（曝光 > 0、点击 = 0）——
  这和"从未出现"不是一回事：前者是系统试过、没人点，后者是系统
  根本没见过，两者的先验和处置都不同，日志里必须分开；
- ``short_history``     有正反馈但太少（1 <= 点击 < 阈值），估不准偏好；
- ``warm``              点击达到阈值，走正常排序。

特征缺失/过期（``feature_missing`` / ``feature_stale``）是数据管道
问题，不是真冷启动，fallback_reason 单独标，不混进冷启动段统计。

兜底分层（冷用户一屏 k 个位置的拼法，默认 k=10）：
- L1 热门保底 60%：全站热门，保证不空、不离谱；
- L2 类目层 20%：短历史用户用已点类目的类目热门；无历史用户用
  未被热门层覆盖类目的代表物品（首屏探针，覆盖要广）；
- L4 探索位 20%（预算上限，写死在配置里）：Thompson 采样选类目
  （Beta 后验，注册/历史信号只作先验伪计数，不作硬规则），
  其中一格给冷物品探针（新物品也要有第一次曝光的机会），
  其余给该类目的热门代表。探索只对冷用户全开；暖用户只留
  1 格新物品探针且放在末位（新物品的第一次曝光只能借暖流量，
  但成本要封顶并单独量，见 run_cold_start 的 warm_guardrail 段）。

诚实边界：合成数据 train 期 300 用户/200 物品全部出现过，
零点击用户只有 1 人、零点击物品 13 个，自然时间切分的冷启动段
基本为空、不可估。效果评估用**受控实体遮蔽模拟**
（scripts/run_cold_start.py）：把抽中的用户/物品从 train 历史里
整段遮掉，热门榜、召回、统计特征、模型标准化 mean/std 全部在
遮蔽后重算，再看未来期点击。模拟数字只说明这套分层在这类
合成结构下的行为，不代表真实冷启动收益。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UNSEEN = "unseen_entity"
SEEN_NO_POSITIVE = "seen_no_positive"
SHORT_HISTORY = "short_history"
WARM = "warm"
COLD_STATES = (UNSEEN, SEEN_NO_POSITIVE, SHORT_HISTORY)

LOG_SCHEMA_VERSION = 3  # v3（切片 7）：policy_version / slot_type /
# propensity / Thompson 后验与逐请求 rng_seed / 数值型 feature_cutoff_day
COLD_MODEL_VERSION = "cold_start_tiered_v1"


@dataclass(frozen=True)
class ColdStartConfig:
    """冷启动与探索预算配置。预算写进配置，不靠口头约定（Day305）。"""

    short_history_clicks: int = 3     # 点击 < 3 算历史太短
    popularity_share: float = 0.6     # L1 热门保底占比
    category_share: float = 0.2       # L2 类目层占比
    exploration_share: float = 0.2    # L4 探索预算上限（冷用户）
    warm_probe_slots: int = 1         # 暖用户新物品探针格数（末位，封顶）
    prior_clicks: float = 1.0         # Beta 先验伪计数（弱先验）
    prior_impressions: float = 2.0
    seed: int = 20261226              # Thompson 采样种子（可复现）


DEFAULT_COLD = ColdStartConfig()


def classify_entity(impressions: int, clicks: int,
                    cfg: ColdStartConfig = DEFAULT_COLD) -> str:
    """按打分时点前的历史计数判定实体状态。"""
    if impressions <= 0:
        return UNSEEN
    if clicks <= 0:
        return SEEN_NO_POSITIVE
    if clicks < cfg.short_history_clicks:
        return SHORT_HISTORY
    return WARM


def slot_counts(k: int, cfg: ColdStartConfig = DEFAULT_COLD
                ) -> tuple[int, int, int]:
    """k 个位置拆成 (热门, 类目, 探索)。k=10 -> (6, 2, 2)。

    小 k 时探索/类目按四舍五入，热门补齐余数，保证总数 = k
    且探索永不超过预算占比向上取整。
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    exploration = int(round(k * cfg.exploration_share))
    category = int(round(k * cfg.category_share))
    popularity = k - exploration - category
    if popularity < 0:  # 极端小 k 的兜底：先砍类目、再砍探索
        category = max(0, category + popularity)
        popularity = k - exploration - category
    return popularity, category, exploration


def thompson_posterior(cat_clicks: np.ndarray,
                       cat_impressions: np.ndarray,
                       cfg: ColdStartConfig = DEFAULT_COLD
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Beta 后验参数：alpha = 先验伪点击 + 真点击，
    beta = 先验伪未点 + 真未点。切片 7 起 alpha/beta 要进日志——
    事后无法重构当时后验，propensity 估计靠它。"""
    alpha = cfg.prior_clicks + np.asarray(cat_clicks, dtype=float)
    beta = (cfg.prior_impressions - cfg.prior_clicks
            + np.maximum(np.asarray(cat_impressions, dtype=float)
                         - np.asarray(cat_clicks, dtype=float), 0.0))
    return alpha, beta


def thompson_sample(cat_clicks: np.ndarray,
                    cat_impressions: np.ndarray,
                    rng: np.random.Generator,
                    cfg: ColdStartConfig = DEFAULT_COLD
                    ) -> tuple[list[int], np.ndarray,
                               np.ndarray, np.ndarray]:
    """一次 Thompson 抽样：返回 (类目顺序, theta, alpha, beta)。

    theta 是这次请求实际抽到的值，必须随日志留档（切片 7）：
    只记后验均值冒充选择概率是错的，均值不是被选中的概率。
    """
    alpha, beta = thompson_posterior(cat_clicks, cat_impressions, cfg)
    theta = rng.beta(alpha, beta)
    order = [int(c) for c in np.argsort(-theta, kind="stable")]
    return order, theta, alpha, beta


def thompson_category_order(cat_clicks: np.ndarray,
                            cat_impressions: np.ndarray,
                            rng: np.random.Generator,
                            cfg: ColdStartConfig = DEFAULT_COLD
                            ) -> list[int]:
    """按 Beta 后验采样给类目排序（Thompson）。

    无历史时退化为均匀先验采样（广覆盖探针）；点击一来后验被
    行为接管——先验是旋钮，不是硬规则（Day305 概念三）。
    """
    return thompson_sample(cat_clicks, cat_impressions, rng, cfg)[0]


def stratified_sample(counts: np.ndarray, n_sample: int,
                      rng: np.random.Generator,
                      n_strata: int = 4) -> list[int]:
    """按活跃度/热度分层抽实体（遮蔽模拟用）。

    只抽热门实体会让冷启动看起来比真实难、只抽冷门实体则相反；
    按计数分位数分层、层内等比例抽，遮蔽集的难度结构接近全库。
    并列计数多时分位边界会重合，用秩次分层保证每层有人。
    """
    n = len(counts)
    if not 0 < n_sample <= n:
        raise ValueError(f"n_sample {n_sample} out of range for n={n}")
    order = np.argsort(np.asarray(counts), kind="stable")
    strata = np.array_split(order, n_strata)
    picked: list[int] = []
    # 等比例分配，余数给前面的层；层内无放回抽
    base, rem = divmod(n_sample, n_strata)
    for s_idx, stratum in enumerate(strata):
        take = base + (1 if s_idx < rem else 0)
        take = min(take, len(stratum))
        if take:
            picked.extend(rng.choice(stratum, size=take,
                                     replace=False).tolist())
    return sorted(int(x) for x in picked)


def ndcg_at_k(ranked: list[int], relevant: set[int], k: int = 10) -> float:
    """单用户 NDCG@k（二值相关，口径与 evaluation.py 一致）。"""
    hits = [1.0 if item in relevant else 0.0 for item in ranked[:k]]
    dcg = sum(h / np.log2(rank + 2) for rank, h in enumerate(hits))
    ideal = sum(1.0 / np.log2(rank + 2)
                for rank in range(min(k, len(relevant))))
    return float(dcg / ideal) if ideal > 0 else 0.0


def history_counts(history, n_users: int, n_items: int,
                   n_categories: int) -> dict[str, np.ndarray]:
    """从历史曝光表算实体计数（判定状态与 Thompson 后验的原料）。

    只数传入窗口内的行——调用方负责保证窗口严格早于打分时点，
    遮蔽模拟里传入的是遮蔽后的历史，被遮实体计数自然为 0。
    """
    user_impr = np.zeros(n_users)
    user_click = np.zeros(n_users)
    item_impr = np.zeros(n_items)
    item_click = np.zeros(n_items)
    uc_click = np.zeros((n_users, n_categories))
    uc_impr = np.zeros((n_users, n_categories))
    if len(history):
        clicks = history[history["clicked"] == 1]
        np.add.at(user_impr, history["user_id"].to_numpy(), 1.0)
        np.add.at(item_impr, history["item_id"].to_numpy(), 1.0)
        np.add.at(uc_impr, (history["user_id"].to_numpy(),
                            history["category_id"].to_numpy()), 1.0)
        if len(clicks):
            np.add.at(user_click, clicks["user_id"].to_numpy(), 1.0)
            np.add.at(item_click, clicks["item_id"].to_numpy(), 1.0)
            np.add.at(uc_click, (clicks["user_id"].to_numpy(),
                                 clicks["category_id"].to_numpy()), 1.0)
    return {
        "user_impressions": user_impr,
        "user_click_counts": user_click,
        "item_impressions": item_impr,
        "item_click_counts": item_click,
        "user_category_clicks": uc_click,
        "user_category_impressions": uc_impr,
    }

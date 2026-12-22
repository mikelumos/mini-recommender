"""数据流水线：合成日志 -> 清洗 -> 质量检查 -> 按时间划分。

对应笔记 Day276 的纪律，落成代码只有四条：
1. 一行 = 一次曝光，带 event_id（去重主键）、request_id（同屏一组）、
   position（位置偏置的载体）、day/ts（时间纪律靠它）。
2. 负样本 = 曝光过但没点击；没曝光过的物品不进样本表（空格 != 负样本）。
3. 清洗顺序：先剔非法行 -> 再剔机器人 -> 最后按 event_id 去重。
4. 划分按时间切，绝不随机打乱（随机划分 = 偷看未来）。

合成数据的真规律（生成时埋入，模型不知道）：
- 每个用户对 8 个类目各有一个偏好强度，每个物品属于一个类目、有固有质量；
- 点击概率 = sigmoid(类目偏好 + 物品质量 - 0.18*(position-1) - 2.2)，
  位置越靠后越难被点（位置偏置）；
- 曝光本身偏向高质量物品（旧系统爱推的曝光多，曝光偏置）。
本机没有 sklearn，全程 NumPy/Pandas 手写并如实标注。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG, DataConfig

EVENT_COLUMNS = [
    "event_id", "request_id", "user_id", "item_id", "category_id",
    "position", "day", "ts", "clicked", "is_bot",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_catalog(cfg: DataConfig = DEFAULT_CONFIG):
    """生成用户表、物品表，以及只供生成用的隐藏真规律（不落盘、不喂模型）。"""
    rng = np.random.default_rng(cfg.seed)
    # 用户对每个类目的偏好：正态分布，均值 0
    user_taste = rng.normal(0.0, 1.0, size=(cfg.n_users, cfg.n_categories))
    item_category = rng.integers(0, cfg.n_categories, size=cfg.n_items)
    item_quality = rng.normal(0.0, 0.8, size=cfg.n_items)

    users = pd.DataFrame({"user_id": np.arange(cfg.n_users)})
    items = pd.DataFrame({
        "item_id": np.arange(cfg.n_items),
        "category_id": item_category,
    })
    hidden = {"user_taste": user_taste, "item_quality": item_quality}
    return users, items, hidden


def generate_clean_events(cfg: DataConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """生成干净的曝光日志底表：days 天，每天 impressions_per_day 条。"""
    _, items, hidden = generate_catalog(cfg)
    rng = np.random.default_rng(cfg.seed + 1)
    item_category = items["category_id"].to_numpy()
    item_quality = hidden["item_quality"]
    user_taste = hidden["user_taste"]

    # 曝光偏置：质量越高的物品越容易被旧系统推出来
    exposure_weight = np.exp(0.7 * item_quality)
    exposure_prob = exposure_weight / exposure_weight.sum()

    frames = []
    event_id = 0
    for day in range(cfg.days):
        n = cfg.impressions_per_day
        user_id = rng.integers(0, cfg.n_users, size=n)
        item_id = rng.choice(cfg.n_items, size=n, p=exposure_prob)
        category_id = item_category[item_id]
        position = rng.integers(1, 11, size=n)  # 列表位置 1..10
        logit = (
            user_taste[user_id, category_id]
            + item_quality[item_id]
            - 0.18 * (position - 1)
            - 2.2
        )
        clicked = (rng.random(n) < _sigmoid(logit)).astype(int)
        frames.append(pd.DataFrame({
            "event_id": np.arange(event_id, event_id + n),
            # 每 10 条曝光算一次请求（一屏），request_id 把同屏拼回来
            "request_id": day * (n // 10) + np.arange(n) // 10,
            "user_id": user_id,
            "item_id": item_id,
            "category_id": category_id,
            "position": position,
            "day": day,
            # ts：当天内的秒数偏移，只要求单调可比，不冒充真实时钟
            "ts": day * 86400 + np.arange(n) * (86400 // n),
            "clicked": clicked,
            "is_bot": 0,
        }))
        event_id += n
    return pd.concat(frames, ignore_index=True)[EVENT_COLUMNS]


def inject_pollution(clean: pd.DataFrame,
                     cfg: DataConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """往干净底表注入三类污染，得到「原始层」日志（数量由 cfg 写死）。"""
    rng = np.random.default_rng(cfg.seed + 2)
    parts = [clean]

    # 1) 重复上报：偏向点击行重复（真实场景里点击上报更容易重试），
    #    所以污染的不只是行数，还有标签分布。
    clicked_rows = clean[clean["clicked"] == 1]
    dup_idx = rng.choice(clicked_rows.index.to_numpy(),
                         size=cfg.n_duplicate_reports, replace=True)
    parts.append(clean.loc[dup_idx])

    # 2) 机器人流量：点击率异常高（约 85%），不剔除会抬高 CTR。
    n = cfg.n_bot_rows
    parts.append(pd.DataFrame({
        "event_id": np.arange(10_000_000, 10_000_000 + n),
        "request_id": -1,
        "user_id": rng.integers(0, cfg.n_users, size=n),
        "item_id": rng.integers(0, cfg.n_items, size=n),
        "category_id": rng.integers(0, cfg.n_categories, size=n),
        "position": rng.integers(1, 11, size=n),
        "day": rng.integers(0, cfg.days, size=n),
        "ts": rng.integers(0, cfg.days * 86400, size=n),
        "clicked": (rng.random(n) < 0.85).astype(int),
        "is_bot": 1,
    }))

    # 3) 脏数据：user/item/position 非法各 1/3。
    n = cfg.n_dirty_rows
    dirty = pd.DataFrame({
        "event_id": np.arange(20_000_000, 20_000_000 + n),
        "request_id": -2,
        "user_id": rng.integers(0, cfg.n_users, size=n),
        "item_id": rng.integers(0, cfg.n_items, size=n),
        "category_id": rng.integers(0, cfg.n_categories, size=n),
        "position": rng.integers(1, 11, size=n),
        "day": rng.integers(0, cfg.days, size=n),
        "ts": rng.integers(0, cfg.days * 86400, size=n),
        "clicked": rng.integers(0, 2, size=n),
        "is_bot": 0,
    })
    third = n // 3
    dirty.loc[dirty.index[:third], "user_id"] = -1
    dirty.loc[dirty.index[third:2 * third], "item_id"] = -1
    dirty.loc[dirty.index[2 * third:], "position"] = 0
    parts.append(dirty)

    raw = pd.concat(parts, ignore_index=True)
    # 原始日志到达顺序是乱的，打乱后落仓
    return raw.sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)


def clean_events(raw: pd.DataFrame,
                 cfg: DataConfig = DEFAULT_CONFIG) -> tuple[pd.DataFrame, dict]:
    """三步清洗，返回清洗后表和每一步的行数/CTR（验收看逐级变化）。"""
    report: dict = {}

    def record(step: str, df: pd.DataFrame) -> None:
        report[step] = {
            "rows": int(len(df)),
            "clicks": int(df["clicked"].sum()),
            "ctr": round(float(df["clicked"].mean()), 4) if len(df) else 0.0,
        }

    record("raw", raw)
    # 第一步：剔非法行（连主键都不全的行没法去重，先剔）
    df = raw[
        raw["user_id"].between(0, cfg.n_users - 1)
        & raw["item_id"].between(0, cfg.n_items - 1)
        & raw["position"].between(1, 10)
        & raw["day"].between(0, cfg.days - 1)
    ]
    record("after_drop_invalid", df)
    # 第二步：剔机器人
    df = df[df["is_bot"] == 0]
    record("after_drop_bot", df)
    # 第三步：按 event_id 去重，保留第一条
    df = df.drop_duplicates(subset="event_id", keep="first")
    record("after_dedup", df)

    df = df.sort_values(["ts", "event_id"]).reset_index(drop=True)
    return df[EVENT_COLUMNS], report


def quality_checks(df: pd.DataFrame,
                   cfg: DataConfig = DEFAULT_CONFIG) -> dict:
    """清洗后必须全过的质量门禁：任一不过，流水线应拦住下游。"""
    checks = {
        "event_id_unique": bool(df["event_id"].is_unique),
        "no_invalid_user": bool(df["user_id"].between(0, cfg.n_users - 1).all()),
        "no_invalid_item": bool(df["item_id"].between(0, cfg.n_items - 1).all()),
        "position_in_1_10": bool(df["position"].between(1, 10).all()),
        "no_bot_rows": bool((df["is_bot"] == 0).all()),
        "clicked_is_binary": bool(df["clicked"].isin([0, 1]).all()),
        "no_nulls": bool(df.notna().all().all()),
    }
    checks["all_passed"] = bool(all(checks.values()))
    return checks


def split_by_time(df: pd.DataFrame,
                  cfg: DataConfig = DEFAULT_CONFIG) -> dict[str, pd.DataFrame]:
    """按时间划分 train/val/test：训练期 < 验证期 < 测试期，互不重叠。"""
    return {
        "train": df[df["day"] < cfg.train_end_day].reset_index(drop=True),
        "val": df[df["day"].between(cfg.train_end_day, cfg.val_end_day - 1)]
        .reset_index(drop=True),
        "test": df[df["day"] >= cfg.val_end_day].reset_index(drop=True),
    }

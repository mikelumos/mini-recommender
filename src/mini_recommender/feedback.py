"""数据回流与再训练（切片 7，依据笔记 Day300/301/304）。

闭环：曝光日志（serving 响应，日志契约 v3）+ 点击事件
-> 按 request_id + item_id join 成带标签样本
-> 标签成熟/pending 判定 -> 探针分段隔离 -> 训练快照
（dataset_version / 截止 / 纳入规则版本留档）-> 再训练候选
-> 冻结 holdout 回归门禁（不自动替换，影子/灰度是切片 8）。

口径写死（2026-12-26/27 预记，cocoo 采纳，非小A选择）：
- 标签窗口 [event_day, event_day + label_window_days)；
  窗口外点击不算正例（归因窗口，Day300）。
- pending：未点击且 cutoff_day 还没越过窗口末端的曝光，
  标签没熟，不进训练（抢跑会系统性低估，Day300 实测）。
  已点击的正例一观测到就成熟，不等窗口走完。
- 去重键 request_id + item_id（曝光与点击都去，留最早）。
- top-k 即曝光假设：响应里每条 item 都算一次曝光，
  未点击 = 负样本（没建模位置考试概率，文档标注）。
- 探针隔离 v1：is_exploration 样本不进主训练集；
  探针点击可进新物品统计；探针未点击绝不作普通负样本
  （探针位曝光的不是模型选的物品，拿它当负例会教模型
  讨厌新物品，Day301 反馈回路）。
- propensity 原始值照记；IPS 权重裁剪只在训练时，
  且样本/ESS 够了才启用（ips_readiness 先查 ESS）。
- 无探针对照桶只设计进契约与分桶函数：合成数据量不了
  长期收益，不报对照结论。

诚实边界：本项目没有真实流量。run_feedback.py 的点击是
**回放式模拟**——served 物品若在 val 期被该用户真实点过
（合成数据内的真实点击）记为点击。它不是线上收益，
位置偏置/考试概率未建模，相关集本身带旧曝光策略的选择
偏差（Day301）。隐藏真规律不进特征、不进训练。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

INCLUSION_RULE_VERSION = "feedback_inclusion_v1"
DATASET_VERSION_PREFIX = "feedback_snapshot_v1"


@dataclass(frozen=True)
class FeedbackConfig:
    label_window_days: int = 2      # 归因窗口 [event, event+2)
    ips_weight_clip: float = 20.0   # IPS 权重裁剪上限（训练时）
    ips_min_ess: float = 100.0      # ESS 门槛：不够不启用 IPS
    ips_min_positives: int = 20     # 探针正例门槛：ESS 够但正例太少
                                    # 时 IPS 估计仍由个位数点击主导
    control_bucket_share: float = 0.05  # 无探针对照桶占比（契约设计）


DEFAULT_FEEDBACK = FeedbackConfig()


def assign_experiment_bucket(user_id: int,
                             cfg: FeedbackConfig = DEFAULT_FEEDBACK
                             ) -> str:
    """无探针对照桶分桶：按 user_id 哈希稳定分桶（同一用户
    永远同桶，避免桶内污染）。只设计契约，合成数据不量长期收益。"""
    digest = hashlib.sha256(
        f"no_probe_control:{int(user_id)}".encode()).digest()
    frac = int.from_bytes(digest[:8], "big") / 2**64
    return ("control_no_probe" if frac < cfg.control_bucket_share
            else "probe_enabled")


def flatten_responses(responses: list[dict]) -> pd.DataFrame:
    """serving 响应列表 -> 曝光表（一行一条 item 曝光）。"""
    rows = []
    for resp in responses:
        for it in resp["items"]:
            rows.append({
                "request_id": resp["request_id"],
                "user_id": resp["user_id"],
                "item_id": it["item_id"],
                "category_id": it["category_id"],
                "position": it["position"],
                "event_day": resp["event_day"],
                "feature_cutoff_day": resp["feature_cutoff_day"],
                "model_version": resp["model_version"],
                "policy_version": resp["policy_version"],
                "served_by": resp["served_by"],
                "segment": resp["segment"],
                "user_state": resp["user_state"],
                "item_state": it["item_state"],
                "tier": it["tier"],
                "slot_type": it["slot_type"],
                "is_exploration": bool(it["is_exploration"]),
                "propensity": it["propensity"],
                "propensity_basis": it["propensity_basis"],
                "score": it["score"],
                "score_type": it["score_type"],
                "experiment_bucket": resp["experiment_bucket"],
                "log_schema_version": resp["log_schema_version"],
            })
    return pd.DataFrame(rows)


def join_feedback(exposures: pd.DataFrame, clicks: pd.DataFrame,
                  cutoff_day: int,
                  cfg: FeedbackConfig = DEFAULT_FEEDBACK
                  ) -> tuple[pd.DataFrame, dict]:
    """曝光 + 点击事件 -> 带标签样本 + 审计计数。

    clicks 需含 request_id / item_id / click_day。
    返回表含 label（0/1）与 label_status（mature/pending）；
    pending 行 label 记 0 但不许进训练（build_snapshot 拦）。
    审计把每类丢弃都数清：重复曝光、重复点击、孤儿点击
    （join 不上曝光）、窗口外点击（早于曝光/晚于归因窗口）。
    """
    audit: dict[str, int] = {"exposure_rows_in": int(len(exposures)),
                             "click_events_in": int(len(clicks))}
    exp = exposures.drop_duplicates(subset=["request_id", "item_id"],
                                    keep="first").copy()
    audit["duplicate_exposures_dropped"] = int(len(exposures) - len(exp))

    clk = clicks.sort_values("click_day", kind="stable").drop_duplicates(
        subset=["request_id", "item_id"], keep="first").copy()
    audit["duplicate_clicks_dropped"] = int(len(clicks) - len(clk))

    merged = exp.merge(clk, on=["request_id", "item_id"], how="left",
                       indicator=True)
    audit["orphan_clicks"] = int(
        len(clk) - (merged["_merge"] == "both").sum())
    merged = merged.drop(columns=["_merge"])

    window_end = merged["event_day"] + cfg.label_window_days
    has_click = merged["click_day"].notna()
    in_window = has_click & (merged["click_day"] >= merged["event_day"]) \
        & (merged["click_day"] < window_end)
    audit["clicks_before_exposure"] = int(
        (has_click & (merged["click_day"] < merged["event_day"])).sum())
    audit["clicks_after_window"] = int(
        (has_click & (merged["click_day"] >= window_end)).sum())
    audit["matched_clicks_in_window"] = int(in_window.sum())

    merged["label"] = in_window.astype(int)
    # 正例观测到即成熟；负例要等 cutoff 越过窗口末端才成熟
    mature = in_window | (cutoff_day >= window_end)
    merged["label_status"] = np.where(mature, "mature", "pending")
    audit["mature_rows"] = int(mature.sum())
    audit["pending_rows"] = int((~mature).sum())
    audit["mature_positives"] = int(
        merged.loc[mature, "label"].sum())
    audit["cutoff_day"] = int(cutoff_day)
    audit["label_window_days"] = int(cfg.label_window_days)
    return merged.reset_index(drop=True), audit


def build_snapshot(labeled: pd.DataFrame, cutoff_day: int,
                   cfg: FeedbackConfig = DEFAULT_FEEDBACK
                   ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """带标签样本 -> (主训练集, 探针集, 快照元数据)。

    主训练集 = mature 且非探针；探针集单独返回（点击进新物品
    统计，未点击不作负样本）。断言 feature_cutoff_day <=
    event_day（point-in-time，偷看未来直接报错不静默放行）。
    dataset_version = 主训练集内容哈希：同数据同版本，
    换一行就换版本（Day304 幂等键）。
    """
    if labeled["feature_cutoff_day"].notna().any():
        bad = labeled[labeled["feature_cutoff_day"]
                      > labeled["event_day"]]
        if len(bad):
            raise ValueError(
                f"{len(bad)} rows have feature_cutoff_day > event_day "
                "(point-in-time leakage)")
    mature = labeled[labeled["label_status"] == "mature"].copy()
    main = mature[~mature["is_exploration"]].copy()
    probe = mature[mature["is_exploration"]].copy()
    main["sample_weight"] = 1.0
    main = main.reset_index(drop=True)
    probe = probe.reset_index(drop=True)

    keys = main[["request_id", "item_id", "event_day", "label"]] \
        .sort_values(["request_id", "item_id"], kind="stable")
    digest = hashlib.sha256(
        keys.to_csv(index=False).encode()).hexdigest()[:16]
    pos = int(main["label"].sum())
    meta = {
        "dataset_version": f"{DATASET_VERSION_PREFIX}_{digest}",
        "inclusion_rule_version": INCLUSION_RULE_VERSION,
        "cutoff_day": int(cutoff_day),
        "label_window_days": int(cfg.label_window_days),
        "main_rows": int(len(main)),
        "main_positives": pos,
        "main_negatives": int(len(main) - pos),
        "main_positive_rate": round(pos / len(main), 6) if len(main)
        else None,
        "neg_pos_ratio": round((len(main) - pos) / pos, 4) if pos
        else None,
        "negative_sampling": "none_all_mature_nonprobe_negatives",
        "sample_weight_policy": "all_ones_v1_ips_not_applied",
        "probe_rows": int(len(probe)),
        "probe_clicks": int(probe["label"].sum()) if len(probe) else 0,
        "probe_nonclicks_excluded_from_negatives": int(
            len(probe) - probe["label"].sum()) if len(probe) else 0,
        "pending_excluded": int(
            (labeled["label_status"] == "pending").sum()),
        "main_by_segment": {str(k): int(v) for k, v in
                            main.groupby("segment").size().items()},
        "main_by_slot_type": {str(k): int(v) for k, v in
                              main.groupby("slot_type").size().items()},
        "probe_by_slot_type": {str(k): int(v) for k, v in
                               probe.groupby("slot_type").size().items()},
    }
    return main, probe, meta


def ips_readiness(propensities: np.ndarray,
                  cfg: FeedbackConfig = DEFAULT_FEEDBACK,
                  n_positives: int | None = None) -> dict:
    """IPS 启用前检查：权重 = 1/propensity（裁剪到上限），
    ESS = (sum w)^2 / sum w^2（有效样本量）。ESS 太小说明
    少数大权重样本主导估计，方差爆炸——先查再用（Day301）。
    v1 只报告不启用，决定与数字一起留档。"""
    p = np.asarray(propensities, dtype=float)
    p = p[np.isfinite(p) & (p > 0)]
    if len(p) == 0:
        return {"n": 0, "ess_clipped": 0.0, "ess_unclipped": 0.0,
                "max_weight_unclipped": None,
                "weight_clip": cfg.ips_weight_clip,
                "min_ess_required": cfg.ips_min_ess,
                "ips_ready": False,
                "reason": "no probe propensities"}
    w = 1.0 / p
    w_clip = np.minimum(w, cfg.ips_weight_clip)
    ess = float(w_clip.sum() ** 2 / (w_clip ** 2).sum())
    ess_raw = float(w.sum() ** 2 / (w ** 2).sum())
    ess_ok = ess >= cfg.ips_min_ess
    pos_ok = (n_positives is None
              or n_positives >= cfg.ips_min_positives)
    ready = ess_ok and pos_ok
    if ready:
        reason = "ESS and probe positives above thresholds"
    elif not ess_ok:
        reason = "ESS below threshold; keep probe isolation in v1"
    else:
        reason = (f"probe positives {n_positives} below "
                  f"{cfg.ips_min_positives}; IPS would be driven by "
                  "a handful of clicks, keep probe isolation in v1")
    return {
        "n": int(len(p)),
        "propensity_min": round(float(p.min()), 6),
        "propensity_median": round(float(np.median(p)), 6),
        "max_weight_unclipped": round(float(w.max()), 4),
        "weight_clip": cfg.ips_weight_clip,
        "ess_clipped": round(ess, 2),
        "ess_unclipped": round(ess_raw, 2),
        "min_ess_required": cfg.ips_min_ess,
        "n_positives": n_positives,
        "min_positives_required": cfg.ips_min_positives,
        "ips_ready": bool(ready),
        "reason": reason,
    }


def calibration(y: np.ndarray, p: np.ndarray,
                n_bins: int = 10) -> dict:
    """校准检查：平均预测 vs 实际率 + ECE（分箱加权绝对差）。

    只看 NDCG/AUC 看不见分数尺度失控（Day300：标签没熟
    AUC 只小掉、校准崩一半），所以门禁里校准与排序并列。
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return {"n": 0, "mean_pred": None, "observed_rate": None,
                "ece": None, "brier": None}
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p < hi if b < n_bins - 1 else p <= hi)
        if mask.sum():
            gap = abs(float(p[mask].mean()) - float(y[mask].mean()))
            ece += gap * mask.mean()
            bins.append({"bin": [round(float(lo), 2),
                                 round(float(hi), 2)],
                         "n": int(mask.sum()),
                         "mean_pred": round(float(p[mask].mean()), 4),
                         "observed_rate": round(float(y[mask].mean()),
                                                4)})
    return {
        "n": int(len(y)),
        "mean_pred": round(float(p.mean()), 6),
        "observed_rate": round(float(y.mean()), 6),
        "ece": round(float(ece), 6),
        "brier": round(float(np.mean((p - y) ** 2)), 6),
        "bins": bins,
    }

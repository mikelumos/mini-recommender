"""监控与回滚（切片 8，依据笔记 Day278 / Day304）。

口径（2026-12-27 预记，cocoo 与互评后采纳，非小A选择）：
- 硬门禁词典序：数据完整性 → 服务安全（立即回滚）→ 主指标
  非劣（segment 护栏带样本量下限，样本不足只报警标
  insufficient_sample，不硬拦也不假装过）→ 分数被下游消费
  时的 ECE 天花板。校准收益不能抵主指标跌幅：任一硬门禁
  失败即拦，不做加权总分。
- 漂移 PSI、影子重合率、短窗 CTR 只报警（alarm），不自动
  拦、不自动回滚——它们是"去查"的信号，不是判决。
- 性能回滚预注册：最小曝光、最小效应量、持续窗口数、
  判定点全部事先写死；判定点之前不判（不偷看），到点才判。
- 回滚是原子 bundle 切换：模型 + feature_version +
  policy_version + 门禁配置哈希 + 截距校准一起版本化，
  指针文件临时写 + os.replace 原子替换；切换/回滚后必须
  用探针请求核对响应回显的 serving 版本。
- 报警去重冷却 + 回滚 latch：回滚触发后 latch 住，人工
  复位前不自动再切（防横跳）；同类报警冷却期内只报一次。
- 看板防假绿：比率带分子/分母/时间窗/segment/样本量；
  日志缺失显示 unknown（value=None）绝不显示 0；带最后
  事件时间与新鲜度，过期标 stale。

诚实边界：本项目没有真实流量。run_monitoring.py 的数字来自
合成数据回放（切片 7 同口径）与故障注入模拟；机制在合成
场景成立，不代表真实线上效果。阈值是预注册的工程口径，
不是数学定理（Day278 已标注 PSI 0.1/0.25 为业界经验值）。
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

GATE_CONFIG_VERSION = "gate_config_v1"
ECE_BIN_EDGES = tuple(round(0.1 * i, 2) for i in range(11))  # 预先定死


@dataclass(frozen=True)
class GateConfig:
    """门禁配置：版本化 + 内容哈希，改阈值必须换版本。"""

    version: str = GATE_CONFIG_VERSION
    # 硬门禁
    ndcg_tol: float = 0.002            # 主指标非劣容差（切片 7 预注册沿用）
    segment_ndcg_tol: float = 0.01     # segment 护栏容差
    segment_min_eval_users: int = 30   # 低于此只报警标样本不足
    ece_ceiling: float = 0.05          # 分数被下游消费时的 ECE 天花板
    error_rate_max: float = 0.01       # 服务安全：错误率上限（立即回滚）
    p99_latency_ms_max: float = 200.0  # 服务安全：p99 延迟预算
    max_leakage_rows: int = 0          # 数据完整性：PIT 泄漏行数
    max_missing_propensity_rate: float = 0.0  # 探索位 propensity 缺失率
    # 只报警
    psi_warn: float = 0.1
    psi_alarm: float = 0.25
    shadow_overlap_min: float = 0.5
    ctr_rel_drop_alarm: float = 0.10
    # 性能回滚预注册（判定点前不判）
    perf_min_exposures: int = 20000
    perf_min_rel_ctr_drop: float = 0.10
    perf_sustained_windows: int = 2
    # 报警冷却（秒，模拟时钟同样适用）
    alert_cooldown_seconds: float = 3600.0

    def content_hash(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()[:16]


DEFAULT_GATE = GateConfig()


# ---------------------------------------------------------------- PSI / 校准
def psi(expected: np.ndarray, actual: np.ndarray,
        n_bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index：分箱边用 expected 分位数定死，
    actual 套同一组边。PSI = Σ (a-e)·ln(a/e)。空箱用 eps 平滑。
    只看边际分布（Day304 盲区），所以只报警不判决。"""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    e = e[np.isfinite(e)]
    a = a[np.isfinite(a)]
    if len(e) == 0 or len(a) == 0:
        raise ValueError("psi needs non-empty finite samples")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:  # 常量分布：同值 PSI=0，异值视为大漂移
        return 0.0 if np.allclose(e.mean(), a.mean()) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    e_counts = np.histogram(e, bins=edges)[0].astype(float)
    a_counts = np.histogram(a, bins=edges)[0].astype(float)
    e_frac = np.maximum(e_counts / e_counts.sum(), eps)
    a_frac = np.maximum(a_counts / a_counts.sum(), eps)
    return float(np.sum((a_frac - e_frac) * np.log(a_frac / e_frac)))


def fit_intercept_shift(logits: np.ndarray, y: np.ndarray,
                        iters: int = 100) -> float:
    """只校准截距：找 delta 使 sigmoid(logit+delta) 的平均
    对上实际率（1 维牛顿法解对数似然）。排序完全不变——
    这是它和重训候选的本质区别：修分数尺度，不动名次。"""
    z = np.asarray(logits, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(z) == 0 or len(z) != len(y):
        raise ValueError("logits/y length mismatch or empty")
    delta = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(z + delta)))
        grad = float(np.sum(y - p))
        hess = float(np.sum(p * (1.0 - p)))
        if hess <= 0:
            break
        step = grad / hess
        delta += step
        if abs(step) < 1e-10:
            break
    return float(delta)


def shadow_compare(old_scores: np.ndarray, new_scores: np.ndarray,
                   old_top10: dict[int, list[int]],
                   new_top10: dict[int, list[int]]) -> dict:
    """影子对比（只打分不展示）：分数 PSI + top10 重合率。
    影子输出不进曝光/propensity/回流——隔离靠调用方纪律，
    这里只算数。重合率异常低/PSI 异常高只报警。"""
    users = sorted(set(old_top10) & set(new_top10))
    overlaps = []
    for u in users:
        old_set, new_set = set(old_top10[u][:10]), set(new_top10[u][:10])
        if old_set:
            overlaps.append(len(old_set & new_set) / len(old_set))
    return {
        "n_users": len(users),
        "score_psi_old_to_new": round(psi(old_scores, new_scores), 6),
        "top10_overlap_mean": (round(float(np.mean(overlaps)), 6)
                               if overlaps else None),
        "old_score_mean": round(float(np.mean(old_scores)), 6),
        "new_score_mean": round(float(np.mean(new_scores)), 6),
    }


# ---------------------------------------------------------------- 硬门禁
def _check(name: str, kind: str, status: str, detail: str) -> dict:
    return {"name": name, "kind": kind, "status": status,
            "detail": detail}


def evaluate_gates(metrics: dict,
                   cfg: GateConfig = DEFAULT_GATE) -> dict:
    """词典序硬门禁 + 只报警项。metrics 字段（缺失 = unknown，
    硬门禁 unknown 按失败处理：没数据不许假装过）：
      data: {leakage_rows, missing_propensity_rate}
      service: {error_rate, p99_latency_ms}
      primary: {old_ndcg10, new_ndcg10}
      segments: {name: {old_ndcg10, new_ndcg10, n_eval_users}}
      ece_new: float（分数被下游消费时必填）
      alarms: {feature_psi_max, shadow_overlap, ctr_rel_change}
    判定：service 安全失败 → rollback_immediately；其余硬
    失败 → block_candidate；全过 → pass（报警另列不拦）。
    """
    checks: list[dict] = []

    data = metrics.get("data") or {}
    leak = data.get("leakage_rows")
    miss = data.get("missing_propensity_rate")
    if leak is None or miss is None:
        checks.append(_check("data_integrity", "hard", "fail",
                             "data integrity metrics missing (unknown "
                             "is not pass)"))
    elif leak > cfg.max_leakage_rows or \
            miss > cfg.max_missing_propensity_rate:
        checks.append(_check(
            "data_integrity", "hard", "fail",
            f"leakage_rows={leak} (max {cfg.max_leakage_rows}), "
            f"missing_propensity_rate={miss} "
            f"(max {cfg.max_missing_propensity_rate})"))
    else:
        checks.append(_check("data_integrity", "hard", "pass",
                             f"leakage_rows={leak}, "
                             f"missing_propensity_rate={miss}"))

    svc = metrics.get("service") or {}
    err, p99 = svc.get("error_rate"), svc.get("p99_latency_ms")
    if err is None or p99 is None:
        checks.append(_check("service_safety", "hard", "fail",
                             "service metrics missing (unknown is "
                             "not pass)"))
    elif err > cfg.error_rate_max or p99 > cfg.p99_latency_ms_max:
        checks.append(_check(
            "service_safety", "hard", "fail",
            f"error_rate={err} (max {cfg.error_rate_max}), "
            f"p99_latency_ms={p99} (max {cfg.p99_latency_ms_max})"))
    else:
        checks.append(_check("service_safety", "hard", "pass",
                             f"error_rate={err}, p99_latency_ms={p99}"))

    prim = metrics.get("primary") or {}
    old_n, new_n = prim.get("old_ndcg10"), prim.get("new_ndcg10")
    if old_n is None or new_n is None:
        checks.append(_check("primary_noninferiority", "hard", "fail",
                             "primary metric missing"))
    elif new_n >= old_n - cfg.ndcg_tol:
        checks.append(_check(
            "primary_noninferiority", "hard", "pass",
            f"ndcg@10 new={new_n:.6f} old={old_n:.6f} "
            f"diff={new_n - old_n:+.6f} tol={cfg.ndcg_tol}"))
    else:
        checks.append(_check(
            "primary_noninferiority", "hard", "fail",
            f"ndcg@10 new={new_n:.6f} old={old_n:.6f} "
            f"diff={new_n - old_n:+.6f} beyond tol={cfg.ndcg_tol}; "
            "calibration gains cannot offset this (lexicographic)"))

    for name, seg in sorted((metrics.get("segments") or {}).items()):
        n = seg.get("n_eval_users")
        if n is None or n < cfg.segment_min_eval_users:
            checks.append(_check(
                f"segment:{name}", "alarm", "insufficient_sample",
                f"n_eval_users={n} below floor "
                f"{cfg.segment_min_eval_users}; alarm only, "
                "neither blocks nor certifies"))
        elif seg["new_ndcg10"] >= seg["old_ndcg10"] - cfg.segment_ndcg_tol:
            checks.append(_check(
                f"segment:{name}", "hard", "pass",
                f"n={n} diff={seg['new_ndcg10'] - seg['old_ndcg10']:+.6f}"))
        else:
            checks.append(_check(
                f"segment:{name}", "hard", "fail",
                f"n={n} diff={seg['new_ndcg10'] - seg['old_ndcg10']:+.6f} "
                f"beyond tol={cfg.segment_ndcg_tol}"))

    ece = metrics.get("ece_new")
    if ece is None:
        checks.append(_check("ece_ceiling", "hard", "fail",
                             "ece missing (scores consumed downstream)"))
    elif ece <= cfg.ece_ceiling:
        checks.append(_check("ece_ceiling", "hard", "pass",
                             f"ece={ece:.6f} ceiling={cfg.ece_ceiling}"))
    else:
        checks.append(_check("ece_ceiling", "hard", "fail",
                             f"ece={ece:.6f} above ceiling "
                             f"{cfg.ece_ceiling}"))

    alarms_in = metrics.get("alarms") or {}
    psi_max = alarms_in.get("feature_psi_max")
    if psi_max is not None:
        status = ("alarm" if psi_max >= cfg.psi_warn else "pass")
        checks.append(_check(
            "drift_psi", "alarm", status,
            f"feature_psi_max={psi_max:.6f} warn>={cfg.psi_warn} "
            f"alarm>={cfg.psi_alarm}; drift alarms, never auto-blocks"))
    overlap = alarms_in.get("shadow_overlap")
    if overlap is not None:
        status = "alarm" if overlap < cfg.shadow_overlap_min else "pass"
        checks.append(_check(
            "shadow_overlap", "alarm", status,
            f"top10_overlap={overlap:.6f} min={cfg.shadow_overlap_min}"))
    ctr_change = alarms_in.get("ctr_rel_change")
    if ctr_change is not None:
        status = ("alarm" if ctr_change <= -cfg.ctr_rel_drop_alarm
                  else "pass")
        checks.append(_check(
            "short_window_ctr", "alarm", status,
            f"ctr_rel_change={ctr_change:+.4f}; short-window CTR "
            "alarms only, performance rollback is pre-registered"))

    hard_failed = [c["name"] for c in checks
                   if c["kind"] == "hard" and c["status"] == "fail"]
    if "service_safety" in hard_failed:
        decision = "rollback_immediately"
    elif hard_failed:
        decision = "block_candidate"
    else:
        decision = "pass"
    return {
        "gate_config_version": cfg.version,
        "gate_config_hash": cfg.content_hash(),
        "checks": checks,
        "hard_failed": hard_failed,
        "alarms": [c["name"] for c in checks
                   if c["status"] in ("alarm", "insufficient_sample")],
        "decision": decision,
    }


def performance_rollback(windows: list[dict],
                         decision_point_reached: bool,
                         cfg: GateConfig = DEFAULT_GATE) -> dict:
    """预注册性能回滚：判定点前不判（防偷看放大误报，
    Day278 实测偷看误报 ×4）；到点后要求累计曝光 ≥ 下限、
    且最近 sustained 个窗口每个相对 CTR 跌幅 ≥ 效应量下限。
    windows: [{exposures, ctr_rel_change}, ...] 按时间序。"""
    total_exp = sum(int(w["exposures"]) for w in windows)
    if not decision_point_reached:
        return {"decision": "not_judged_before_decision_point",
                "total_exposures": total_exp,
                "note": "pre-registered: no peeking"}
    if total_exp < cfg.perf_min_exposures:
        return {"decision": "insufficient_exposures",
                "total_exposures": total_exp,
                "min_exposures": cfg.perf_min_exposures}
    recent = windows[-cfg.perf_sustained_windows:]
    sustained = (len(recent) == cfg.perf_sustained_windows and all(
        w["ctr_rel_change"] <= -cfg.perf_min_rel_ctr_drop
        for w in recent))
    return {"decision": "rollback" if sustained else "keep",
            "total_exposures": total_exp,
            "sustained_windows_checked": len(recent),
            "min_rel_ctr_drop": cfg.perf_min_rel_ctr_drop}


# ---------------------------------------------------------------- 报警 / latch
@dataclass
class AlertManager:
    """报警去重冷却 + 回滚 latch（人工复位）。"""

    cooldown_seconds: float = DEFAULT_GATE.alert_cooldown_seconds
    _last_fired: dict = field(default_factory=dict)
    _suppressed: dict = field(default_factory=dict)
    rollback_latched: bool = False
    latch_reason: str | None = None

    def fire(self, alert_key: str, now_seconds: float) -> bool:
        """冷却期内同类报警只报一次，抑制计数留档。"""
        last = self._last_fired.get(alert_key)
        if last is not None and now_seconds - last < self.cooldown_seconds:
            self._suppressed[alert_key] = \
                self._suppressed.get(alert_key, 0) + 1
            return False
        self._last_fired[alert_key] = now_seconds
        return True

    def suppressed_counts(self) -> dict:
        return dict(self._suppressed)

    def trigger_rollback(self, reason: str) -> bool:
        if self.rollback_latched:
            return False
        self.rollback_latched = True
        self.latch_reason = reason
        return True

    def manual_reset(self) -> None:
        """人工复位：查清原因后才许再自动切换，防横跳。"""
        self.rollback_latched = False
        self.latch_reason = None


# ---------------------------------------------------------------- 看板防假绿
def dashboard_ratio(name: str, numerator, denominator, *,
                    window: str, segment: str,
                    last_event_seconds: float | None,
                    now_seconds: float,
                    stale_after_seconds: float = 3600.0) -> dict:
    """比率指标的看板行：分子/分母/窗/segment 全带；
    日志缺失（分子或分母为 None）或分母 0 → value=None、
    status=unknown，绝不显示 0 假装健康；新鲜度过期标 stale。"""
    if numerator is None or denominator is None or denominator == 0:
        value, status = None, "unknown"
    else:
        value, status = round(numerator / denominator, 6), "ok"
    freshness = (None if last_event_seconds is None
                 else round(now_seconds - last_event_seconds, 3))
    if freshness is not None and freshness > stale_after_seconds:
        status = "stale" if status == "ok" else status
    return {
        "name": name, "value": value, "status": status,
        "numerator": numerator, "denominator": denominator,
        "window": window, "segment": segment,
        "sample_size": denominator,
        "last_event_seconds": last_event_seconds,
        "freshness_seconds": freshness,
    }


# ---------------------------------------------------------------- 原子 bundle 注册表
@dataclass
class DeploymentBundle:
    """一次部署的全部版本绑在一起切换，不许只换模型文件。"""

    deployment_version: str
    model_bundle: dict                 # ModelBundle.to_dict()
    feature_version: str
    policy_version: str
    gate_config_version: str
    gate_config_hash: str
    intercept_shift: float = 0.0

    def content_hash(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()[:16]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["content_hash"] = self.content_hash()
        return d


class BundleRegistry:
    """文件注册表：bundle 文件不可变落盘，current 指针
    临时写 + os.replace 原子切换；切换要求 expected_current
    对得上（防并发横跳，Day304 幂等）；回滚切回上一版并
    保留历史（只改指针不删记录）。"""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "bundles").mkdir(parents=True, exist_ok=True)
        self.pointer = self.root / "current.json"

    def _atomic_write_json(self, path: Path, payload: dict) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False,
                                  indent=2), encoding="utf-8")
        os.replace(tmp, path)  # 原子：读者要么看旧版要么看新版

    def register(self, bundle: DeploymentBundle) -> None:
        path = self.root / "bundles" / f"{bundle.deployment_version}.json"
        payload = bundle.to_dict()
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing["content_hash"] != payload["content_hash"]:
                raise ValueError(
                    f"deployment {bundle.deployment_version} already "
                    "registered with different content; versions are "
                    "immutable, bump the version")
            return
        self._atomic_write_json(path, payload)

    def current(self) -> dict | None:
        if not self.pointer.exists():
            return None
        return json.loads(self.pointer.read_text(encoding="utf-8"))

    def switch(self, deployment_version: str,
               expected_current: str | None) -> dict:
        cur = self.current()
        cur_version = cur["deployment_version"] if cur else None
        if cur_version != expected_current:
            raise ValueError(
                f"expected current {expected_current!r}, actual "
                f"{cur_version!r}; refusing to switch blind")
        bundle_path = (self.root / "bundles"
                       / f"{deployment_version}.json")
        if not bundle_path.exists():
            raise ValueError(f"unregistered deployment "
                             f"{deployment_version!r}")
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        history = (cur or {}).get("history", [])
        if cur_version is not None:
            history = history + [cur_version]
        pointer = {
            "deployment_version": deployment_version,
            "model_version": bundle["model_bundle"]["model_version"],
            "feature_version": bundle["feature_version"],
            "policy_version": bundle["policy_version"],
            "gate_config_hash": bundle["gate_config_hash"],
            "content_hash": bundle["content_hash"],
            "history": history,
        }
        self._atomic_write_json(self.pointer, pointer)
        return pointer

    def rollback(self) -> dict:
        cur = self.current()
        if not cur or not cur.get("history"):
            raise ValueError("nothing to roll back to")
        previous = cur["history"][-1]
        return self.switch(previous,
                           expected_current=cur["deployment_version"])

    def verify_serving(self, probe) -> dict:
        """切换/回滚后探针核对：probe() 应返回响应里回显的
        deployment_version；对不上就是切换没真正生效。"""
        cur = self.current()
        echoed = probe()
        return {
            "expected_deployment_version":
                cur["deployment_version"] if cur else None,
            "echoed_deployment_version": echoed,
            "verified": bool(cur) and echoed == cur["deployment_version"],
        }

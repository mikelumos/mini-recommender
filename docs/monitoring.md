# 监控与回滚（切片 8）

依据笔记 Day278（评估上线与监控）与 Day304（自动再训练流水线：
数据闸/离线门禁/影子/自动回滚）。口径为 2026-12-27 预记、
cocoo 与互评后采纳的工程口径，非小A选择；阈值是预注册的
工程线，不是数学定理（PSI 0.1/0.25 为业界经验值，Day278 已标注）。

**诚实边界**：没有真实流量。数字来自合成数据回放（与切片 7
同种子同快照，脚本断言复现 `feedback_snapshot_v1_d322d4fed68e94e4`）
与故障注入模拟。test 天 12–13 切片 4 已打开，只作回归对照，
不是未触碰的冻结 holdout。机制在合成场景成立 ≠ 真实线上效果。

## 一句话

新模型想上线要过四道硬门禁（词典序，不许拿校准好抵排序差）；
漂移/影子/短窗 CTR 只报警不判决；回滚是原子 bundle 切换 +
探针核对 + latch 人工复位；看板缺日志显示 unknown 不显示 0。

## 硬门禁（词典序，`evaluate_gates`）

| 顺序 | 门禁 | 线（gate_config_v1，哈希留档） | 失败动作 |
|---|---|---|---|
| 1 | 数据完整性 | PIT 泄漏行 = 0、探索位 propensity 缺失率 = 0 | 拦候选 |
| 2 | 服务安全 | 错误率 ≤ 1%、p99 延迟 ≤ 200ms | 立即回滚 |
| 3 | 主指标非劣 | NDCG@10 ≥ 旧 − 0.002（切片 7 预注册沿用） | 拦候选 |
| 3b | segment 护栏 | 跌幅 ≤ 0.01 且 n_eval ≥ 30；n 不足只报警标 `insufficient_sample` | 拦 / 只报警 |
| 4 | ECE 天花板 | ECE ≤ 0.05（分数被下游消费时；分箱 0–1 十等分预先定死） | 拦候选 |

- 词典序 = 不做加权总分：校准收益不能抵 NDCG 跌幅。
- 指标缺失（unknown）按失败处理：没数据不许假装过。
  服务指标缺失走 `rollback_immediately`（fail-closed）。
- 只报警项：特征 PSI（warn ≥0.1 / alarm ≥0.25）、影子
  top10 重合率 <0.5、短窗 CTR 相对跌 ≥10%。报警 = 去查，
  不自动拦、不自动回滚（PSI 只看边际分布，Day304 盲区）。

## 截距影子候选（本切片新候选）

切片 7 的 v2 重训候选校准修好了（ECE 0.280→0.006）但排序
变差被拦。本切片换一条更保守的路：**只校准旧模型截距**
（权重冻结，1 维牛顿法在回流主集 2641 行 logreg 曝光上
拟合平移量，test 只评估）。

真实运行（合成回放，test 回归对照，219 评估用户）：

```text
intercept shift delta=-2.2301  bias -2.0728 -> -4.3029
ndcg@10  old=0.1934  intercept=0.1934  v2=0.1885
ECE      old=0.2804  intercept=0.0151  v2=0.0065
top10 与旧模型逐用户完全一致（截距单调，不动名次，脚本断言）
gate: intercept=pass（cold/new_item segment 样本不足报警、
      特征漂移 PSI 报警）; v2=block_candidate
      （primary_noninferiority 失败，ECE 过天花板也抵不了）
```

读法：旧模型分数尺度失控（平均预测远高于实际率）主要是
截距问题，不必重训权重去修——重训顺带把排序学坏了（选择
偏差，Day301）。截距候选是影子候选，**没有自动上线**；
真上线还要灰度，而合成数据量不了灰度效果，如实标注。

## 影子对比

同快照同特征离线打分，影子输出不进曝光/propensity/回流
（隔离纪律；本项目无真实流量，影子是离线模拟）：

```text
old->v2:        score PSI=7.83 top10_overlap=0.981
old->intercept: score PSI=7.89 top10_overlap=1.000
额外打分约 0.8ms/全候选池 17130 行（本机量级，stdout 实测）
```

分数 PSI 巨大主要来自整体平移（均值 0.191→0.026），
名次几乎没动——PSI 看分布不看名次，所以只报警：它提醒
"下游若用分数阈值要跟着调"，不判决排序好坏。

## 漂移 PSI

特征统计更新（train → train+回流）前后，候选池特征 PSI：
`item_ctr_smooth=0.311`、`user_cat_ctr=0.197` 触发报警，
其余 <0.03。这是已知原因的漂移（回流曝光把印象数抬高、
CTR 平滑口径变了），报警的正确处置是查清原因后确认，
不是自动拦——这正是漂移只报警的理由。故障注入
`item_pop_log ×10` 时 PSI=8.25，报警抓得住真事故量级。

## 故障注入矩阵（每个硬门禁配故障 + 健康基线）

```text
healthy_baseline            pass
data_leakage_rows_5         block_candidate
missing_propensity_2pct     block_candidate
error_rate_5pct             rollback_immediately
p99_latency_900ms           rollback_immediately
primary_ndcg_drop_0.01      block_candidate
warm_segment_drop_0.05      block_candidate（n=215）
cold_segment_drop_tiny_n    pass（n=4，只报警标样本不足）
ece_0.20                    block_candidate
drift_psi_fault_only        pass（只报警）
ctr_drop_30pct_short_window pass（只报警）
missing_service_metrics     rollback_immediately（unknown≠pass）
```

## 原子 bundle 回滚

部署单元 = 模型包 + feature_version + policy_version +
门禁配置版本/哈希 + 截距平移，一起版本化；注册表
（`BundleRegistry`）bundle 文件不可变落盘，current 指针
临时写 + `os.replace` 原子替换；切换要求 `expected_current`
对得上（防并发盲切）；回滚只改指针保留历史；切换/回滚后
探针核对响应回显的 deployment_version。

演练真跑：注册 deploy_v1 → 切 deploy_v1_intercept →
探针核对 ✓ → 盲切被拒 ✓ → 回滚 deploy_v1 → 核对 ✓，
history 保留两版。报警去重冷却（同类 1 小时只报一次、
抑制计数留档）与回滚 latch（触发后人工复位前不自动再切）
一并演练通过。

## 预注册性能回滚

线事先写死：累计曝光 ≥20000、相对 CTR 跌幅 ≥10%、
持续 2 个窗口、到判定点才判（判定点前 `not_judged`，
防偷看放大误报，Day278 实测偷看误报 ×4）。
模拟窗口验证：判定点前不判 ✓、持续跌到点回滚 ✓、
单窗口曝光不足不判 ✓。本项目回放只有 3000 曝光，
真实候选的性能回滚**判不了**（insufficient_exposures），
如实标注，不拿小样本硬判。

## 看板防假绿

每行比率带分子/分母/时间窗/segment/样本量/最后事件时间/
新鲜度：CTR 112/3000=0.0373（ok）；日志缺失行
value=None、status=unknown（绝不显示 0）；2 小时没新事件
的 fallback_rate 标 stale。假绿比没看板更危险。

## 运行

```bash
PYTHONPATH=src python3 scripts/run_monitoring.py
PYTHONPATH=src python3 -m unittest discover -s tests   # 86 个
```

产出 `data/processed/monitoring_summary.json` +
`model_bundle_intercept_calibrated.json`；summary 不落易变
延迟数值，同输入重跑 md5 不变（2fd500db… / b405a4a3…）。

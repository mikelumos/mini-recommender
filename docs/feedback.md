# 数据回流与再训练（切片 7）

把切片 5/6 预留的日志字段真正用起来：曝光与点击 join 回来、
标签成熟才训、探针隔离、再训练候选过门禁才有资格进影子。
依据笔记 Day300（回流闭环/标签成熟）、Day301（反馈回路/
选择偏差）、Day304（自动再训练的闸门）。

> 合成数据声明同 README。**点击是回放式模拟**：day10 给
> 300 用户各发一次 top-10，served 物品若在 val 期（天 10–11）
> 被该用户真实点过（合成数据内的点击）记为点击。它不是
> 真实线上流量：位置考试概率未建模（top-10 即曝光假设），
> 相关集带旧曝光策略的选择偏差，回放数字不报成线上收益。
> 隐藏真规律不进特征、不进训练。

## 先修日志契约：v2 → v3（开工前核查的三条）

切片 6 的日志有三个回流硬伤，本切片先修再 join：

1. **Thompson 是每用户固定种子**，theta/后验用完即弃——
   Monte Carlo 算出的 propensity 对应假设策略、不是实际
   served 策略。v3 改逐请求 rng（`rng_seed` 进日志、由
   request_id 派生可复现），每条探索 item 记 Thompson
   `alpha/beta/theta/category_id`。
2. **`feature_as_of` 是字符串**、与墙钟 `event_time` 不可比。
   v3 加数值型 `feature_cutoff_day`（特征只用 day < cutoff）
   与 `event_day`（模拟/业务时钟，与真实 `generated_at`
   分开），服务层与快照层都断言 cutoff ≤ event_day，
   偷看未来直接报错。
3. **回流来源先定死**：回放模拟（见上），holdout 是 test
   天 12–13——切片 4 已打开过，只能作回归对照，
   不称未触碰的冻结 holdout。

v3 新增字段：响应级 `policy_version=serving_policy_v3` /
`rng_seed` / `feature_cutoff_day` / `event_day` /
`experiment_bucket`；item 级 `slot_type`（位置怎么选的）/
`propensity` / `propensity_basis` / `thompson` /
`candidate_count`。

**propensity 口径写死**：该物品被选进这个位置的概率，
position 单独记。确定性利用位记 1 不记 null。暖用户冷物品
探针类目内均匀抽，propensity = 1/候选数是真概率。冷用户
探索位用整套策略 Monte Carlo 重跑 256 次估计频率
（add-1 平滑防 0），不是后验均值冒充；原始值照记，
裁剪只在训练时。代价实测：冷请求延迟从亚毫秒涨到
17–71ms（MC 重跑），300 用户 p99 从 0.585ms 涨到 44.5ms
——生产应预计算/缓存 propensity 或用解析式，这是切片 8
监控要盯的成本，本机数字只说明量级。

无探针对照桶：按 user_id 哈希稳定分桶 5%（本次 13 人），
对照桶不留探针位。只设计进契约，合成数据量不了长期收益，
不报对照结论。

## 回流口径（写死在 feedback.py）

- 标签窗口 [event_day, event_day+2)；窗口外点击不算正例。
- pending：未点击且 cutoff 未越过窗口末端 = 标签没熟，
  不进训练；正例观测到即成熟。
- 去重键 request_id + item_id（曝光/点击都去，留最早）；
  孤儿点击、窗口外点击进审计计数，不静默丢。
- **探针隔离 v1**：`is_exploration` 样本不进主训练集；
  探针点击进新物品统计；探针未点击绝不作普通负样本
  （Day301：探针位不是模型选的，拿它当负例教模型讨厌
  新物品）。特征更新同理：主集全部 + 探针点击行进历史，
  探针未点击不进特征印象。
- 快照留档：`dataset_version`（主集内容哈希）、cutoff、
  纳入规则版本、正负比例（不做负采样）、sample_weight
  策略（v1 全 1，IPS 不启用）。
- IPS 先查后用：权重 1/propensity 裁剪到 20，ESS 与探针
  正例数双门槛（ESS ≥ 100 且正例 ≥ 20）。

## 真实运行（2026-12-27，合成数据回放模拟）

```bash
PYTHONPATH=src python3 scripts/run_feedback.py
```

```
served day10: requests=300 exposures=3000 control_no_probe_users=13 exploration_slots=295
click stream: replay=112 duplicate_injected=12 orphan=5 late=3 total=132
cutoff day11: mature=112 pending=2888（负例没熟，训练被拦）
cutoff day12: duplicate_dropped=12 orphan=5 after_window=3 matched=112
snapshot feedback_snapshot_v1_d322d4fed68e94e4 main=2705 pos=111 rate=0.0410
probe=295 clicks=1（cold_item_probe 287 行 1 点击，exploration_thompson 8 行 0 点击）
ips: ESS_clipped=152.99 ESS_unclipped=14.09 max_weight=258.0
     但探针正例=1 < 20 → ips_ready=False，v1 继续探针隔离
candidate rows=2705 logloss=0.1645 bias -2.0728 -> -3.2607
holdout(test天12-13,回归对照) old NDCG@10=0.1934 candidate=0.1885
gate: ndcg ✗（差 -0.0049，容差 -0.002）ece ✓ new_item_recall ✓
decision=keep_old_bundle（不自动替换）
```

读法（负结果照实写）：

- **门禁真拦了**。候选只用回流主集重训（2705 行、正例率
  4.1%），bias 从 -2.07 掉到 -3.26——回放标签的正例定义
  （top-10 命中 val 相关集）比原始曝光 CTR 稀得多，分数
  尺度被重新校准：top-10 ECE 从 0.280 降到 0.006
  （标签定义不同，只比新旧相对）。但排序 NDCG@10
  0.1885 输旧模型 0.1934，超出预先写死的容差，
  候选被拦、旧模型继续服役。这正是 Day304 的闸门纪律：
  训出来 ≠ 上线，校准变好也不能掩盖排序变差。
- **选择偏差现场**（Day301）：主训练集全是模型自己选进
  top-10 的物品，没有池外负例，热门度权重从 0.84 缩到
  0.10、rr_mf 权重涨到 0.34——在自己制造的数据上重训，
  学到的是曝光策略的影子。这也是探针隔离 + IPS 留档的
  原因：没有随机探索数据，闭环只会越喂越偏。
- 特征更新本身也有代价：旧模型换更新后特征 NDCG@10
  从 0.1985（切片 4 口径）降到 0.1934。回流曝光进特征
  不是免费午餐，监控切片要盯特征漂移。
- 分段：warm 段候选 0.1890 vs 旧 0.1940（n=215）；
  cold 段两者相同 0.1616（n=4，样本太小只报数不下结论）；
  新物品段 Recall@10 两者都 0（n=3，池内排序够不着冷
  物品，探针通道不在池排序评估内——口径局限，标注）。
- 探针一天只换来 1 次点击（item 14）：探索信号积累慢，
  IPS 正例门槛短期过不了，v1 隔离是正确默认。

66 个单元测试全过（新增 13 个：契约 v3、propensity 真概率、
逐请求随机、对照桶、join 去重/孤儿/窗口外/pending、探针
隔离、point-in-time 泄漏拦截、ESS 双门槛、校准）。
`run_feedback.py` 重跑 summary 与候选包 md5 不变。
策略 v3 改了随机方式，切片 6 遮蔽模拟重跑数字小幅变化
（new_user NDCG@10 0.3543 vs 切片 6 的 0.3542，结论不变），
`cold_start_summary.json` 已更新为 v3 口径。

下一步切片 8：监控与回滚——四层看板（数据/特征/模型/
业务）、漂移检测、候选影子对比与一键回滚到旧包。
候选 v2 已落盘 `model_bundle_candidate_v2.json`，
只作影子对照材料，不自动晋升。

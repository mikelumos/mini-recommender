# Mini Recommender（迷你推荐系统）v1.0.0

一个从零搭起、可复现的推荐系统作品集项目：数据流水线 → 召回 → 排序 →
离线评估 → 在线服务 → 冷启动 → 数据回流 → 监控回滚，每天推进一个可交付切片。
v1.0.0 为作品集封版（冻结功能、呈现审计，见
[docs/portfolio.md](docs/portfolio.md) 与 [CHANGELOG.md](CHANGELOG.md)；
许可证 MIT，见 [LICENSE](LICENSE)）。

**5 分钟导读**：先看下面的一条命令复现与带口径结果表，再看诚实边界，
然后按 [docs/portfolio.md](docs/portfolio.md) 的导读路径走评估、回流、
冷启动三处关键决策。

> **数据声明**：本项目使用**合成数据**（synthetic，seed 固定，真规律由生成代码埋入）。
> 所有指标只说明流水线/模型在这类结构下的行为，**不代表任何真实平台效果**。
> 本机没有 sklearn / PyTorch，相关实现用 NumPy/Pandas 手写并在代码里标注，
> 不假装跑过原框架。

## 一条命令复现

```bash
pip install -r requirements.txt   # 精确锁定 numpy==1.26.4 / pandas==2.1.4，Python 3.12.3
python3 scripts/reproduce.py      # 全流水线 9 阶段 + 只读 verify，约 30 秒
PYTHONPATH=src python3 -m unittest discover -s tests   # 99 个测试
python3 scripts/audit_portfolio.py   # 呈现审计：链接/数字/版本/旧数残留
```

复现分两档：**同环境精确复现**——`reproduction_manifest.json` 锁定
11 个产物的 md5，`scripts/verify_reproduction.py` 只读对比（不改写
产物、不自生成期望值），对不上/缺失/多余产物都非零退出；
**异环境统计复现**——5 个关键指标预声明容差带（NDCG ±0.002 等），
浮点/BLAS 差异只许在带内飘。易变字段（本机延迟）只打 stdout、
不落盘，不靠忽略名单掩盖。种子全部列在 manifest 里
（数据 20261221、bootstrap 20261224、冷启动遮蔽 20261226–30）。

## 带口径的结果表（合成数据，test 天 12–13，219 个评估用户）

| 方法 | Recall@10 | NDCG@10 | NDCG 差 vs 逻辑回归（配对 bootstrap 95%CI） | coverage@10 |
|---|---|---|---|---|
| 热门基线 | 0.2651 | 0.1969 | -0.0017 [-0.0040, +0.0001] | 0.0850 |
| RRF 融合 | 0.2624 | 0.1921 | -0.0064 [-0.0144, +0.0010] | 0.1150 |
| 逻辑回归（默认） | 0.2689 | 0.1985 | — | 0.0850 |

口径：相关集 = test 期点过且 train 期没点过的新物品（二值）；
逐用户算再宏平均，无相关物品的 81 人单独计数不算 0 分；
候选池召回上限 0.7014。逻辑回归按打开 test 前预注册的验收线
留作默认，但两条差的 CI 都擦着 0——**点估计过线、统计上没坐实**。

## 诚实边界（边界 → 处理 → 真实数据下会怎样）

- **合成数据** → 生成代码与种子全公开、指标只 claim 方法行为 →
  真实数据分布/偏置完全不同，数字不可迁移，只能迁移流水线与口径。
- **曝光偏置** → 生成时埋入、热门基线因此很强、三路召回单路没打过热门
  如实记录 → 真实日志同样有偏置且更隐蔽，需 IPS/随机流量校正。
- **冷启动自然段为空** → 用受控实体遮蔽模拟并标注，不硬报自然段 →
  真实新用户/新物品量大得多，模拟结论只能当机制验证。
- **回流是回放模拟** → 点击由 val 期真实点击回放、位置考试未建模 →
  真实线上要等标签窗口、处理延迟反馈与多端日志丢失。
- **test 已打开** → 切片 7/8 只作回归对照、不称冻结 holdout →
  真实迭代需滚动时间窗 + 新鲜 holdout，不能反复看同一段。
- **无 sklearn/pytest** → NumPy 手写逻辑回归/ALS、unittest 测试并标注 →
  真实项目用成熟库，但手写版保证了每一步可查。

## 决策与失败记录（负结果不藏）

- 全特征模型 AUC 0.7423 更高、池内 NDCG 却输热门 → 消融去掉类目特征。
- 回流重训候选校准变好（ECE 0.280→0.006）但 NDCG 跌 0.0049 → 门禁拦下，
  旧模型继续服役；只校准截距的影子候选过门禁但未自动上线。
- 冷启动分层短期输纯热门 0.0101、暖用户探针成本 0.0050 → 价签写明，
  买的是学习信号不是第一屏分数。
- 切片 9 复现核查抓到遮蔽模拟未固定 Thompson 种子、数字会飘 →
  固定种子后 both_new 从 0.0337 变 0.0000，如实更正（见 docs/cold_start.md）。

## 指标口径汇总

Recall@K = 前 K 名命中的相关物品 / 该用户相关物品总数；
NDCG@K = 命中按位置折损（1/log2(rank+1)）后除以理想排序；
coverage@K = 全部被服务用户前 K 名出现过的不同物品 / 物品总数；
AUC = 曝光样本上随机正例分数高于随机负例的概率（≠ 池内排序好坏）；
ECE = 十等分箱内预测概率与实际点击率差的加权平均；
PSI = 两分布分箱占比差的对称度量（只报警不拦）。细节见各 docs/。

## 真实数据下一步

接真实日志先做三件事：日志契约 v3 落地（request_id/propensity/
feature_cutoff 已设计）、小比例随机流量给 IPS 留无偏样本、
滚动 holdout 替代已打开的 test。模型侧先上 GBDT 排序与双塔召回
对照本基线，仍用同一套预注册验收线判定，不看结果挑口径。
带触发条件的完整路线图见 [docs/portfolio.md](docs/portfolio.md)。

## 当前进度

| 切片 | 状态 |
|---|---|
| 1. 项目骨架与数据流水线 | ✅ 2026-12-21 |
| 2. 召回（协同过滤 / 矩阵分解） | ✅ 2026-12-22 |
| 3. 排序模型 | ✅ 2026-12-23 |
| 4. 离线评估（指标口径写清） | ✅ 2026-12-24 |
| 5. 在线服务接口 | ✅ 2026-12-25 |
| 6. 冷启动兜底 | ✅ 2026-12-26 |
| 7. 数据回流与再训练 | ✅ 2026-12-27 |
| 8. 监控与回滚 | ✅ 2026-12-28 |
| 9. README 与复现说明 | ✅ 2026-12-29 |
| 10. 作品集收尾 | ✅ 2026-12-30（v1.0.0 封版） |

## 切片 1：数据流水线（已完成）

一条命令跑完整条流水线：合成日志 → 注入污染 → 三步清洗 → 质量检查 →
按时间划分 → 落盘。

```bash
PYTHONPATH=src python3 scripts/run_pipeline.py
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

真实运行输出（2026-12-21，seed=20261221）：

```
clean_base rows=28000 clicks=3819 CTR=0.1364
[raw] rows=30000 clicks=5542 CTR=0.1847
[after_drop_invalid] rows=29700 clicks=5396 CTR=0.1817
[after_drop_bot] rows=28900 clicks=4719 CTR=0.1633
[after_dedup] rows=28000 clicks=3819 CTR=0.1364
quality_checks all_passed=True
[train] rows=20000 CTR=0.1344 days=0-9
[val] rows=4000 CTR=0.1383 days=10-11
[test] rows=4000 CTR=0.1445 days=12-13
```

读法：900 行重复上报（偏向点击行）+ 800 行机器人 + 300 行脏数据把 CTR
从真实的 0.1364 抬到 0.1847；三步清洗（剔非法 → 剔机器人 → 按
`event_id` 去重）逐级拉回，与注入前底表逐行一致。同一 seed 重跑，
6 个产出文件 md5 逐字不变（幂等）。9 个单元测试全部通过。

设计纪律（来自学习笔记 Day276）：

- 一行 = 一次曝光，带 `event_id`（去重主键）、`request_id`（同屏一组）、
  `position`（位置偏置载体）；
- 负样本 = 曝光过但没点击；没曝光过的物品不进样本表（空格 ≠ 负样本）；
- 划分**按时间切**（train 天 0–9 / val 10–11 / test 12–13），绝不随机打乱——
  随机划分会让模型偷看未来，离线指标虚高。

数据细节见 [docs/data.md](docs/data.md)。

## 切片 2：召回层（已完成）

三路召回取并集做候选池：热门基线 + 物品协同过滤（ItemCF，相似度带收缩）
+ 矩阵分解（隐式反馈 ALS 手写 NumPy 版）。只用 train 期（天 0–9）点击，
val 期（天 10–11）新点击评估并选超参，test 期不碰。

```bash
PYTHONPATH=src python3 scripts/run_recall.py
```

真实运行输出（2026-12-22，合成数据）：

```
popularity   Recall@10=0.3111 Recall@20=0.4521 Recall@50=0.6787 coverage@50=0.3200
itemcf       Recall@10=0.3084 Recall@20=0.4565 Recall@50=0.6745 coverage@50=0.6550
mf           Recall@10=0.2995 Recall@20=0.4513 Recall@50=0.6701 coverage@50=0.3250
candidate pool: rows=17130 avg/user=57.1 pool_recall(val)=0.7107 coverage=0.6550
```

读法：三路单路 Recall 都没打过热门——生成数据埋了曝光偏置、每人 train
只有约 8 次点击，个性化信号稀疏，离线高分可能只是复读旧系统曝光偏好。
但三路并集池召回 0.7107 > 最强单路 0.6787（多路冗余补漏），且 ItemCF
覆盖率 0.655 是热门 0.320 的两倍（长尾被捞出来）。候选池落盘
`data/processed/recall_candidates.csv`，排序切片直接吃。细节与口径见
[docs/recall.md](docs/recall.md)。17 个单元测试全过，同 seed 重跑 md5 不变。

## 切片 3：排序模型（已完成）

pointwise 逻辑回归（手写 NumPy 梯度下降）给召回候选池打分。
防泄漏口径：训练样本用 train 期天 7–9 曝光、特征只用天 0–6 历史；
给 val 池子打分时特征换全 train 期（定义不变、窗口更新）；
val 选型，test 不碰。

```bash
PYTHONPATH=src python3 scripts/run_ranking.py
```

真实运行输出（2026-12-23，合成数据，同一候选池同一相关集）：

```
popularity       Recall@10=0.3111 NDCG@10=0.1977 Recall@20=0.4521 NDCG@20=0.2398
rrf_fusion       Recall@10=0.3065 NDCG@10=0.2006 Recall@20=0.4622 NDCG@20=0.2467
logreg_ranking   Recall@10=0.3209 NDCG@10=0.2014 Recall@20=0.4474 NDCG@20=0.2401
```

读法：val 消融选出的模型（热门度 + 物品 CTR + 三路倒数名次，去掉类目
特征）@10 刚过热门/RRF、@20 仍输 RRF，优势在噪声量级，不粉饰。
更重要的一课：全特征模型 val 曝光 AUC 0.7423 更高，池内 NDCG@10
却只有 0.1869 输给热门——**AUC 高 ≠ 池内排序好**，类目特征在
曝光分布上学到的权重搬到候选池里反而帮倒忙。细节见
[docs/ranking.md](docs/ranking.md)。25 个单元测试全过，重跑 md5 不变。

## 切片 4：离线评估（已完成）

用一直没碰的 test 期（天 12–13）验收冻结的系统：候选池、特征、
权重全部只用 train 期，排序变体是切片 3 在 val 上选定的，不重选；
val 只做对账（重算指标与切片 3 记录逐字一致），test 在打分完成后
才读入，不调参。验收线在打开 test 前预注册：主指标 NDCG@10
（宏平均，219 个评估用户）上逻辑回归同时严格高于热门与 RRF，
才留作默认排序。

```bash
PYTHONPATH=src python3 scripts/run_evaluation.py
```

真实运行输出（2026-12-24，合成数据）：

```
popularity       Recall@10=0.2651 NDCG@10=0.1969 Recall@20=0.4471 coverage@10=0.0850
rrf_fusion       Recall@10=0.2624 NDCG@10=0.1921 Recall@20=0.4262 coverage@10=0.1150
logreg_ranking   Recall@10=0.2689 NDCG@10=0.1985 Recall@20=0.4486 coverage@10=0.0850
paired bootstrap: logreg-popularity diff=+0.0017 95%CI=[-0.0001,+0.0040]
                  logreg-rrf        diff=+0.0064 95%CI=[-0.0010,+0.0144]
```

读法：逻辑回归按预注册线留作默认排序，但两条差的 CI 都擦着 0——
点估计过线、统计上没坐实，不吹。val 上 RRF>热门、test 上翻成
RRF<热门，是选型偏差的现场演示；逻辑回归 coverage@10 与热门
同为 0.0850（前 10 名总共只出现 17 种物品），覆盖代价记进
监控护栏。指标口径、判定与局限见 [docs/evaluation.md](docs/evaluation.md)。
35 个单元测试全过，重跑 summary md5 不变。

## 切片 5：在线服务接口（已完成）

先补模型产物包：切片 3 的 summary 没存标准化 mean/std，服务
无法只靠产物打分。`export_model_bundle.py` 按记录选型重训一次
导出完整包（特征名/权重/bias/mean/std/版本），之后服务只加载
打分——全候选池 17130 行只加载 vs 重训分数差 0。接口响应带
request_id/model_version/每条 position/score/召回来源；
未知用户/空池/超时走热门兜底并标明 fallback_reason，不静默
返回空列表。HTTP 层用标准库 http.server（本机无 Web 框架）。

```bash
PYTHONPATH=src python3 scripts/export_model_bundle.py
PYTHONPATH=src python3 scripts/run_serving.py
PYTHONPATH=src python3 scripts/serve.py   # GET /health, /recommend?user_id=0&k=10
```

真实运行输出（2026-12-25，合成数据，本机进程内延迟）：

```
known user 0:      served_by=logreg #1 item=159 score=0.3228
unknown user 9999: served_by=popularity_fallback fallback_reason=unknown_user
300 known users: latency p50=0.381ms p99=0.585ms max=0.924ms fallbacks=0
```

读法：亚毫秒是小候选池+小模型的本机量级，不代表真实服务；
交付的是契约与降级纪律（产物完整、版本可反查、降级标明、
字段够切片 7 回流 join）。细节见 [docs/serving.md](docs/serving.md)。
43 个单元测试全过（含真 HTTP 与只加载打分一致性）。

## 切片 6：冷启动兜底（已完成）

实体状态只用打分前历史判定并分开标：`unseen_entity`（从未出现）/
`seen_no_positive`（有曝光零点击）/ `short_history`（点击 <3）/
`warm`；特征缺失/过期单独标，不混进冷启动。冷用户一屏
热门 6 + 类目层 2 + 探索位 2（Thompson 选类目、含冷物品探针，
预算 20% 写死在配置）；暖用户末位留 1 格新物品探针。
日志契约升 v2（feature_version / generated_at / event_time /
feature_as_of / log_schema_version）。

自然段不可估：train 期 300 用户/200 物品全部出现过，零点击
用户 1 人、零点击物品 13 个，未来期点击几乎为 0。效果用受控
实体遮蔽模拟（分层抽 30 用户+20 物品、遮蔽后热门/召回/特征/
模型 mean-std 全重算、5 种子）：

```bash
PYTHONPATH=src python3 scripts/run_cold_start.py
```

```text
new_user       NDCG@10=0.3580 热门=0.3681 diff=-0.0101（探索学费，短期输热门）
new_item       NDCG@10=0.0180 热门=0.0000 pool_coverage=0.0000（探针是唯一通道）
both_new       NDCG@10=0.0000 热门=0.0000 n_eval=7.0（样本小，固定种子下未命中）
warm_guardrail 探针成本=-0.0050 NDCG@10（相对约 -2.7%，5 种子全负）
```

读法：分层买的是学习信号不是第一屏分数；新物品召回覆盖为零、
探针从不可能变可能；暖用户成本有价签、护栏盯它。细节与口径见
[docs/cold_start.md](docs/cold_start.md)。53 个单元测试全过，
重跑 summary md5 不变。

## 切片 7：数据回流与再训练（已完成）

先修日志契约 v2→v3：Thompson 改逐请求随机并记后验
alpha/beta/theta、每条 item 记 slot_type 与 propensity
（确定性位记 1，暖探针 1/候选数真概率，冷探索位整套策略
Monte Carlo 256 次估计）、数值型 feature_cutoff_day 可与
event_day 比较断言。回流口径：标签窗口 2 天、pending 不训、
request_id+item_id 去重、探针样本隔离不进主训练集（探针
未点击不作负样本）、快照 dataset_version 内容哈希留档、
IPS 先查 ESS+探针正例双门槛。点击是回放式模拟（served
物品在 val 期被真实点过才记点击），不是真实线上流量。

```bash
PYTHONPATH=src python3 scripts/run_feedback.py
```

```text
served day10: 300 请求 3000 曝光 对照桶13人 探索位295
cutoff day11: mature=112 pending=2888（标签没熟，训练被拦）
cutoff day12: 主集2705行 正例111(4.1%) 探针295行 点击1
ips: ESS_clipped=152.99 但探针正例1<20 → 不启用，继续隔离
holdout(test回归对照): old NDCG@10=0.1934 candidate=0.1885
gate: NDCG 差 -0.0049 超容差 → keep_old_bundle，不自动替换
```

读法：候选在回流数据上重训把 bias 从 -2.07 校准到 -3.26
（ECE 0.280→0.006，标签定义不同只比相对），但排序变差
被门禁拦下，旧模型继续服役——训出来 ≠ 上线。主集全是
模型自己选的 top-10，选择偏差让热门度权重 0.84→0.10，
是 Day301 反馈回路的现场。细节见 [docs/feedback.md](docs/feedback.md)。
66 个单元测试全过，重跑 summary md5 不变。

## 切片 8：监控与回滚（已完成）

硬门禁词典序：数据完整性 → 服务安全（失败立即回滚）→
主指标非劣（segment 护栏带样本量下限，cold n=4/new_item
n=3 只报警标样本不足）→ ECE 天花板 0.05；校准收益不能抵
NDCG 跌幅。漂移 PSI、影子重合率、短窗 CTR 只报警。
另做只校准旧模型截距的影子候选（回流主集拟合、test 只
评估）：名次与旧模型逐用户完全一致，分数尺度修回来。
回滚是原子 bundle 切换（模型/feature/policy/门禁哈希一起
版本化）+ 探针核对回显版本 + latch 人工复位；看板缺日志
显示 unknown 不显示 0。

```bash
PYTHONPATH=src python3 scripts/run_monitoring.py
```

```text
intercept delta=-2.2301 bias -2.0728 -> -4.3029（主集2641行拟合）
test回归: NDCG@10 old=0.1934 intercept=0.1934 v2=0.1885
ECE old=0.2804 intercept=0.0151 v2=0.0065
gate: intercept=pass; v2=block_candidate（ECE好也抵不了NDCG跌）
故障注入12项: 健康pass/硬故障拦或回滚/报警项只报警，全部符合预期
回滚演练: 切截距版→探针核对✓→盲切被拒✓→回滚旧版→核对✓
```

读法：旧模型分数失控主要是截距问题，不必重训权重去修
（重训顺带把排序学坏）；特征 PSI 报警（item_ctr_smooth
0.311）是回流更新的已知原因，查清确认而非自动拦。
截距候选只是影子候选、没有自动上线；回放 3000 曝光不够
预注册性能回滚的 20000 下限，判不了就如实说判不了。
细节见 [docs/monitoring.md](docs/monitoring.md)。
86 个单元测试全过，重跑 summary md5 不变。

## 目录

```
src/mini_recommender/   核心代码（config 配置，data 数据流水线，recall 召回，ranking 排序，evaluation 评估，serving 在线服务，cold_start 冷启动，feedback 数据回流，monitoring 监控回滚，reproduction 复现校验，audit 呈现审计）
scripts/                可直接运行的入口脚本
tests/                  标准库 unittest（本机无 pytest）
data/processed/         产出（train/val/test、recall/ranked_candidates.csv + 各 summary.json）
docs/                   数据说明等文档
```

## 环境

Python 3.12 + NumPy 1.26 + Pandas 2.1（见 requirements.txt）。

## 切片 9：README 与复现说明（已完成）

一条命令 `python3 scripts/reproduce.py` 跑完全部 9 阶段并只读
verify 对比 `reproduction_manifest.json`（11 个产物 md5 精确档 +
5 个指标容差带 + 易变字段不落盘）；依赖精确锁定、`.python-version`
与 `.gitattributes`（LF）定死；README 顶部补带口径结果表、诚实
边界、决策与失败记录。干净副本删空产物连跑两次 verify 全过、
md5 幂等。核查中抓到并修复冷启动模拟未固定种子的真 bug
（数字更正见上）。93 个单元测试全过（新增 7 个复现校验测试：
篡改/缺失/多余/易变字段落盘都判失败、verify 只读）。

## 切片 10：作品集收尾（已完成，v1.0.0 封版）

冻结功能，只做呈现、审计与封版标识：
[docs/portfolio.md](docs/portfolio.md) 给 5 分钟导读路径、
ADR-lite 决策记录（每条带推翻条件）、失败复盘专节、
带触发条件的真实数据路线图与面试三问；
`scripts/audit_portfolio.py` 把呈现层一致性变成可运行检查
（内部链接、README 头条数字与产物 JSON 对账、版本号
README/CHANGELOG/包三处一致、测试数、旧数字残留、本地
路径/密钥样式扫描，只读、失败非零退出）。
审计抓到并修复冷启动/回流文档尾部两处过期数字残留。
包版本对齐 1.0.0，新增 MIT 许可证与 CHANGELOG；
99 个单元测试全过（新增 6 个：审计 5 个 + 多余产物
只管输出目录 1 个）。验收：干净副本一条命令复现通过、
无旧数字、导读路径可走、封版标识齐备后停，不再加功能。

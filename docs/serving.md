# 在线服务接口（切片 5）

把切片 3 训好、切片 4 验收留作默认的逻辑回归排序，变成能接
请求的服务。依据笔记 Day277（产物包、request_id、超时降级）。

> 合成数据声明同 README。诚实边界：本机没有真实服务器与流量；
> HTTP 层是 Python 标准库 `http.server`（无 Flask/FastAPI）；
> 特征原料与候选池是离线预计算快照（train 期构建），相当于
> 在线特征存储的替身，切片 7 数据回流时换成可刷新版本；
> 延迟是本机进程内实测，只说明量级。

## 先补模型产物包（开跑前检查发现的缺口）

切片 3 的 `ranking_summary.json` 只存了 weights/bias，没存
标准化用的 mean/std——服务只靠它打不了分（用打分批自己的
mean/std 就是 training-serving skew）。切片 4 靠重训+漂移断言
绕过，在线服务不能靠启动重训冒充加载模型。

`scripts/export_model_bundle.py` 按切片 3 记录的选型
（no_category、l2=0，读记录不重选）确定性重训一次，导出
`data/processed/model_bundle.json`：`model_version`
（`logreg_no_category_v1`）、`feature_names`（顺序与权重绑死）、
`weights`、`bias`、`mean`、`std`、训练窗口、变体与元数据。
与切片 3 记录对账：max|权重差|=3.87e-05（记录四舍五入到 4 位）。
之后服务**只加载产物打分**：全候选池 17130 行上，
只加载打分与重训打分 max|分数差|=0.00e+00（逐字一致，有测试守）。

## 接口契约

进程内：`RecommenderService.recommend(user_id, k=10, request_id=None)`。
HTTP（`scripts/serve.py`，只监听 127.0.0.1）：

- `GET /health` → `{"status": "ok", "model_version": ...}`
- `GET /recommend?user_id=0&k=10` → 下面的响应 JSON
- 参数非法 → 400 + `{"error": ...}`，不抛栈

响应字段（为切片 7 数据回流预留 join 键）：

| 字段 | 含义 |
|---|---|
| `request_id` | 本次请求唯一 ID（调用方可传入，否则生成） |
| `user_id` | 请求用户 |
| `model_version` | 实际打分者版本（降级时为 `popularity_fallback_v1`） |
| `bundle_model_version` | 加载的模型包版本（降级时也能反查） |
| `served_by` | `logreg` 或 `popularity_fallback` |
| `fallback_reason` | `null` / `unknown_user` / `empty_candidate_pool` / `timeout` |
| `latency_ms` | 本次请求进程内耗时 |
| `items[]` | 每条含 `item_id`、`position`（1 起）、`score`、`sources`（召回来源） |

注意 `score` 口径随 `served_by` 变：`logreg` 时是点击概率
（0–1）；热门兜底时是 train 期点过该物品的用户数。回流 join
时必须连 `served_by`/`model_version` 一起看，不能混着比。

## 降级梯队（慢不能演变成挂，降级必须可观测）

1. 正常：候选池 → 模型打分 → top-k（并列按 item_id 升序，可复现）。
2. 未知用户 / 已知用户但候选池为空 → 热门榜兜底
   （排除该用户 train 期点过的），`fallback_reason` 标明原因，
   绝不静默返回空列表。
3. 打分完成但已超延迟预算（默认 200ms）→ 丢弃迟到结果，
   热门榜兜底，`fallback_reason="timeout"`。

冷启动的完整分层已在切片 6 落地（见 docs/cold_start.md）：
未知用户不再走纯热门，而是 `unseen_entity` 分层兜底
（热门 6 + 类目层 2 + 探索位 2）；日志契约升 v2，
响应新增 feature_version / feature_as_of / generated_at /
event_time / log_schema_version / user_state，
每条 item 新增 tier / is_exploration / item_state / score_type。

## 真实运行（2026-12-25，合成数据）

```bash
PYTHONPATH=src python3 scripts/export_model_bundle.py
PYTHONPATH=src python3 scripts/run_serving.py
PYTHONPATH=src python3 scripts/serve.py   # 另开终端 curl
```

```
service ready in 422ms (load bundle + offline feature/pool snapshot, no retraining)
known user 0:        served_by=logreg fallback_reason=None latency_ms=0.649
                     #1 item=159 score=0.3228 sources=itemcf+mf+popularity
unknown user 9999:   served_by=popularity_fallback fallback_reason=unknown_user
                     #1 item=63 score=226.0 (train 期 226/300 用户点过)
empty pool user 1:   fallback_reason=empty_candidate_pool
budget 0ms user 0:   fallback_reason=timeout
300 known users: latency p50=0.381ms p99=0.585ms max=0.924ms fallbacks=0
```

HTTP 冒烟实测：`/health` 200、未知用户 `/recommend` 返回
`fallback_reason=unknown_user` 的 JSON、缺 `user_id` 返回 400。
单元测试 43 个全过（新增 8 个，含真 HTTP 请求与只加载打分一致性）。

读法：进程内打分亚毫秒级，因为候选池只有约 57 个/人、模型是
5 特征逻辑回归——这不说明真实服务延迟（网络、特征查询、并发
排队都没算）。这一切片真正交付的是**契约与降级纪律**：
产物包完整、版本可反查、降级标明原因、曝光字段够回流 join。

## 日志契约 v3（切片 7 更新）

切片 7 把日志契约升到 v3：响应新增 `policy_version` /
`rng_seed` / `feature_cutoff_day`（数值型）/ `event_day` /
`experiment_bucket`，每条 item 新增 `slot_type` /
`propensity` / `propensity_basis` / `thompson` /
`candidate_count`。探索随机改逐请求（切片 6 是每用户固定
种子），propensity 是真实选择概率估计（确定性位记 1）。
代价：冷请求因 Monte Carlo propensity 估计延迟涨到
17–71ms，300 用户 p99 44.5ms（2026-12-27 重跑实测）。
口径与回流用法见 [feedback.md](feedback.md)。

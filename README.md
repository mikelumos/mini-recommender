# Mini Recommender（迷你推荐系统）

一个从零搭起、可复现的推荐系统作品集项目：数据流水线 → 召回 → 排序 →
离线评估 → 在线服务 → 冷启动 → 数据回流 → 监控回滚，每天推进一个可交付切片。

> **数据声明**：本项目使用**合成数据**（synthetic，seed 固定，真规律由生成代码埋入）。
> 所有指标只说明流水线/模型在这类结构下的行为，**不代表任何真实平台效果**。
> 本机没有 sklearn / PyTorch，相关实现用 NumPy/Pandas 手写并在代码里标注，
> 不假装跑过原框架。

## 当前进度

| 切片 | 状态 |
|---|---|
| 1. 项目骨架与数据流水线 | ✅ 2026-12-21 |
| 2. 召回（协同过滤 / 矩阵分解） | ✅ 2026-12-22 |
| 3. 排序模型 | ⏳ 下一步 |
| 4. 离线评估（指标口径写清） | |
| 5. 在线服务接口 | |
| 6. 冷启动兜底 | |
| 7. 数据回流与再训练 | |
| 8. 监控与回滚 | |
| 9. README 与复现说明 | |
| 10. 作品集收尾 | |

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

## 目录

```
src/mini_recommender/   核心代码（config.py 配置，data.py 数据流水线，recall.py 召回层）
scripts/                可直接运行的入口脚本
tests/                  标准库 unittest（本机无 pytest）
data/processed/         产出（train/val/test/users/items、recall_candidates.csv + 各 summary.json）
docs/                   数据说明等文档
```

## 环境

Python 3.12 + NumPy 1.26 + Pandas 2.1（见 requirements.txt）。

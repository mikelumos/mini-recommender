# 排序层说明（切片 3，2026-12-23）

召回决定候选池上限（val 池召回 0.7107），排序决定池子里谁排前面。
本切片用 pointwise 逻辑回归给候选池打分：把「会不会点」当二分类，
手写 NumPy 全批量梯度下降（本机没有 sklearn，不假装跑过原框架）。

## 防泄漏口径（本切片最重要的一条）

- 训练样本 = train 期**天 7–9** 曝光 6000 条（CTR 0.1348），标签 = clicked；
- 特征只用**天 0–6** 历史算——标签期点没点，不会进入自己的特征；
- 给 val 候选池打分时特征换成全 train 期天 0–9：**定义不变、窗口更新**，
  训练和打分共用 `ranking.py` 同一份特征代码（定义漂移就是
  training-serving skew，笔记 Day277 实测 AUC 掉 0.12）；
- val 期天 10–11 做评估和选型（消融 × L2 网格），**test 期天 12–13 不碰**，
  留给离线评估切片做最终验收。val 选出的「最优」别当真理：
  214 个评估用户、人均 1.93 个相关物品，估计噪声不小。

## 特征（8 个，顺序写死在 FEATURE_NAMES）

| 特征 | 一句话 |
|---|---|
| cat_affinity | 用户历史点击里该类目占比（平滑，冷用户=1/8） |
| user_cat_ctr | 用户对该类目的历史点击率（平滑到全局 CTR） |
| item_pop_log | 物品历史点击数 log1p |
| item_ctr_smooth | 物品历史点击率（平滑，曝光少不虚高） |
| user_activity_log | 用户历史点击数 log1p（对同一用户是常数，不影响池内排序） |
| rr_popularity / rr_itemcf / rr_mf | 物品在三路召回的倒数名次 1/rank（全库名次，训练/打分同口径） |

故意不用：`position`（打分时不知道排第几，且带位置偏置）；
「是否点过该物品」（候选池已排除 train 点过的，线上恒为 0，
训练里却不恒为 0，是典型训练/线上不一致）。

## 真实结果（2026-12-23 实跑，合成数据，同一候选池同一相关集）

```
popularity       Recall@10=0.3111 NDCG@10=0.1977 Recall@20=0.4521 NDCG@20=0.2398
itemcf           Recall@10=0.3084 NDCG@10=0.1993 Recall@20=0.4565 NDCG@20=0.2447
mf               Recall@10=0.2995 NDCG@10=0.1940 Recall@20=0.4513 NDCG@20=0.2389
rrf_fusion       Recall@10=0.3065 NDCG@10=0.2006 Recall@20=0.4622 NDCG@20=0.2467
logreg_ranking   Recall@10=0.3209 NDCG@10=0.2014 Recall@20=0.4474 NDCG@20=0.2401
```

选型（val NDCG@10）：`no_category` 变体（item_pop_log + item_ctr_smooth +
三路倒数名次，l2=0）胜出，权重 item_pop_log +0.843 为主、
item_ctr_smooth −0.154、三路名次小正权重。说白了它主要是在
**热门度上做小修正**，@10 刚过热门/RRF，@20 仍输给 RRF（0.4474 < 0.4622）。
不粉饰：这不是「排序模型大胜」，是「勉强站住，优势在噪声量级」，
test 期验收（切片 4）说了算。

## 最重要的一课：AUC 高 ≠ 池内排序好

全 8 特征模型在 val 曝光上 AUC=0.7423、logloss=0.3529，
明显好于选型模型的 0.7053 / 0.3676；但它在候选池里
NDCG@10 只有 0.1869、Recall@10 0.2739，**输给热门基线**。
消融定位到类目特征（cat_affinity + user_cat_ctr）：

1. 训练分布 ≠ 打分分布。训练样本是旧系统曝光过的物品（曝光偏置），
   候选池是三路召回捞出的 top 候选——在曝光样本上「预测点击」
   学到的类目权重，搬到池内 top-10 竞争里反而把高质量物品挤下去；
2. 类目信号太稀疏：每人 train 约 8 次点击，亲和估计噪声大；
   单独用 cat_affinity 排池子 Recall@10 只有 0.1614；
3. pointwise 优化的是逐条 CTR，不是 top-k 名单质量——
   目标不一致，指标就会打架。pairwise/listwise 是后续可试的方向，
   但先把评估口径做扎实（切片 4）再谈换模型。

## 产出

- `data/processed/ranked_candidates.csv`：17130 行候选池带 score 与
  rank_in_pool（大 CSV 不进仓库，固定 seed 可复现）；
- `data/processed/ranking_summary.json`：口径、消融×L2 全表、权重、指标；
- 复现：`PYTHONPATH=src python3 scripts/run_ranking.py`，重跑 md5 不变；
  25 个单元测试全过（排序新增 8 个）。

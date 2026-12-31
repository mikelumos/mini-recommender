# v2 切片 1：真实数据集选型与下载校验

> v1（合成数据）已封版冻结，本文档是 v2 独立线，不改写 v1 任何数字。
> 小A 2026-12-31 决定四线同时做，本线目标：验证 v1 结论在真实分布下是否成立。

## 选型

**MovieLens ml-latest-small**（GroupLens，University of Minnesota）。
选它因为：真实用户评分、公开可下载、规模小（约 1MB）本机可全量跑、
带时间戳可做时间切分、是推荐领域最常用的入门基准之一。

- 来源：https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
- 官方说明：development dataset，2018-09-26 生成，数据期
  1996-03-29 至 2018-09-24；官方提醒它会随时间变化、不适合作为
  共享研究基准（benchmark 集另有 ml-25m 等）——本项目是方法验证，
  用它足够，且把这条边界写明。
- 许可（官方 README Usage License 摘要）：可用于研究目的；
  不得暗示 University of Minnesota / GroupLens 背书；发表须致谢引用；
  可在相同许可下再分发；未经 GroupLens 教师许可不得商用。
  本仓库只记录来源与校验和，原始数据不进仓（见 .gitignore）。

## 下载校验（2026-12-31 实测，脚本真跑）

```bash
# 下载到 v2/data/ 并解压后：
python3 v2/scripts/verify_dataset.py   # 只读统计，写 v2/data/dataset_summary.json
python3 -m unittest discover -s v2/tests
```

| 项 | 实测值 |
|---|---|
| zip 大小 | 978,202 字节 |
| zip sha256 | `696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436` |
| ratings | 100,836（与官方 README 一致 ✓） |
| users | 610（每人至少评 20 部，与官方一致 ✓） |
| movies | 9,742（其中 9,724 部有评分，18 部零评分） |
| tags | 3,683 |
| 评分均值 / 范围 | 3.5016 / 0.5–5.0（半星步进） |
| 时间范围 (UTC) | 1996-03-29T18:36:55 至 2018-09-24T14:27:30 |
| 每用户评分数 | min 20 / 中位 70.5 / max 2,698（长尾明显） |
| 每电影评分数中位 | 3.0 |
| 矩阵密度 | 0.016968（约 1.7%） |
| 缺失值 | ratings/movies/tags 为 0；links 有 8 个空 tmdbId |

字段：ratings(userId, movieId, rating, timestamp) /
movies(movieId, title, genres) / tags(userId, movieId, tag, timestamp) /
links(movieId, imdbId, tmdbId)。类目以 Drama(4361)、Comedy(3756) 最多。

## 与 v1 合成数据的关键差异（诚实边界）

- v1 是曝光-点击日志（有负样本语义）；MovieLens 只有评分，
  **没有曝光、没有未点击**——v2 的「相关集」需另定义（如 rating≥4），
  指标不可与 v1 直接比大小，只能比方法排序与结论方向。
- v1 每用户行为量均匀；真实数据长尾极重（max 2698 vs 中位 70.5），
  热门偏置、冷启动分段都会和 v1 很不一样，这正是要验证的。
- 时间跨度 22 年，时间切分要按分位数/近段取，不能照搬 v1 的天数切法。
- 18 部零评分电影是天然 new_item 样本（v1 自然段为空的问题这里部分缓解）。

## 下一步（切片 2）

清洗与时间切分：定义相关集口径、按时间切 train/val/test 并预注册，
统计各段用户/物品重叠与冷启动规模，再进入召回复跑。

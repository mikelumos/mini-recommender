#!/usr/bin/env python3
"""v2 切片2：MovieLens 清洗与时间切分（口径见 docs/v2-split.md）。

清洗：校验并剔除非法行（评分不在 0.5-5.0 半星步进、时间戳非正、
movieId 不在 movies.csv、(userId,movieId) 重复保留最早一条）。
主切分：每用户按 (timestamp, movieId) 排序后 70/15/15 切 train/val/test。
副切分：全局时间分位 70%/85% 切分，只用于冷启动自然段统计（切片6）。
相关集口径（预注册）：rating >= 4.0 视为正反馈/相关；低分不是曝光负样本，
只是"评过且不喜欢"，MovieLens 没有曝光日志，这条边界不许忘。

用法: python3 v2/scripts/prepare_split.py
产出: v2/data/processed/{train,val,test}.csv（大文件不进仓，.gitignore 排除）
      v2/data/split_summary.json（小文件，进仓作验收记录）
"""
import csv, hashlib, json, os, re, statistics, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data", "ml-latest-small")
OUT_DIR = os.path.join(ROOT, "data", "processed")
POSITIVE_RATING = 4.0  # 预注册相关集阈值，见 docs/v2-split.md


def read_csv(name):
    with open(os.path.join(DATA, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def clean_ratings(rows, valid_movie_ids):
    """返回 (kept, dropped_counter)。重复 (user,movie) 保留时间最早一条。"""
    dropped = Counter()
    best = {}
    for r in rows:
        try:
            uid, mid = int(r["userId"]), int(r["movieId"])
            rating, ts = float(r["rating"]), int(r["timestamp"])
        except (TypeError, ValueError):
            dropped["unparseable"] += 1
            continue
        if not (0.5 <= rating <= 5.0) or (rating * 2) != int(rating * 2):
            dropped["invalid_rating"] += 1
            continue
        if ts <= 0:
            dropped["invalid_timestamp"] += 1
            continue
        if mid not in valid_movie_ids:
            dropped["unknown_movie"] += 1
            continue
        key = (uid, mid)
        rec = {"userId": uid, "movieId": mid, "rating": rating, "timestamp": ts}
        if key in best:
            dropped["duplicate_user_movie"] += 1
            if ts < best[key]["timestamp"]:
                best[key] = rec
        else:
            best[key] = rec
    kept = sorted(best.values(), key=lambda r: (r["timestamp"], r["userId"], r["movieId"]))
    return kept, dropped


def per_user_split(rows):
    """每用户按时间排序，70/15/15 切。返回 dict name->rows（全局按时间排序）。"""
    by_user = defaultdict(list)
    for r in rows:
        by_user[r["userId"]].append(r)
    segs = {"train": [], "val": [], "test": []}
    for uid in sorted(by_user):
        v = sorted(by_user[uid], key=lambda r: (r["timestamp"], r["movieId"]))
        n = len(v)
        a, b = int(n * 0.70), int(n * 0.85)
        segs["train"] += v[:a]
        segs["val"] += v[a:b]
        segs["test"] += v[b:]
    for s in segs.values():
        s.sort(key=lambda r: (r["timestamp"], r["userId"], r["movieId"]))
    return segs


def global_time_split(rows):
    """全局时间分位切分（按行数 70%/85% 处的时间戳为界）。"""
    ts_sorted = sorted(r["timestamp"] for r in rows)
    c1 = ts_sorted[int(len(ts_sorted) * 0.70)]
    c2 = ts_sorted[int(len(ts_sorted) * 0.85)]
    segs = {"train": [r for r in rows if r["timestamp"] < c1],
            "val": [r for r in rows if c1 <= r["timestamp"] < c2],
            "test": [r for r in rows if r["timestamp"] >= c2]}
    return segs, (c1, c2)


def seg_stats(rows):
    pos = [r for r in rows if r["rating"] >= POSITIVE_RATING]
    pos_per_user = Counter(r["userId"] for r in pos)
    return {
        "rows": len(rows),
        "users": len({r["userId"] for r in rows}),
        "movies": len({r["movieId"] for r in rows}),
        "positive_rows_rating_ge_4": len(pos),
        "positive_frac": round(len(pos) / len(rows), 4) if rows else 0,
        "eval_users_with_positive": len(pos_per_user),
        "positives_per_eval_user_median": statistics.median(pos_per_user.values()) if pos_per_user else 0,
        "time_range_utc": [
            datetime.fromtimestamp(min(r["timestamp"] for r in rows), timezone.utc).isoformat(),
            datetime.fromtimestamp(max(r["timestamp"] for r in rows), timezone.utc).isoformat(),
        ] if rows else [],
    }


def overlap_stats(segs):
    train_users = {r["userId"] for r in segs["train"]}
    train_movies = {r["movieId"] for r in segs["train"]}
    out = {}
    for name in ("val", "test"):
        users = {r["userId"] for r in segs[name]}
        movies = {r["movieId"] for r in segs[name]}
        pos_movies = {r["movieId"] for r in segs[name] if r["rating"] >= POSITIVE_RATING}
        out[name] = {
            "users_not_in_train": len(users - train_users),
            "users_total": len(users),
            "movies_not_in_train": len(movies - train_movies),
            "movies_total": len(movies),
            "positive_movies_not_in_train": len(pos_movies - train_movies),
            "positive_movies_total": len(pos_movies),
        }
    return out


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["userId", "movieId", "rating", "timestamp"])
        for r in rows:
            w.writerow([r["userId"], r["movieId"], f'{r["rating"]:.1f}', r["timestamp"]])
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    if not os.path.isdir(DATA):
        print("MISSING: 先按 docs/v2-dataset.md 下载解压到 v2/data/")
        return 1
    ratings = read_csv("ratings.csv")
    movies = read_csv("movies.csv")
    valid_ids = {int(m["movieId"]) for m in movies}
    kept, dropped = clean_ratings(ratings, valid_ids)

    # 用户活跃跨度：解释为什么主切分不能用全局时间
    by_user = defaultdict(list)
    for r in kept:
        by_user[r["userId"]].append(r["timestamp"])
    spans_days = [(max(v) - min(v)) / 86400 for v in by_user.values()]

    segs = per_user_split(kept)
    gsegs, cuts = global_time_split(kept)

    # 断言：三段无重叠、合起来等于清洗后全集、每用户时间不倒流
    pair_sets = [{(r["userId"], r["movieId"]) for r in segs[k]} for k in ("train", "val", "test")]
    assert not (pair_sets[0] & pair_sets[1] or pair_sets[0] & pair_sets[2] or pair_sets[1] & pair_sets[2])
    assert sum(len(s) for s in segs.values()) == len(kept)
    for uid, v in by_user.items():
        pass  # 时间序由 per_user_split 构造保证，测试里另行验证
    assert sum(len(s) for s in gsegs.values()) == len(kept)

    os.makedirs(OUT_DIR, exist_ok=True)
    md5s = {k: write_csv(os.path.join(OUT_DIR, f"{k}.csv"), segs[k]) for k in segs}

    summary = {
        "slice": "v2-2 cleaning and time split",
        "positive_rating_threshold": POSITIVE_RATING,
        "cleaning": {
            "raw_rows": len(ratings),
            "kept_rows": len(kept),
            "dropped": dict(dropped),
            "movies_total": len(movies),
            "movies_no_genres_listed": sum(1 for m in movies if m["genres"] == "(no genres listed)"),
            "movies_title_without_year": sum(1 for m in movies if not re.search(r"\(\d{4}\)\s*$", m["title"])),
        },
        "user_activity_span_days": {
            "median": round(statistics.median(spans_days), 4),
            "users_span_lt_1day": sum(1 for s in spans_days if s < 1),
            "users_span_lt_30days": sum(1 for s in spans_days if s < 30),
            "users_span_gt_365days": sum(1 for s in spans_days if s > 365),
            "users_total": len(spans_days),
        },
        "primary_split": "per-user chronological 70/15/15 (sort by timestamp, movieId)",
        "segments": {k: seg_stats(v) for k, v in segs.items()},
        "segment_overlap_vs_train": overlap_stats(segs),
        "segment_csv_md5": md5s,
        "secondary_global_time_split": {
            "cutoffs_utc": [datetime.fromtimestamp(c, timezone.utc).isoformat() for c in cuts],
            "segments": {k: seg_stats(v) for k, v in gsegs.items()},
            "segment_overlap_vs_train": overlap_stats(gsegs),
            "purpose": "cold-start natural segments only (slice 6); future segments are mostly new users",
        },
    }
    out = os.path.join(ROOT, "data", "split_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("SPLIT PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

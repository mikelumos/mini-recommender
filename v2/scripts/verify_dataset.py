#!/usr/bin/env python3
"""v2 切片1：MovieLens ml-latest-small 下载校验（只读统计，不改数据）。
用法: python3 v2/scripts/verify_dataset.py
输出 v2/data/dataset_summary.json（小文件，进仓作验收记录）并打印。
原始 zip/csv 在 v2/data/ 下，已由 .gitignore 排除，不进仓。"""
import csv, hashlib, json, os, statistics, sys
from collections import Counter
from datetime import datetime, timezone

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data", "ml-latest-small")
ZIP = os.path.join(ROOT, "data", "ml-latest-small.zip")
EXPECTED = {  # 官方 README 声明值（2018-09-26 生成版）
    "ratings": 100836, "tags": 3683, "movies": 9742, "users": 610,
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def read_csv(name):
    with open(os.path.join(DATA, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def main():
    if not os.path.exists(ZIP) or not os.path.isdir(DATA):
        print("MISSING: 先下载 https://files.grouplens.org/datasets/movielens/ml-latest-small.zip 到 v2/data/ 并解压")
        return 1
    ratings = read_csv("ratings.csv"); movies = read_csv("movies.csv")
    tags = read_csv("tags.csv"); links = read_csv("links.csv")
    users = {r["userId"] for r in ratings}
    rated_movies = {r["movieId"] for r in ratings}
    scores = [float(r["rating"]) for r in ratings]
    ts = [int(r["timestamp"]) for r in ratings]
    per_user = Counter(r["userId"] for r in ratings)
    per_movie = Counter(r["movieId"] for r in ratings)
    genres = Counter(g for m in movies for g in m["genres"].split("|"))
    summary = {
        "dataset": "MovieLens ml-latest-small (development dataset, generated 2018-09-26)",
        "source_url": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
        "zip_bytes": os.path.getsize(ZIP),
        "zip_sha256": sha256(ZIP),
        "counts": {"ratings": len(ratings), "tags": len(tags),
                   "movies": len(movies), "links": len(links),
                   "users": len(users), "rated_movies": len(rated_movies)},
        "expected_from_official_readme": EXPECTED,
        "fields": {n: list(read_csv(n)[0].keys()) if read_csv(n) else []
                   for n in ["ratings.csv", "movies.csv", "tags.csv", "links.csv"]},
        "rating_mean": round(statistics.mean(scores), 4),
        "rating_min": min(scores), "rating_max": max(scores),
        "time_range_utc": [datetime.fromtimestamp(min(ts), timezone.utc).isoformat(),
                           datetime.fromtimestamp(max(ts), timezone.utc).isoformat()],
        "ratings_per_user": {"min": min(per_user.values()),
                             "median": statistics.median(per_user.values()),
                             "max": max(per_user.values())},
        "ratings_per_movie_median": statistics.median(per_movie.values()),
        "movies_with_zero_ratings": len(movies) - len(rated_movies),
        "density": round(len(ratings) / (len(users) * len(movies)), 6),
        "top_genres": genres.most_common(5),
        "missing_values": {n: sum(1 for r in read_csv(n) for v in r.values() if v == "")
                           for n in ["ratings.csv", "movies.csv", "tags.csv", "links.csv"]},
    }
    ok = all(summary["counts"][k] == v for k, v in EXPECTED.items())
    summary["counts_match_official_readme"] = ok
    out = os.path.join(ROOT, "data", "dataset_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("VERIFY", "PASSED" if ok else "FAILED: 计数与官方README不一致")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())

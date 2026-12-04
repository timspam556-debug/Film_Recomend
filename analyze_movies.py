import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cut_tree, fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.spatial.distance import pdist


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def cluster_movies(movies, ratings, min_ratings, clusters, rating_weight, distance_threshold):
    scores = defaultdict(list)
    for row in ratings:
        scores[int(row["movieId"])].append(float(row["rating"]))
    prior = float(np.mean([float(row["rating"]) for row in ratings]))
    for movie in movies:
        values = scores[movie["id"]]
        movie["count"] = len(values)
        movie["rating"] = round(float(np.mean(values)), 3) if values else None
        movie["cluster"] = None

    sample = [movie for movie in movies if movie["genres"] and movie["count"] >= min_ratings]
    if len(sample) < (clusters or 2):
        raise ValueError(f"Only {len(sample)} eligible movies for clustering.")

    genres = sorted({genre for movie in sample for genre in movie["genres"]})
    flags = np.array([[genre in movie["genres"] for genre in genres] for movie in sample])
    # Ten prior ratings reduce the influence of noisy means on sparsely rated films.
    adjusted = [
        (sum(scores[movie["id"]]) + 10 * prior) / (movie["count"] + 10)
        for movie in sample
    ]
    distances = pdist(flags, metric="jaccard")
    distances *= 1 - rating_weight
    distances += (rating_weight / 4.5) * pdist(np.array(adjusted)[:, None], metric="cityblock")
    tree = linkage(distances, method="complete")
    if clusters is None:
        labels = fcluster(tree, distance_threshold, criterion="distance")
    else:
        labels = cut_tree(tree, n_clusters=[clusters]).ravel()

    groups = []
    for label in sorted(set(labels), key=lambda label: (-int((labels == label).sum()), label)):
        mask = labels == label
        members = [sample[index] for index in np.flatnonzero(mask)]
        group_id = len(groups) + 1
        for movie in members:
            movie["cluster"] = group_id
        shares = flags[mask].mean(axis=0)
        main_genres = sorted(np.flatnonzero(shares), key=lambda index: -shares[index])[:3]
        groups.append({
            "id": group_id,
            "count": len(members),
            "genreShare": shares.round(3).tolist(),
            "mainGenres": [genres[index] for index in main_genres],
            "rating": round(float(np.mean([movie["rating"] for movie in members])), 2),
        })
    return genres, groups


def build_graph(movies, ratings, min_common, max_neighbors, source_ids=None):
    movie_index = {movie["id"]: index for index, movie in enumerate(movies)}
    sources = range(len(movies)) if source_ids is None else [
        index for movie_id, index in movie_index.items() if movie_id in source_ids
    ]
    if not sources:
        return {}
    users = {user: index for index, user in enumerate(sorted({row["userId"] for row in ratings}))}
    pairs = sorted({
        (users[row["userId"]], movie_index[int(row["movieId"])])
        for row in ratings if float(row["rating"]) >= 4
    })
    user_rows, movie_columns = zip(*pairs) if pairs else ([], [])
    likes = csr_matrix(
        (np.ones(len(pairs), dtype=np.int32), (user_rows, movie_columns)),
        shape=(len(users), len(movies)),
    )
    source_likes = likes if source_ids is None else likes[:, sources]
    overlap = (source_likes.T @ likes).tocsr()
    fans = likes.getnnz(axis=0)
    graph = {}
    for row_index, source in enumerate(sources):
        movie = movies[source]
        start, stop = overlap.indptr[row_index:row_index + 2]
        neighbors = []
        for target, common in zip(overlap.indices[start:stop], overlap.data[start:stop]):
            if target == source or common < min_common:
                continue
            confidence = float(common / fans[source])
            lift = confidence * len(users) / int(fans[target])
            if lift > 1:
                neighbors.append((target, int(common), confidence, lift))
        neighbors.sort(key=lambda edge: (-edge[2], -edge[3], movies[edge[0]]["id"]))
        if neighbors:
            graph[movie["id"]] = [
                {"id": movies[target]["id"], "common": common, "share": round(share, 4), "lift": round(lift, 4)}
                for target, common, share, lift in neighbors[:max_neighbors]
            ]
    return graph


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Build a MovieLens cluster and similarity report.")
    parser.add_argument("--data", type=Path, default=root.parent / "ml-latest-small")
    parser.add_argument("--output", type=Path, default=root / "report.html")
    resolution = parser.add_mutually_exclusive_group()
    resolution.add_argument("--clusters", type=int, help="Override the distance cut with a fixed cluster count.")
    resolution.add_argument("--distance-threshold", type=float, default=0.47,
                            help="Maximum within-cluster distance with complete linkage (default: 0.47).")
    parser.add_argument("--min-ratings", type=int, default=5)
    parser.add_argument("--rating-weight", type=float, default=0.15)
    parser.add_argument("--min-common", type=int, default=5)
    parser.add_argument("--neighbors", type=int, default=10)
    args = parser.parse_args()
    if min(args.min_ratings, args.min_common, args.neighbors) < 1 or (args.clusters is not None and args.clusters < 2):
        parser.error("Thresholds must be positive and at least two clusters are required.")
    if not 0 < args.distance_threshold <= 1:
        parser.error("--distance-threshold must be greater than 0 and at most 1.")
    if not 0 <= args.rating_weight <= 1:
        parser.error("--rating-weight must be between 0 and 1.")

    try:
        movies = [
            {"id": int(row["movieId"]), "title": row["title"],
             "genres": [genre for genre in row["genres"].split("|") if genre != "(no genres listed)"]}
            for row in read_csv(args.data / "movies.csv")
        ]
        ratings = read_csv(args.data / "ratings.csv")
        if not ratings:
            raise ValueError("ratings.csv is empty.")
        genres, groups = cluster_movies(
            movies, ratings, args.min_ratings, args.clusters, args.rating_weight, args.distance_threshold
        )
        graph = build_graph(movies, ratings, args.min_common, args.neighbors)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")

    payload = json.dumps({
        "movies": movies, "genres": genres, "groups": groups, "graph": graph,
        "minRatings": args.min_ratings, "ratingWeight": args.rating_weight,
        "minCommon": args.min_common,
        "distanceThreshold": args.distance_threshold if args.clusters is None else None,
    }, ensure_ascii=False, separators=(",", ":" )).replace("<", "\\u003c")
    template = (root / "report_template.html").read_text(encoding="utf-8")
    args.output.write_text(template.replace("__MOVIELENS_DATA__", payload, 1), encoding="utf-8")
    print(f"{sum(group['count'] for group in groups):,}/{len(movies):,} clustered in {len(groups)} groups.")
    print(f"{len(graph):,} films with outgoing edges, {sum(map(len, graph.values())):,} edges.")
    print(args.output.resolve())


if __name__ == "__main__":
    main()

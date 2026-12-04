import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from random import Random

from analyze_movies import build_graph, read_csv
from similar_movies import load_movies


def temporal_split(rows, cutoff, held_out):
    train = []
    histories = defaultdict(list)
    future = defaultdict(set)
    for row in rows:
        user = row["userId"]
        timestamp = int(row["timestamp"])
        if user not in held_out:
            if timestamp < cutoff:
                train.append(row)
            continue
        movie_id = int(row["movieId"])
        rating = float(row["rating"])
        if timestamp < cutoff:
            histories[user].append((timestamp, movie_id, rating))
        elif rating >= 4:
            future[user].add(movie_id)
    return train, histories, future


def ranked_ids(scores, popularity, seen, limit):
    candidates = (movie_id for movie_id in popularity if movie_id not in seen)
    return sorted(candidates, key=lambda movie_id: (
        -scores.get(movie_id, 0), -popularity[movie_id], movie_id
    ))[:limit]


def genre_scores(movies, candidates, liked):
    scores = {}
    for movie_id in candidates:
        genres = movies[movie_id].genres
        scores[movie_id] = sum(
            len(genres & source) / len(genres | source) for source in liked
        )
    return scores


def score_fold(movies, train, histories, future, limit):
    popularity = Counter(int(row["movieId"]) for row in train)
    if not popularity:
        raise ValueError("No training ratings before the cutoff.")
    graph = build_graph(
        [{"id": movie_id} for movie_id in sorted(popularity)], train,
        min_common=5, max_neighbors=10,
    )
    hits = Counter({"Popularity": 0, "Genres": 0, "Co-like graph": 0})
    evaluated = graph_profile_count = 0
    for user, history in sorted(histories.items()):
        targets = future[user] & popularity.keys()
        if len(history) < 5 or not targets:
            continue
        profile = sorted(history)[:5]
        seen = {movie_id for _, movie_id, _ in profile}
        liked = [movie_id for _, movie_id, rating in profile if rating >= 4]
        liked_genres = [movies[movie_id].genres for movie_id in liked if movies[movie_id].genres]
        graph_scores = defaultdict(float)
        for movie_id in liked:
            for edge in graph.get(movie_id, []):
                if edge["id"] not in seen:
                    graph_scores[edge["id"]] += edge["share"]
        graph_profile_count += bool(graph_scores)
        methods = {
            "Popularity": {},
            "Genres": genre_scores(movies, popularity, liked_genres),
            "Co-like graph": graph_scores,
        }
        for method, scores in methods.items():
            hits[method] += bool(targets.intersection(ranked_ids(scores, popularity, seen, limit)))
        evaluated += 1
    return evaluated, graph_profile_count, hits


def evaluate(movies, rows, limit):
    timestamps = sorted(int(row["timestamp"]) for row in rows)
    if not timestamps:
        raise ValueError("ratings.csv is empty.")
    cutoff = timestamps[len(timestamps) * 4 // 5]
    users = sorted({row["userId"] for row in rows})
    if len(users) < 4:
        raise ValueError("At least four users are required for four-fold evaluation.")
    Random(42).shuffle(users)
    hits = Counter()
    evaluated = graph_profiles = 0
    for fold in range(4):
        train, histories, future = temporal_split(rows, cutoff, set(users[fold::4]))
        fold_size, fold_graph_profiles, fold_hits = score_fold(movies, train, histories, future, limit)
        evaluated += fold_size
        graph_profiles += fold_graph_profiles
        hits.update(fold_hits)
    if not evaluated:
        raise ValueError("No eligible test users. Need five pre-cutoff ratings and a later positive in the training catalog.")
    return cutoff, len(users), evaluated, graph_profiles, hits


def main():
    parser = argparse.ArgumentParser(description="Compare three MovieLens recommenders on later ratings.")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "ml-latest-small")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive.")
    try:
        cutoff, users, evaluated, graph_profiles, hits = evaluate(
            load_movies(args.data / "movies.csv"), read_csv(args.data / "ratings.csv"), args.top
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Cutoff (UTC): {datetime.fromtimestamp(cutoff, timezone.utc):%Y-%m-%d %H:%M:%S}")
    print(f"Four user folds; total users: {users}; eligible users evaluated: {evaluated}")
    print(f"Evaluated profiles with graph candidates: {graph_profiles}/{evaluated}")
    for name, count in hits.items():
        print(f"{name:<15} Hit@{args.top}: {count / evaluated:.1%} ({count}/{evaluated})")


if __name__ == "__main__":
    main()

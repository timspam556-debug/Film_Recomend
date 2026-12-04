import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from random import Random

from analyze_movies import build_graph, read_csv
from similar_movies import load_movies


def temporal_split(rows, cutoff, end, held_out):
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
        elif timestamp < end and rating >= 4:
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
    evaluated = set()
    graph_profiles = 0
    graph_cohort_hits = Counter()
    for user, history in sorted(histories.items()):
        if len(history) < 5:
            continue
        profile = sorted(history)[:5]
        seen = {movie_id for _, movie_id, _ in profile}
        targets = (future[user] & popularity.keys()) - seen
        if not targets:
            continue
        liked = [movie_id for _, movie_id, rating in profile if rating >= 4]
        liked_genres = [movies[movie_id].genres for movie_id in liked if movies[movie_id].genres]
        graph_scores = defaultdict(float)
        for movie_id in liked:
            for edge in graph.get(movie_id, []):
                if edge["id"] not in seen:
                    graph_scores[edge["id"]] += edge["share"]
        graph_profiles += bool(graph_scores)
        methods = {
            "Popularity": {},
            "Genres": genre_scores(movies, popularity, liked_genres),
            "Co-like graph": graph_scores,
        }
        for method, scores in methods.items():
            hit = bool(targets.intersection(ranked_ids(scores, popularity, seen, limit)))
            hits[method] += hit
            if graph_scores:
                graph_cohort_hits[method] += hit
        evaluated.add(user)
    return evaluated, graph_profiles, hits, graph_cohort_hits


def evaluate(movies, rows, limit):
    timestamps = sorted(int(row["timestamp"]) for row in rows)
    if not timestamps:
        raise ValueError("ratings.csv is empty.")
    boundaries = sorted({
        timestamps[len(timestamps) * quintile // 5] for quintile in range(1, 5)
    } | {timestamps[-1] + 1})
    users = sorted({row["userId"] for row in rows})
    if len(users) < 4:
        raise ValueError("At least four users are required for four-fold evaluation.")
    Random(42).shuffle(users)
    folds = [set(users[fold::4]) for fold in range(4)]
    unique_users = set()
    windows = []
    for cutoff, end in zip(boundaries, boundaries[1:]):
        evaluated = graph_profiles = 0
        hits = Counter()
        cohort_hits = Counter()
        for held_out in folds:
            train, histories, future = temporal_split(rows, cutoff, end, held_out)
            fold_users, fold_graph_profiles, fold_hits, fold_cohort_hits = score_fold(
                movies, train, histories, future, limit
            )
            unique_users.update(fold_users)
            evaluated += len(fold_users)
            graph_profiles += fold_graph_profiles
            hits.update(fold_hits)
            cohort_hits.update(fold_cohort_hits)
        windows.append((cutoff, end, evaluated, graph_profiles, hits, cohort_hits))
    if not unique_users:
        raise ValueError("No eligible test users. Need five pre-cutoff ratings and a later positive in the training catalog.")
    return windows, len(unique_users)


def date_utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%d")


def main():
    parser = argparse.ArgumentParser(description="Compare three MovieLens recommenders on later ratings.")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "ml-latest-small")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive.")
    try:
        windows, unique_users = evaluate(
            load_movies(args.data / "movies.csv"), read_csv(args.data / "ratings.csv"), args.top
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    total_hits = Counter()
    total_cohort_hits = Counter()
    total = graph_total = 0
    for start, end, evaluated, graph_profiles, hits, cohort_hits in windows:
        print(f"{date_utc(start)} to {date_utc(end)} (end exclusive, UTC): "
              f"{evaluated} profiles, {graph_profiles} with graph candidates; "
              + ", ".join(f"{name} {count}/{evaluated}" for name, count in hits.items()))
        total += evaluated
        graph_total += graph_profiles
        total_hits.update(hits)
        total_cohort_hits.update(cohort_hits)
    print(f"Total: {total} user-window profiles from {unique_users} distinct users.")
    for name, count in total_hits.items():
        cohort = f"{total_cohort_hits[name] / graph_total:.1%} ({total_cohort_hits[name]}/{graph_total})" if graph_total else "n/a"
        print(f"{name:<15} Hit@{args.top}: {count / total:.1%} ({count}/{total}); graph cohort: {cohort}")


if __name__ == "__main__":
    main()

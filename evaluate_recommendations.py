import argparse
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from random import Random

from analyze_movies import build_graph, read_csv
from similar_movies import load_movies


DAY = 86400
HORIZON_DAYS = 30
WINDOW_COUNT = 12


@dataclass(frozen=True)
class PairedCase:
    cutoff: int
    title: str
    popularity_rank: int
    graph_rank: int
    favorites: tuple[str, ...]
    links: tuple[str, ...]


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
        elif timestamp < end:
            targets = future[user]
            if rating >= 4:
                targets.add(movie_id)
    return train, histories, future


def ranked_ids(scores, popularity, seen):
    candidates = (movie_id for movie_id in popularity if movie_id not in seen)
    return sorted(candidates, key=lambda movie_id: (
        -scores.get(movie_id, 0), -popularity[movie_id], movie_id
    ))


def genre_scores(movies, candidates, liked):
    scores = {}
    for movie_id in candidates:
        genres = movies[movie_id].genres
        scores[movie_id] = sum(
            len(genres & source) / len(genres | source) for source in liked
        )
    return scores


def score_fold(movies, train, histories, future, limit, cutoff):
    profiles = {user: sorted(histories[user])[:5] for user in future if len(histories.get(user, ())) >= 5}
    hits = Counter({"Popularity": 0, "Genres": 0, "Co-like graph": 0})
    graph_cohort_hits = hits.copy()
    outcomes = Counter()
    examples = {}
    if not profiles:
        return set(), 0, hits, graph_cohort_hits, outcomes, examples
    popularity = Counter(int(row["movieId"]) for row in train)
    if not popularity:
        raise ValueError("No training ratings before the cutoff.")
    graph = build_graph(
        [{"id": movie_id} for movie_id in sorted(popularity)], train,
        min_common=5, max_neighbors=10,
        source_ids={movie_id for profile in profiles.values() for _, movie_id, rating in profile if rating >= 4},
    )
    graph_profiles = 0
    for user, profile in sorted(profiles.items()):
        seen = {movie_id for _, movie_id, _ in profile}
        targets = future[user] - seen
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
        rankings = {name: ranked_ids(scores, popularity, seen) for name, scores in methods.items()}
        found = {}
        for method, ranking in rankings.items():
            hit = bool(targets.intersection(ranking[:limit]))
            found[method] = hit
            hits[method] += hit
            if graph_scores:
                graph_cohort_hits[method] += hit
        paired = (found["Popularity"], found["Co-like graph"])
        outcomes[paired] += 1
        if paired[0] != paired[1] and paired not in examples:
            winner = "Popularity" if paired[0] else "Co-like graph"
            target = next(movie_id for movie_id in rankings[winner][:limit] if movie_id in targets)
            links = tuple(
                f'{movies[source].title} (share={edge["share"]:.1%}, lift={edge["lift"]:.2f})'
                for source in liked for edge in graph.get(source, []) if edge["id"] == target
            )
            examples[paired] = PairedCase(
                cutoff, movies[target].title,
                rankings["Popularity"].index(target) + 1,
                rankings["Co-like graph"].index(target) + 1,
                tuple(movies[movie_id].title for movie_id in liked), links,
            )
    return set(profiles), graph_profiles, hits, graph_cohort_hits, outcomes, examples


def evaluation_windows(timestamps):
    end = (max(timestamps) // DAY + 1) * DAY
    first = min(timestamps)
    span = HORIZON_DAYS * DAY
    return [
        (end - index * span, end - (index - 1) * span)
        for index in range(WINDOW_COUNT, 0, -1) if end - index * span > first
    ]


def evaluate(movies, rows, limit):
    timestamps = sorted(int(row["timestamp"]) for row in rows)
    if not timestamps:
        raise ValueError("ratings.csv is empty.")
    users = sorted({row["userId"] for row in rows})
    if len(users) < 4:
        raise ValueError("At least four users are required for four-fold evaluation.")
    Random(42).shuffle(users)
    folds = [set(users[fold::4]) for fold in range(4)]
    unique_users = set()
    windows = []
    outcomes = Counter()
    examples = {}
    for cutoff, end in evaluation_windows(timestamps):
        evaluated = graph_profiles = 0
        hits = Counter()
        cohort_hits = Counter()
        for held_out in folds:
            train, histories, future = temporal_split(rows, cutoff, end, held_out)
            fold_users, fold_graph_profiles, fold_hits, fold_cohort_hits, fold_outcomes, fold_examples = score_fold(
                movies, train, histories, future, limit, cutoff
            )
            unique_users.update(fold_users)
            evaluated += len(fold_users)
            graph_profiles += fold_graph_profiles
            hits.update(fold_hits)
            cohort_hits.update(fold_cohort_hits)
            outcomes.update(fold_outcomes)
            for case, example in fold_examples.items():
                examples.setdefault(case, example)
        windows.append((cutoff, end, evaluated, graph_profiles, hits, cohort_hits))
    if not unique_users:
        raise ValueError("No eligible test users. Need five pre-cutoff ratings and activity within a test window.")
    return windows, len(unique_users), outcomes, examples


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
        windows, unique_users, outcomes, examples = evaluate(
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
    print("Paired outcomes:")
    for outcome, label in [
        ((True, True), "Both hit"), ((False, True), "Graph only"),
        ((True, False), "Popularity only"), ((False, False), "Neither hit"),
    ]:
        print(f"  {label}: {outcomes[outcome]}")
        if outcome in examples:
            case = examples[outcome]
            print(f"    {date_utc(case.cutoff)}: {case.title}; "
                  f"popularity rank {case.popularity_rank}, graph rank {case.graph_rank}")
            print(f"    Liked: {'; '.join(case.favorites) or 'none'}")
            print(f"    Graph links to the target: {'; '.join(case.links) or 'none'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    main()

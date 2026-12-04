import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Movie:
    id: int
    title: str
    genres: frozenset[str]


@dataclass(frozen=True)
class Neighbor:
    movie: Movie
    shared_genres: tuple[str, ...]
    rating_gap: float
    distance: float


def load_movies(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"movieId", "title", "genres"} <= set(rows.fieldnames or ()):
            raise ValueError(f"{path.name}: нужны столбцы movieId, title и genres.")
        return {
            int(row["movieId"]): Movie(
                int(row["movieId"]),
                row["title"],
                frozenset(genre for genre in row["genres"].split("|")
                          if genre and genre != "(no genres listed)"),
            )
            for row in rows
        }


def load_average_ratings(path):
    totals = defaultdict(float)
    counts = defaultdict(int)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"movieId", "rating"} <= set(rows.fieldnames or ()):
            raise ValueError(f"{path.name}: нужны столбцы movieId и rating.")
        for row in rows:
            movie_id = int(row["movieId"])
            rating = float(row["rating"])
            if not 0.5 <= rating <= 5:
                raise ValueError(f"{path.name}, строка {rows.line_num}: оценка должна быть от 0.5 до 5.")
            totals[movie_id] += rating
            counts[movie_id] += 1
    return {movie_id: total / counts[movie_id] for movie_id, total in totals.items()}


def find_neighbors(movies, averages, movie_id, top, rating_weight):
    if movie_id not in movies:
        raise ValueError(f"Фильм с movieId={movie_id} не найден.")
    source = movies[movie_id]
    if movie_id not in averages or not source.genres:
        raise ValueError(f"Для фильма с movieId={movie_id} нужны оценки и известные жанры.")

    neighbors = []
    for candidate in movies.values():
        if candidate.id == movie_id or candidate.id not in averages or not candidate.genres:
            continue
        common = source.genres & candidate.genres
        genre_distance = 1 - len(common) / len(source.genres | candidate.genres)
        rating_gap = abs(averages[movie_id] - averages[candidate.id])
        distance = (1 - rating_weight) * genre_distance + rating_weight * (rating_gap / 4.5)
        neighbors.append(Neighbor(candidate, tuple(sorted(common)), rating_gap, distance))
    neighbors.sort(key=lambda neighbor: (neighbor.distance, neighbor.movie.id))
    return neighbors[:top]


def print_results(source, average, neighbors):
    print(f"Исходный фильм: {source.title} (ID {source.id}), средняя оценка {average:.2f}")
    if not neighbors:
        print("Подходящих фильмов нет.")
        return
    rows = [("ID", "Название", "Общие жанры", "Разница оценок", "Расстояние")]
    rows.extend(
        (str(item.movie.id), item.movie.title, ", ".join(item.shared_genres) or "—",
         f"{item.rating_gap:.2f}", f"{item.distance:.3f}")
        for item in neighbors
    )
    widths = [max(map(len, column)) for column in zip(*rows)]
    print()
    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Поиск похожих фильмов в MovieLens.")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "ml-latest-small")
    parser.add_argument("--movie-id", type=int, required=True)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--rating-weight", type=float, default=0.15)
    args = parser.parse_args(argv)
    if args.top < 1:
        parser.error("--top должен быть положительным целым.")
    if not 0 <= args.rating_weight <= 1:
        parser.error("--rating-weight должен быть числом от 0 до 1.")

    try:
        movies = load_movies(args.data / "movies.csv")
        averages = load_average_ratings(args.data / "ratings.csv")
        neighbors = find_neighbors(movies, averages, args.movie_id, args.top, args.rating_weight)
    except (OSError, ValueError, TypeError, csv.Error) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    print_results(movies[args.movie_id], averages[args.movie_id], neighbors)
    return 0


if __name__ == "__main__":
    sys.exit(main())

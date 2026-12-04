import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from similar_movies import find_neighbors, load_average_ratings, load_movies, main


class SimilarMoviesTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name)
        (self.data / "movies.csv").write_text(
            "movieId,title,genres\n"
            "1,Film A,Action|Sci-Fi\n"
            "2,Film B,Action|Sci-Fi|Thriller\n"
            "3,Film C,Action|Sci-Fi\n"
            "4,Film D,Drama\n"
            "5,Film E,Action\n"
            "6,Film F,(no genres listed)\n",
            encoding="utf-8",
        )
        (self.data / "ratings.csv").write_text(
            "userId,movieId,rating,timestamp\n"
            "10,1,5,100\n11,1,4,101\n10,2,4,102\n"
            "11,3,4.5,103\n10,4,3.5,104\n10,6,5,105\n",
            encoding="utf-8",
        )
        self.movies = load_movies(self.data / "movies.csv")
        self.averages = load_average_ratings(self.data / "ratings.csv")

    def test_ranking_and_missing_candidates(self):
        neighbors = find_neighbors(self.movies, self.averages, 1, 10, 0.15)
        self.assertEqual([item.movie.id for item in neighbors], [3, 2, 4])
        self.assertEqual([f"{item.distance:.3f}" for item in neighbors], ["0.000", "0.300", "0.883"])
        self.assertEqual(neighbors[0].shared_genres, ("Action", "Sci-Fi"))
        self.assertEqual(neighbors[-1].shared_genres, ())

    def test_weight_endpoints_and_ties(self):
        self.averages.update({2: 4.5, 3: 3.5, 4: 4.5})
        genre_only = find_neighbors(self.movies, self.averages, 1, 1, 0)
        rating_only = find_neighbors(self.movies, self.averages, 1, 2, 1)
        self.assertEqual([item.movie.id for item in genre_only], [3])
        self.assertEqual([item.movie.id for item in rating_only], [2, 4])

    def test_successful_cli(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["--data", str(self.data), "--movie-id", "1"]), 0)
        self.assertIn("средняя оценка 4.50", output.getvalue())
        self.assertIn("0.300", output.getvalue())

    def test_cli_errors(self):
        for movie_id, message in [(999, "не найден"), (5, "нужны оценки"), (6, "жанры")]:
            with self.subTest(movie_id=movie_id):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    self.assertEqual(main(["--data", str(self.data), "--movie-id", str(movie_id)]), 1)
                self.assertIn(message, stderr.getvalue())

    def test_cli_rejects_bad_options(self):
        for option, value in [("--top", "0"), ("--rating-weight", "-1"), ("--rating-weight", "nan")]:
            with self.subTest(option=option, value=value):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                    main(["--movie-id", "1", option, value])
                self.assertEqual(result.exception.code, 2)


if __name__ == "__main__":
    unittest.main()

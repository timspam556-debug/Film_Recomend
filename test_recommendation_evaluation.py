import unittest

from analyze_movies import build_graph
from evaluate_recommendations import DAY, HORIZON_DAYS, WINDOW_COUNT, evaluation_windows, score_fold, temporal_split
from similar_movies import Movie


def rating(user, movie, timestamp, stars=5):
    return {"userId": str(user), "movieId": str(movie), "timestamp": str(timestamp), "rating": str(stars)}


class RecommendationEvaluationTest(unittest.TestCase):
    def test_training_excludes_future_and_entire_heldout_user_history(self):
        train_past = rating(1, 10, 9)
        rows = [
            train_past, rating(1, 11, 10), rating(1, 12, 14),
            rating(2, 20, 9), rating(2, 21, 10), rating(2, 22, 14, 3.5),
            rating(2, 23, 15), rating(2, 24, 16), rating(3, 25, 12, 3.5),
        ]
        train, histories, future = temporal_split(rows, cutoff=10, end=15, held_out={"2", "3"})
        self.assertEqual(train, [train_past])
        self.assertEqual(dict(histories), {"2": [(9, 20, 5.0)]})
        self.assertEqual(dict(future), {"2": {21}, "3": set()})

    def test_windows_have_fixed_horizon_and_do_not_overlap(self):
        windows = evaluation_windows([0, 400 * DAY + 12])
        self.assertEqual(len(windows), WINDOW_COUNT)
        self.assertEqual(windows[-1][1], 401 * DAY)
        self.assertTrue(all(end - start == HORIZON_DAYS * DAY for start, end in windows))
        self.assertEqual([end for _, end in windows[:-1]], [start for start, _ in windows[1:]])

    def test_paired_results_keep_active_users_without_known_positives(self):
        movies = {1: Movie(1, "Known", frozenset({"Drama"}))}
        train = [rating(user, 1, 0) for user in (1, 2, 3, 4)]
        histories = {user: [(0, movie, 3.0) for movie in range(2, 7)] for user in ("5", "6", "7")}
        future = {"5": set(), "6": {1}, "7": {9}}
        users, graph_profiles, hits, _, outcomes, _ = score_fold(movies, train, histories, future, 10, 1)
        self.assertEqual(users, {"5", "6", "7"})
        self.assertEqual(graph_profiles, 0)
        self.assertEqual(hits, {"Popularity": 1, "Genres": 1, "Co-like graph": 1})
        self.assertEqual(outcomes, {(True, True): 1, (False, False): 2})

    def test_graph_support_lift_and_direction(self):
        movies = [{"id": movie_id} for movie_id in (1, 2, 3)]
        rows = [rating(user, 1, 0) for user in (1, 2)]
        rows += [rating(user, 2, 0) for user in (1, 2, 3)]
        rows += [rating(user, 3, 0, 3.5) for user in (1, 2, 3, 4)]
        graph = build_graph(movies, rows, min_common=2, max_neighbors=10)
        self.assertEqual(graph[1], [{"id": 2, "common": 2, "share": 1.0, "lift": 1.3333}])
        self.assertEqual(graph[2], [{"id": 1, "common": 2, "share": 0.6667, "lift": 1.3333}])
        self.assertNotIn(3, graph)
        self.assertEqual(build_graph(movies, rows, min_common=3, max_neighbors=10), {})
        self.assertEqual(
            build_graph(movies, rows, min_common=2, max_neighbors=10, source_ids={2, 99}),
            {2: graph[2]},
        )

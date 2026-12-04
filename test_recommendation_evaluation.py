import unittest

from analyze_movies import build_graph
from evaluate_recommendations import temporal_split


def rating(user, movie, timestamp, stars=5):
    return {"userId": str(user), "movieId": str(movie), "timestamp": str(timestamp), "rating": str(stars)}


class RecommendationEvaluationTest(unittest.TestCase):
    def test_training_excludes_future_and_entire_heldout_user_history(self):
        train_past = rating(1, 10, 9)
        rows = [
            train_past, rating(1, 11, 10), rating(1, 12, 14),
            rating(2, 20, 9), rating(2, 21, 10), rating(2, 22, 14, 3.5),
            rating(2, 23, 15), rating(2, 24, 16),
        ]
        train, histories, future = temporal_split(rows, cutoff=10, end=15, held_out={"2"})
        self.assertEqual(train, [train_past])
        self.assertEqual(dict(histories), {"2": [(9, 20, 5.0)]})
        self.assertEqual(dict(future), {"2": {21}})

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

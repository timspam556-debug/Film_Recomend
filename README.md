# Film Recommend

An exploratory MovieLens catalogue analysis and recommendation project. It finds related films using genres and average ratings, clusters the catalogue, and builds a graph of movies liked by the same viewers.

![Co-preference graph for Toy Story](graph-demo.png)

## Quick start

Download [MovieLens Small](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip) and extract the `ml-latest-small` directory alongside the project directory. From the project root in PowerShell:

```powershell
python -m pip install -r requirements.txt
python analyze_movies.py
Start-Process .\report.html
```

Use `--data "path/to/dataset"` for a different location; see `python analyze_movies.py --help`.

- Complete-linkage clustering combines genre Jaccard distance and smoothed average-rating differences. The default maximum within-cluster distance is 0.47; adjust `--distance-threshold` to change cluster granularity. Movies need genres and at least five ratings by default.
- Positive graph ratings are at least four stars. An edge requires five common fans and lift greater than one; neighbors rank by the fraction of fans of the source film who liked the neighbor.
- The exploratory report uses all ratings. Recommendation evaluation must reconstruct graphs and clusters using training-period data.

## Similar movies

```powershell
python similar_movies.py --movie-id 1 --top 3
python -m unittest -v test_similar_movies
```

The standard-library script accepts `--data`, `--rating-weight` (0–1, default 0.15) and `--top` (default 10). Lower distance means higher similarity.

With the default weight, Toy Story (1995) returns Monsters, Inc. and Toy Story 2 first. With zero rating weight, Antz comes first: all three share the same genres, and ties are broken by ID rather than mean-rating differences.

Searching and sorting the full catalogue takes O(N log N) time and O(N) memory for a bounded genre vocabulary. Mean ratings can be unstable for movies with few votes and obscure differences between viewers.

## Temporal recommendation evaluation

```powershell
python evaluate_recommendations.py
```

Twelve non-overlapping 30-day windows run from September 30, 2017 to September 25, 2018 (end exclusive, UTC). Popularity, candidate catalogue and graph are rebuilt from ratings before each window. Four-fold user splits exclude evaluation users' ratings from training; models see their first five pre-window ratings.

**Hit@10** is the fraction of profiles with at least one movie rated four stars or higher in the next 30 days among the top ten recommendations. Eligible users have five pre-window ratings and at least one rating during the window. Profiles without positive ratings, or with positives only outside the candidate catalogue, count as misses. Ties and missing personalized candidates fall back to popularity.

| Method | All profiles | Profiles with graph candidates |
|---|---:|---:|
| Popularity | 6.5% (8/123) | 7.0% (8/115) |
| Genre similarity | 5.7% (7/123) | 6.1% (7/115) |
| Co-preference graph | 7.3% (9/123) | 7.8% (9/115) |

| Paired outcome | Profiles |
|---|---:|
| Both hit | 6 |
| Graph only | 3 |
| Popularity only | 2 |
| Both miss | 112 |

Examples:

- Graph win, window beginning December 29, 2017: Monty Python and the Holy Grail rose from 70th to 2nd, supported by connections to The Emperor's New Groove (66.7% shared positive preference, lift 4.19) and Chicken Run (56.5%, lift 3.55).
- Popularity win, window beginning September 30, 2017: Schindler's List ranked 10th by popularity and 28th using the graph. None of the liked profile films produced a retained edge to it; personalized candidates displaced it.

The 123 profiles represent only 34 unique users, who may recur across windows. The observed one-hit gain does not establish robust superiority. Popularity remains the baseline; the graph is a candidate for further evaluation.

## Tests

`python -m unittest discover -v` runs small-data tests including temporal boundaries and graph edge calculations. GitHub Actions runs the same command on pushes and pull requests.

## Data and license

Source code: [MIT](LICENSE). MovieLens Small is provided by GroupLens Research. The [MovieLens data terms](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html#usage-license) apply to the data and derived screenshot; CSV files and the generated full report are excluded from Git.

Reference: F. Maxwell Harper and Joseph A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS (2015). [Paper](https://doi.org/10.1145/2827872).

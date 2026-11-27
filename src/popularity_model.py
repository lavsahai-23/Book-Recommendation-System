"""Model 1: popularity baseline using a Bayesian weighted rating."""
import numpy as np
import pandas as pd

from src.scoring import RatingMatrix, BatchScores, MIN_RATING, MAX_RATING


class PopularityModel:
    """Recommends the same top books to everyone, ranked by a Bayesian weighted rating.

    WR = v / (v + m) * R  +  m / (v + m) * C
      v = number of ratings of the book      R = the book's own average rating
      m = prior strength (ratings needed before we trust the book's own average)
      C = average rating over ALL training ratings
    """

    def __init__(self, min_votes: int = 10):
        self.min_votes = min_votes
        self.global_mean = None
        self.book_stats = None

    def fit(self, train: pd.DataFrame) -> "PopularityModel":
        """Learn from TRAIN data only (never the test set)."""
        self.global_mean = train["Book-Rating"].mean()
        stats = train.groupby("ISBN")["Book-Rating"].agg(rating_count="size", avg_rating="mean")
        v, R, m, C = stats["rating_count"], stats["avg_rating"], self.min_votes, self.global_mean
        stats["weighted_rating"] = v / (v + m) * R + m / (v + m) * C
        self.book_stats = stats.sort_values("weighted_rating", ascending=False)

        # shared interface used by the evaluation code
        matrix = RatingMatrix(train)
        self.users, self.items, self.seen = matrix.users, matrix.items, matrix.B
        self.item_scores = self.book_stats["weighted_rating"].reindex(self.items).to_numpy(np.float32)
        self._seen_sets = train.groupby("User-ID")["ISBN"].apply(set).to_dict()
        return self

    def score_batch(self, user_ids) -> BatchScores:
        """Every user gets the same scores: the weighted rating of each book."""
        rows = self.users.get_indexer(user_ids)
        scores = np.tile(self.item_scores, (len(rows), 1))
        return BatchScores(rows=rows, rank=scores, pred=np.clip(scores, MIN_RATING, MAX_RATING))

    def recommend(self, user_id=None, n: int = 10, exclude_seen: bool = True) -> list:
        """Top-n ISBNs. If the user is known, skip books they already rated."""
        if self.book_stats is None:
            raise RuntimeError("Call fit() before recommend().")
        ranked = self.book_stats.index
        if exclude_seen and user_id in self._seen_sets:
            already = self._seen_sets[user_id]
            ranked = [isbn for isbn in ranked if isbn not in already]
        return list(ranked[:n])

    def predict_rating(self, isbn: str) -> float:
        """Shrunk average of the book (global mean for unknown books)."""
        if isbn in self.book_stats.index:
            return float(self.book_stats.loc[isbn, "weighted_rating"])
        return float(self.global_mean)

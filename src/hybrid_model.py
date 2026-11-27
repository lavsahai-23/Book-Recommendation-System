"""Model 5: weighted hybrid of item-based collaborative filtering and content-based filtering.

    hybrid_score = w * CF_score / max(CF_score)  +  (1 - w) * CB_score / max(CB_score)

Each model's scores live on a different scale, so each user's scores are divided by that user's
largest score (range 0..1) before they are mixed. Predicted ratings are mixed the same way
(if only one model has an opinion about a book, that model's prediction is used).
"""
import numpy as np

from src.scoring import BatchScores


def _row_max_normalise(scores: np.ndarray) -> np.ndarray:
    row_max = scores.max(axis=1, keepdims=True)
    return scores / np.maximum(row_max, 1e-9)


class HybridModel:
    def __init__(self, collaborative, content, weight_cf: float = 0.5):
        if not 0.0 <= weight_cf <= 1.0:
            raise ValueError("weight_cf must be between 0 and 1.")
        if not (collaborative.items.equals(content.items) and collaborative.users.equals(content.users)):
            raise ValueError("Both models must be trained on the same train table.")
        self.cf, self.cb, self.weight_cf = collaborative, content, weight_cf
        self.users, self.items, self.seen = collaborative.users, collaborative.items, collaborative.seen

    def score_batch(self, user_ids) -> BatchScores:
        a, b = self.cf.score_batch(user_ids), self.cb.score_batch(user_ids)
        w = self.weight_cf
        rank = w * _row_max_normalise(a.rank) + (1 - w) * _row_max_normalise(b.rank)

        pred = np.where(np.isnan(a.pred), b.pred, np.where(np.isnan(b.pred), a.pred, w * a.pred + (1 - w) * b.pred))
        return BatchScores(rows=a.rows, rank=rank.astype(np.float32), pred=pred.astype(np.float32))


def similar_books_hybrid(collaborative, content, isbn: str, n: int = 10, weight_cf: float = 0.5):
    """Books similar to `isbn`: weighted mix of item-based CF similarity and TF-IDF similarity.

    Returns (column indices into `content.items`, hybrid scores). Both similarities are divided by
    their own maximum so they live on the same 0..1 scale before mixing.
    """
    idx = content.items.get_loc(isbn)
    cb = (content.X @ content.X[idx].T).toarray().ravel().astype(np.float64)
    cf = collaborative.S[idx].toarray().ravel().astype(np.float64)
    score = weight_cf * cf / max(cf.max(), 1e-9) + (1 - weight_cf) * cb / max(cb.max(), 1e-9)
    score[idx] = -1.0                                   # the book itself is not a recommendation
    top = np.argsort(-score)[:n]
    return top, score[top]

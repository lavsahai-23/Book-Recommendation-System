"""Shared building blocks used by every model.

Every model exposes the same interface so that evaluation code is identical for all of them:
    model.users, model.items       pandas Index objects (row / column order of the matrices)
    model.seen                     sparse 0/1 matrix of TRAIN interactions (users x items)
    model.score_batch(user_ids)    -> BatchScores(rows, rank, pred)
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import sparse

MIN_RATING, MAX_RATING = 1.0, 10.0


class RatingMatrix:
    """Sparse user x item matrix built from the TRAIN table only."""

    def __init__(self, train: pd.DataFrame):
        self.users = pd.Index(train["User-ID"].unique())
        self.items = pd.Index(train["ISBN"].unique())
        rows = self.users.get_indexer(train["User-ID"])
        cols = self.items.get_indexer(train["ISBN"])
        shape = (len(self.users), len(self.items))
        self.R = sparse.csr_matrix((train["Book-Rating"].to_numpy(np.float32), (rows, cols)), shape=shape)
        self.B = self.R.copy()
        self.B.data[:] = 1.0          # binary "has rated" matrix


@dataclass
class BatchScores:
    rows: np.ndarray    # row index of each requested user inside the model's matrices
    rank: np.ndarray    # (batch x items) score used for ranking, higher = better
    pred: np.ndarray    # (batch x items) predicted rating, NaN where the model has no information


def to_dense(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        return matrix.toarray().astype(np.float32)
    return np.asarray(matrix, dtype=np.float32)


def make_batch_scores(rows, num, den) -> BatchScores:
    """rank = num (sum of similarity * rating); pred = num / den (similarity-weighted average rating)."""
    num_dense, den_dense = to_dense(num), to_dense(den)
    informed = den_dense > 1e-9
    pred = np.full(num_dense.shape, np.nan, dtype=np.float32)
    pred[informed] = num_dense[informed] / den_dense[informed]
    return BatchScores(rows=rows, rank=num_dense, pred=np.clip(pred, MIN_RATING, MAX_RATING))

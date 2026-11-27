"""Models 2 and 3: user-based and item-based collaborative filtering (cosine similarity, top-k neighbours).

Neither model builds a full dense similarity matrix:
  * User-based: similarities are computed for a batch of users at a time; only the k best neighbours are kept.
  * Item-based: similarities are computed for a chunk of items at a time; only the k best neighbours per item are kept.
Scores for a user:
  num = sum(similarity * rating)      -> used for ranking
  den = sum(similarity)               -> predicted rating = num / den (similarity-weighted average)
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from src.scoring import RatingMatrix, make_batch_scores, BatchScores


def keep_top_k_per_row(dense: np.ndarray, k: int) -> sparse.csr_matrix:
    """Keep the k largest positive values in every row of a dense block; return them as a sparse matrix."""
    n_rows, n_cols = dense.shape
    k = min(k, n_cols)
    top = np.argpartition(-dense, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(dense, top, axis=1)
    keep = vals > 0
    rows = np.repeat(np.arange(n_rows), k).reshape(n_rows, k)[keep]
    return sparse.csr_matrix((vals[keep], (rows, top[keep])), shape=(n_rows, n_cols))


class UserBasedCF:
    """Recommend what the most similar users (cosine similarity of rating vectors) liked."""

    def __init__(self, k: int = 50):
        self.k = k

    def fit(self, train: pd.DataFrame) -> "UserBasedCF":
        self.m = RatingMatrix(train)
        self.users, self.items, self.seen = self.m.users, self.m.items, self.m.B
        self.R_norm = normalize(self.m.R, norm="l2", axis=1)        # every user vector has length 1
        return self

    def score_batch(self, user_ids) -> BatchScores:
        rows = self.users.get_indexer(user_ids)
        sims = (self.R_norm[rows] @ self.R_norm.T).toarray()         # cosine similarity to all users
        sims[np.arange(len(rows)), rows] = 0.0                       # a user is not their own neighbour
        W = keep_top_k_per_row(sims, self.k)                         # keep only the k nearest neighbours
        return make_batch_scores(rows, W @ self.m.R, W @ self.m.B)


class ItemBasedCF:
    """Recommend books similar (cosine similarity of their rater vectors) to books the user already rated."""

    def __init__(self, k: int = 50, chunk_size: int = 1000):
        self.k, self.chunk_size = k, chunk_size

    def fit(self, train: pd.DataFrame) -> "ItemBasedCF":
        self.m = RatingMatrix(train)
        self.users, self.items, self.seen = self.m.users, self.m.items, self.m.B
        item_vecs = normalize(self.m.R.T.tocsr(), norm="l2", axis=1)  # items x users, unit length
        blocks = []
        for start in range(0, item_vecs.shape[0], self.chunk_size):
            chunk = item_vecs[start:start + self.chunk_size]
            sims = (chunk @ item_vecs.T).toarray()
            sims[np.arange(sims.shape[0]), np.arange(start, start + sims.shape[0])] = 0.0   # no self-similarity
            blocks.append(keep_top_k_per_row(sims, self.k))
        self.S = sparse.vstack(blocks).tocsr()                        # item x item, k neighbours per item
        return self

    def score_batch(self, user_ids) -> BatchScores:
        rows = self.users.get_indexer(user_ids)
        return make_batch_scores(rows, self.m.R[rows] @ self.S, self.m.B[rows] @ self.S)

    def similar_books(self, isbn: str, n: int = 10) -> pd.DataFrame:
        """The n books whose raters overlap most (cosine) with the raters of `isbn`."""
        if isbn not in self.items:
            raise KeyError(f"ISBN {isbn} is not in the collaborative model.")
        row = self.S[self.items.get_loc(isbn)].toarray().ravel()
        top = np.argsort(-row)[:n]
        top = top[row[top] > 0]
        return pd.DataFrame({"ISBN": self.items[top], "similarity": row[top]})

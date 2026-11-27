"""Model 4: content-based filtering with TF-IDF text vectors and cosine similarity.

Every book becomes a TF-IDF vector built from its title, author and publisher.
A user's taste profile is the rating-weighted sum of the vectors of the books they rated (TRAIN only).
A book's score is the cosine similarity between the user profile and the book vector.
"""
import re
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from src.scoring import make_batch_scores, BatchScores


def clean_text(text: str) -> str:
    """Lower-case and replace everything that is not a letter or digit with a space."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def build_book_text(books: pd.DataFrame) -> pd.Series:
    """One text string per book: title + author + publisher."""
    combined = books["Book-Title"].fillna("") + " " + books["Book-Author"].fillna("") + " " + books["Publisher"].fillna("")
    return combined.map(clean_text)


class ContentBasedModel:
    def __init__(self, min_df: int = 2):
        self.min_df = min_df

    def fit(self, train: pd.DataFrame, books: pd.DataFrame) -> "ContentBasedModel":
        self.users = pd.Index(train["User-ID"].unique())
        self.items = pd.Index(train["ISBN"].unique())
        catalog = books.drop_duplicates("ISBN").set_index("ISBN").reindex(self.items)
        self.catalog = catalog
        text = build_book_text(catalog.reset_index())
        self.vectorizer = TfidfVectorizer(stop_words="english", min_df=self.min_df, sublinear_tf=True)
        self.X = self.vectorizer.fit_transform(text).astype(np.float32).tocsr()   # items x words, unit length
        rows = self.users.get_indexer(train["User-ID"])
        cols = self.items.get_indexer(train["ISBN"])
        shape = (len(self.users), len(self.items))
        self.R = sparse.csr_matrix((train["Book-Rating"].to_numpy(np.float32), (rows, cols)), shape=shape)
        self.B = self.R.copy()
        self.B.data[:] = 1.0
        self.seen = self.B
        return self

    def score_batch(self, user_ids) -> BatchScores:
        """num = sum(sim * rating), den = sum(sim) over the books the user rated (sim = TF-IDF cosine)."""
        rows = self.users.get_indexer(user_ids)
        profile = self.R[rows] @ self.X                    # (batch x words) rating-weighted profile
        profile_b = self.B[rows] @ self.X
        return make_batch_scores(rows, profile @ self.X.T, profile_b @ self.X.T)

    def similar_books(self, isbn: str, n: int = 10) -> pd.DataFrame:
        """Books whose text is most similar to the given book."""
        if isbn not in self.items:
            raise KeyError(f"ISBN {isbn} is not in the content model.")
        sims = (self.X @ self.X[self.items.get_loc(isbn)].T).toarray().ravel()
        sims[self.items.get_loc(isbn)] = -1
        top = np.argsort(-sims)[:n]
        out = self.catalog.iloc[top][["Book-Title", "Book-Author", "Year-Of-Publication"]].copy()
        out["similarity"] = sims[top]
        return out

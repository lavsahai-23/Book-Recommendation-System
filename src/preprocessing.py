import pandas as pd
import numpy as np

ISBN_PATTERN = r"\d{9}[\dX]"     # 9 digits + a digit or 'X'
MIN_YEAR, MAX_YEAR = 1900, 2006  # dataset was collected around 2004
MIN_AGE, MAX_AGE = 5, 100


def clean_isbn(series: pd.Series) -> pd.Series:
    """Remove stray spaces/tabs and make letters uppercase."""
    return series.str.strip().str.upper()


def fix_shifted_book_rows(books: pd.DataFrame) -> pd.DataFrame:
    """Repair the rows where an escaped quote (\\";) shifted every column left."""
    books = books.copy()
    shifted = pd.to_numeric(books["Year-Of-Publication"], errors="coerce").isna()
    for idx in books.index[shifted]:
        row = books.loc[idx]
        if '\\";' not in row["Book-Title"]:
            continue
        title, author = row["Book-Title"].split('\\";', 1)
        books.loc[idx, "Book-Title"] = title.strip()
        books.loc[idx, "Book-Author"] = author.strip('" ')
        books.loc[idx, "Year-Of-Publication"] = row["Book-Author"]   # year was in the author column
        books.loc[idx, "Publisher"] = row["Year-Of-Publication"]     # publisher was in the year column
    return books


def clean_books(books: pd.DataFrame) -> pd.DataFrame:
    books = fix_shifted_book_rows(books)
    books["ISBN"] = clean_isbn(books["ISBN"])
    books["is_valid_isbn"] = books["ISBN"].str.fullmatch(ISBN_PATTERN)
    books = books[books["is_valid_isbn"]].drop(columns="is_valid_isbn")
    books = books.drop_duplicates(subset="ISBN")

    year = pd.to_numeric(books["Year-Of-Publication"], errors="coerce")
    books["Year-Of-Publication"] = year.where(year.between(MIN_YEAR, MAX_YEAR))  # bad year -> NaN

    books["Book-Author"] = books["Book-Author"].fillna("Unknown")
    books["Publisher"] = books["Publisher"].fillna("Unknown")
    books = books.drop(columns=["Image-URL-S", "Image-URL-L"])  # keep medium image only
    return books.reset_index(drop=True)


def clean_users(users: pd.DataFrame) -> pd.DataFrame:
    users = users.copy()
    users["Age"] = users["Age"].where(users["Age"].between(MIN_AGE, MAX_AGE))  # bad age -> NaN
    return users


def clean_ratings(ratings: pd.DataFrame, books: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    ratings = ratings.copy()
    ratings["ISBN"] = clean_isbn(ratings["ISBN"])
    ratings = ratings.drop_duplicates(subset=["User-ID", "ISBN"])
    ratings = ratings[ratings["ISBN"].isin(books["ISBN"])]
    ratings = ratings[ratings["User-ID"].isin(users["User-ID"])]
    ratings["is_explicit"] = ratings["Book-Rating"] > 0
    return ratings.reset_index(drop=True)


def filter_active(explicit: pd.DataFrame, min_user: int = 5, min_book: int = 5) -> pd.DataFrame:
    """Repeatedly drop users/books with too few ratings until both thresholds hold."""
    df = explicit
    while True:
        user_n = df.groupby("User-ID")["ISBN"].transform("size")
        book_n = df.groupby("ISBN")["User-ID"].transform("size")
        keep = (user_n >= min_user) & (book_n >= min_book)
        if keep.all():
            return df.reset_index(drop=True)
        df = df[keep]


def user_wise_split(explicit: pd.DataFrame, test_fraction: float = 0.2, seed: int = 42):
    """Hold out a fraction of EACH user's explicit ratings as the test set.

    Every user keeps at least 1 rating in test and at least 1 in train (needs >= 2 ratings).
    Test rows whose book never appears in train are removed (a model cannot know them).
    """
    shuffled = explicit.sample(frac=1.0, random_state=seed)            # reproducible shuffle
    position = shuffled.groupby("User-ID").cumcount()                  # 0,1,2,... within each user
    n_ratings = shuffled.groupby("User-ID")["ISBN"].transform("size")
    n_test = np.maximum(1, np.round(n_ratings * test_fraction)).astype(int)
    is_test = position < n_test

    train = shuffled[~is_test].sort_index()
    test = shuffled[is_test].sort_index()
    n_before = len(test)
    test = test[test["ISBN"].isin(train["ISBN"])]                      # drop unseen books
    return train.reset_index(drop=True), test.reset_index(drop=True), n_before - len(test)

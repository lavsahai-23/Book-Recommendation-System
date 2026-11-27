"""Load the raw CSV files (the originals are never modified) and the processed split."""
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "dataset"
PROCESSED_DIR = DATA_DIR / "processed"


def load_books(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    # latin-1: the file has non-UTF8 bytes. dtype=str keeps ISBN leading zeros and the broken rows readable.
    return pd.read_csv(data_dir / "Books.csv", encoding="latin-1", dtype=str, low_memory=False)


def load_users(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(data_dir / "Users.csv")


def load_ratings(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(data_dir / "Ratings.csv", dtype={"ISBN": str})


def load_all():
    return load_books(), load_users(), load_ratings()


def load_processed(processed_dir: Path = PROCESSED_DIR):
    """Load the cleaned books and the train/test split written by main.py."""
    books = pd.read_csv(processed_dir / "books_clean.csv", dtype={"ISBN": str})
    train = pd.read_csv(processed_dir / "train_explicit.csv", dtype={"ISBN": str})
    test = pd.read_csv(processed_dir / "test_explicit.csv", dtype={"ISBN": str})
    return books, train, test

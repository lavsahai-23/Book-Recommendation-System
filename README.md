# Book Recommendation System

Five recommender-system approaches (popularity, user-based CF, item-based CF, content-based TF-IDF, weighted hybrid) built, evaluated and compared on the Book-Crossing dataset.
Submission for the **Android Club R&D - Machine Learning Recruitment Task, Round 2026-27, VIT Bhopal**.

All numbers in this README were produced by `python main.py` and are saved in `results/`. Nothing is hard-coded.

---

## 1. Problem statement
Given a user's past book ratings, recommend books they are likely to enjoy. The data is very sparse (99.997 % of user-book pairs are unrated), so the project compares methods that handle this differently and measures them on the same held-out data.

## 2. Objectives
1. Clean the raw data with documented, justified decisions.
2. Implement five recommenders and the evaluation metrics from scratch.
3. Evaluate all models on identical test data and compare quality, coverage, cold-start behaviour and cost.
4. Provide an interactive Streamlit demo.

## 3. Dataset
| File | Rows | Columns |
|---|---|---|
| `Books.csv` | 271,360 | ISBN, title, author, year, publisher, image URLs |
| `Users.csv` | 278,858 | User-ID, location, age |
| `Ratings.csv` | 1,149,780 | User-ID, ISBN, rating (0-10) |

**Rating 0 is implicit feedback** (62.3 % of rows: the user interacted but gave no score), so it is separated from explicit ratings (1-10). The models use explicit ratings only. Raw files are never modified; cleaned copies go to `dataset/processed/` (not committed).
Download: https://drive.google.com/drive/folders/1dIojg7iSunnNB_uo9k43OUO905BCq0qv

### Preprocessing decisions
| Problem found | Decision | Reason |
|---|---|---|
| 3 book rows shifted by an escaped quote (`\";`) | Repaired by re-splitting the title | Data is recoverable |
| 432 books dropped for an invalid ISBN pattern (stray tabs/spaces are trimmed first) | Trimmed/uppercased; the rest removed | Cannot be matched reliably |
| Year 0 (4,618 books), years > 2006, years < 1900 | Set to missing, book kept | Year is not needed for the models |
| Ages < 5 or > 100 (max 244), 39.7 % missing | Set to missing, not imputed | Age is unused; imputing would invent data |
| 118,644 ratings whose ISBN is not in `Books.csv` | Removed | Book cannot be described or shown |
| Duplicate (user, book) pairs | None found, check kept in code | Safety |
| Very inactive users/books | Kept users with >= 3 and books with >= 2 explicit ratings (iterated) | Keeps 59.1 % of explicit ratings; a 5/5 filter would keep only 30.1 % |

Resulting modelling data: 226,955 explicit ratings, 16,495 users, 42,632 books (`results/dataset_statistics.csv`).

## 4. Technologies
Python 3.13, pandas, NumPy, SciPy (sparse matrices), scikit-learn (TF-IDF), Matplotlib, Seaborn, Streamlit.

## 5. System architecture
```
Raw CSVs -> preprocessing.py -> train / test split (user-wise, seed 42)
                                   |
        +------------+-------------+--------------+-------------+
   popularity   user-based CF   item-based CF   content-based   hybrid (item CF + content)
        +------------+-------------+--------------+-------------+
                              evaluation.py -> results/*.csv, figures
                              app/streamlit_app.py (demo)
```
Every model exposes the same interface (`score_batch`) so the evaluation code is identical for all of them.

## 6. Algorithms and mathematics
**Popularity (Bayesian weighted rating).** `WR = v/(v+m)*R + m/(v+m)*C` with `v` = ratings of the book, `R` = its mean rating, `C` = global mean, `m` = 10. Books with few ratings are pulled towards the global mean. Raw counts would rank *Wild Animus* first although its mean rating is only about 3.95.

**User-based CF.** Each user is a vector of ratings. Cosine similarity `cos(a,b) = a.b / (|a||b|)` finds the k = 50 nearest users; a book's score is `sum(similarity x neighbour rating)`. Similarities are computed in batches, so a full user x user matrix is never stored.

**Item-based CF.** Each book is a vector of the users who rated it. For every book the 50 most similar books are stored (computed in chunks). A book's score for a user is `sum(similarity x the user's rating of the neighbour)`.

**Content-based.** Title + author + publisher are lower-cased, stripped of punctuation and stop-words and turned into TF-IDF vectors (`tf x log(N/df)`, rare words weigh more). A user profile is the rating-weighted sum of the vectors of books they rated in train; books are ranked by cosine similarity to the profile.

**Hybrid.** `score = w * CF/max(CF) + (1-w) * CB/max(CB)` per user, with `w = 0.5` fixed in advance (item-based CF + content-based).

**Rating prediction** (for RMSE/MAE): similarity-weighted average of neighbour ratings, `sum(sim x rating) / sum(sim)`. Where a CF model has no neighbour information, the popularity estimate is used; `PredictionCoverage` reports how often a model had real information.

## 7. Train/test split and evaluation protocol
* **User-wise split:** for every user, 20 % of their explicit ratings (at least 1) go to test; seed 42. Train: 179,822 ratings, test: 45,403. Leakage check: 0 overlapping (user, book) pairs; every test user is in train.
* **Why not a random split:** a random split can put all of a user's ratings in test, leaving the model nothing to learn from. The dataset has no reliable timestamps, so a temporal split is not possible.
* **Unseen items:** 1,730 test rows whose book never appears in train were dropped (no model can know them).
* **Relevant item:** a test rating >= 7. **K = 10.** The same 13,271 users (everyone with at least one relevant test book) and the same test data are used for every model. Books the user already rated in train are never recommended.
* **Metrics** (`src/evaluation.py`, written from scratch): Precision@K, Recall@K, F1@K, HitRate@K, NDCG@K, Coverage (ranking); RMSE, MAE (rating prediction). Ranking metrics apply to ordered lists, RMSE/MAE only to models that output a rating.

## 8. Results (measured, K = 10, 13,271 users)
| Model | Precision@10 | Recall@10 | F1@10 | HitRate@10 | NDCG@10 | Coverage |
|---|---|---|---|---|---|---|
| Popularity | 0.0010 | 0.0037 | 0.0013 | 0.0100 | 0.0022 | 0.0004 |
| User-based CF | 0.0121 | 0.0526 | 0.0163 | 0.0974 | 0.0417 | 0.4032 |
| Item-based CF | 0.0059 | 0.0281 | 0.0084 | 0.0505 | 0.0226 | 0.5537 |
| Content-based | 0.0118 | 0.0563 | 0.0168 | 0.0995 | 0.0361 | 0.5900 |
| **Hybrid (0.5 CF + 0.5 content)** | **0.0132** | **0.0604** | **0.0187** | **0.1097** | **0.0456** | **0.6806** |

| Model | RMSE | MAE | Prediction coverage | RMSE where model had information |
|---|---|---|---|---|
| Popularity | 1.637 | 1.299 | 100 % | 1.637 |
| User-based CF | 1.735 | 1.352 | 18.2 % | 2.051 |
| Item-based CF | 1.640 | 1.250 | 16.6 % | 1.691 |
| Content-based | 1.625 | 1.174 | 82.3 % | 1.650 |
| Hybrid | 1.631 | 1.178 | 82.9 % | 1.657 |

Figures: `results/visualizations/` (EDA plots 01-09, comparison plots 10-11). Full tables: `results/model_comparison.csv`, `hybrid_weight_sensitivity.csv`, `cold_start_by_user_activity.csv`.

### Model comparison
| Model | Strengths | Weaknesses | Cost | Cold start |
|---|---|---|---|---|
| Popularity | Trivial, works for anyone, strong sanity baseline | Same list for everybody, covers 0.04 % of the catalogue | O(n) to fit | Works for brand-new users (no history needed) |
| User-based CF | Best CF ranking, personalised | Needs overlapping raters, grows with users | per request O(nnz) similarity to all users | Needs >= a few ratings; 5.0 % hit rate with 2-3 train ratings |
| Item-based CF | Explains "similar books", stable similarities | Weakest here: most books have 1-3 raters so similarities are noisy | fit is the most expensive step (about 9 s) | Weak (3.0 % hit rate with 2-3 ratings); cannot score unrated books |
| Content-based | Works with few ratings, can score books nobody rated, best RMSE/MAE | Only sees title/author/publisher words, tends to repeat the same author/series | cheap fit, sparse products | Best of the single models for users with 2-3 ratings (6.0 %) |
| Hybrid | Highest on every ranking metric and coverage | Extra weight `w` to choose; two models to maintain | sum of both | 5.5 % hit rate with 2-3 ratings |

### Which model is best, and why
In this experiment the hybrid has the highest ranking scores, but **its lead is small**: P@10 0.0132 vs 0.0121 (user-based CF) and 0.0118 (content-based). I did not run significance tests, so the differences between these three should not be over-interpreted. What is clear: all personalised models beat popularity on Precision@10 (by about 6x for item-based CF up to 13x for the hybrid), item-based CF is the weakest personalised model on this very sparse data, and content-based filtering is the best single model for rating prediction and for users with few ratings.
The hybrid is not automatically the winner: the weight sensitivity table (`results/hybrid_weight_sensitivity.csv`) shows w = 0 (content only) and w = 1 (item CF only) are both worse, and w = 0.25 gives a similar Precision@10 (0.0132) with higher Recall@10 (0.0653) than the pre-fixed w = 0.5. I report w = 0.5 as the headline because it was fixed before looking at test results; choosing the best w on the test set would be tuning on test data.

## 9. Installation and usage
```bash
git clone <your-repo-url> && cd Book-Recommendation-System
python -m venv .venv && .venv\Scripts\activate        # Windows (use source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
# copy Books.csv, Users.csv, Ratings.csv into dataset/
python main.py                       # preprocess, split, train, evaluate, save results (about 5 minutes, ~3 GB RAM)
streamlit run app/streamlit_app.py   # interactive demo
```
`python main.py --skip-eda` skips the EDA figures. Notebooks in `notebooks/` explain each step (they need `python main.py` to have been run once).

## 10. Streamlit app
Tabs: popular books; search a book by title and see similar books; recommendations for an existing user with their reading history. A sidebar switches between the five models. Titles, authors and publication years are shown.
*Screenshots: add `results/visualizations/app_*.png` and link them here.*

## 11. Limitations
* Very sparse data; Precision@10 is small in absolute terms because there are about 42k candidate books and only 1-3 liked test books per user. Compare models with each other, not with 1.0.
* The dataset has no timestamps, so there is no temporal split, and it ends around 2004.
* Different ISBNs of the same title (editions) are treated as different books.
* Ratings of 0 (implicit) are not used for training; an implicit-feedback model is future work.
* Item similarities for books with only 1-3 raters are noisy (the app shows this for rarely rated books).
* CF rating predictions are only available for 17-18 % of test ratings because neighbours rarely overlap.
* Single seed, single split, no confidence intervals or significance tests.
* The relevance threshold (>= 7), `k = 50`, `m = 10` and the filter thresholds were chosen by reasoning, not tuned.

## 12. Future improvements
Matrix factorisation (ALS/SVD), implicit-feedback models using the zero ratings, tuning hyper-parameters on a validation split, bootstrap confidence intervals, merging editions of the same book, richer text features (descriptions, genres), cold-start handling with side information.

## Repository structure
```
Book-Recommendation-System/
├── dataset/            (CSV files are git-ignored)
├── notebooks/          01_EDA ... 07_Evaluation
├── src/                data_loader, preprocessing, popularity_model, collaborative_filtering,
│                       content_based, hybrid_model, evaluation, scoring, visualization
├── app/streamlit_app.py
├── results/            model_comparison.csv, other tables, visualizations/
├── main.py  requirements.txt  README.md  .gitignore
```

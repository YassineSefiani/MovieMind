
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = BASE_DIR / "dataset"


def load_movies_data():
    movies_path = DATASET_DIR / "u.item"
    ratings_path = DATASET_DIR / "u.data"

    genre_columns = [
        "unknown", "Action", "Adventure", "Animation",
        "Children", "Comedy", "Crime", "Documentary",
        "Drama", "Fantasy", "Film-Noir", "Horror",
        "Musical", "Mystery", "Romance", "Sci-Fi",
        "Thriller", "War", "Western"
    ]

    movie_columns = [
        "movie_id", "title", "release_date", "video_release_date",
        "imdb_url"
    ] + genre_columns

    movies = pd.read_csv(
        movies_path,
        sep="|",
        encoding="latin-1",
        names=movie_columns,
        header=None,
        usecols=range(24)
    )

    ratings = pd.read_csv(
        ratings_path,
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
        header=None
    )

    rating_stats = ratings.groupby("movie_id").agg(
        average_rating=("rating", "mean"),
        rating_count=("rating", "count")
    ).reset_index()

    movies = movies.merge(rating_stats, on="movie_id", how="left")

    movies["average_rating"] = movies["average_rating"].fillna(0)
    movies["rating_count"] = movies["rating_count"].fillna(0).astype(int)

    # Extraire l'année indiquée dans le titre.
    title_year = movies["title"].str.extract(
        r"\((\d{4})\)\s*$"
    )[0]

    # Utiliser la date de sortie si le titre ne contient pas d'année.
    release_date_year = pd.to_datetime(
        movies["release_date"],
        format="%d-%b-%Y",
        errors="coerce"
    ).dt.year

    movies["release_year"] = pd.to_numeric(
        title_year.fillna(release_date_year),
        errors="coerce"
    )

    def extract_genres(row):
        return ", ".join(
            genre for genre in genre_columns if row[genre] == 1
        )

    movies["genres"] = movies.apply(extract_genres, axis=1)

    return movies
    
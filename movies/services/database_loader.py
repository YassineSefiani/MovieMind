
import pandas as pd

from movies.models import Movie
from movies.services.data_loader import load_movies_data


def import_movies_to_database():
    """
    Importe les films MovieLens dans SQLite
    et met à jour leurs informations.
    """

    movies_data = load_movies_data()

    imported_count = 0

    for _, row in movies_data.iterrows():

        release_year = (
            int(row["release_year"])
            if pd.notna(row["release_year"])
            else None
        )

        Movie.objects.update_or_create(
            movie_id=int(row["movie_id"]),
            defaults={
                "title": row["title"],
                "release_year": release_year,
                "genres": row["genres"],
                "average_rating": float(row["average_rating"]),
                "rating_count": int(row["rating_count"]),
            }
        )

        imported_count += 1

    return imported_count

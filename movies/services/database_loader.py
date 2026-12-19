
import pandas as pd

from django.conf import settings
from django.db import transaction

from movies.models import Movie, UserProfile, Rating
from movies.services.data_loader import load_movies_data


# ==========================================
# 1. IMPORT MOVIES
# ==========================================

def import_movies_to_database():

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


# ==========================================
# 2. IMPORT USERS
# ==========================================

def import_users_to_database():

    file_path = settings.BASE_DIR / "dataset" / "u.user"

    columns = [
        "user_id",
        "age",
        "gender",
        "occupation",
        "zipcode"
    ]

    users_data = pd.read_csv(
        file_path,
        sep="|",
        names=columns
    )

    users_to_create = []

    for _, row in users_data.iterrows():

        users_to_create.append(
            UserProfile(
                user_id=int(row["user_id"]),
                age=int(row["age"]),
                gender=row["gender"],
                occupation=row["occupation"],
                zipcode=str(row["zipcode"])
            )
        )

    with transaction.atomic():

        UserProfile.objects.bulk_create(
            users_to_create,
            batch_size=500,
            update_conflicts=True,
            update_fields=[
                "age",
                "gender",
                "occupation",
                "zipcode"
            ],
            unique_fields=["user_id"]
        )

    return len(users_to_create)


# ==========================================
# 3. IMPORT RATINGS
# ==========================================

def import_ratings_to_database():

    file_path = settings.BASE_DIR / "dataset" / "u.data"

    columns = [
        "user_id",
        "movie_id",
        "rating",
        "timestamp"
    ]

    # Correspondance entre les identifiants MovieLens
    # et les clés primaires de la base de données.

    users = {
        user.user_id: user.pk
        for user in UserProfile.objects.all()
    }

    movies = {
        movie.movie_id: movie.pk
        for movie in Movie.objects.all()
    }

    imported_count = 0

    # Lecture du fichier par blocs de 5000 lignes.

    for chunk in pd.read_csv(
        file_path,
        sep="\t",
        names=columns,
        chunksize=5000
    ):

        ratings_to_create = []

        for row in chunk.itertuples(index=False):

            user_pk = users.get(int(row.user_id))
            movie_pk = movies.get(int(row.movie_id))

            if user_pk is None or movie_pk is None:
                raise ValueError(
                    f"Utilisateur ou film introuvable : "
                    f"user_id={row.user_id}, "
                    f"movie_id={row.movie_id}"
                )

            ratings_to_create.append(
                Rating(
                    user_id=user_pk,
                    movie_id=movie_pk,
                    rating=int(row.rating),
                    timestamp=int(row.timestamp)
                )
            )

        with transaction.atomic():

            Rating.objects.bulk_create(
                ratings_to_create,
                batch_size=1000,
                update_conflicts=True,
                update_fields=[
                    "rating",
                    "timestamp"
                ],
                unique_fields=[
                    "user",
                    "movie"
                ]
            )

        imported_count += len(ratings_to_create)

    return imported_count

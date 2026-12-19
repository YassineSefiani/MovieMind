
from datetime import date
from math import isfinite
from urllib.parse import urlsplit

from movies.models import Movie, UserProfile, Rating


def validate_movies():
    """Vérifie la qualité des données des films."""

    issues = []

    current_year = date.today().year

    for movie in Movie.objects.all():

        # 1. Movie ID
        if movie.movie_id <= 0:
            issues.append({
                "type": "Invalid movie ID",
                "movie_id": movie.movie_id,
                "details": f"ID: {movie.movie_id}"
            })

        # 2. Title
        if not movie.title or movie.title.strip().lower() == "unknown":
            issues.append({
                "type": "Invalid title",
                "movie_id": movie.movie_id,
                "details": "Missing or invalid movie title"
            })

        # 3. Release year
        if movie.release_year is not None:
            if movie.release_year < 1870 or movie.release_year > current_year:
                issues.append({
                    "type": "Invalid release year",
                    "movie_id": movie.movie_id,
                    "details": f"Year: {movie.release_year}"
                })

        # 4. Genres
        if not movie.genres or not movie.genres.strip():
            issues.append({
                "type": "Missing genres",
                "movie_id": movie.movie_id,
                "details": "Movie genres are empty"
            })

        # 5. Poster URL (optional)
        if movie.poster_url:
            try:
                parsed_url = urlsplit(movie.poster_url)

                if parsed_url.scheme not in ["http", "https"] or not parsed_url.netloc:
                    raise ValueError

            except ValueError:
                issues.append({
                    "type": "Invalid poster URL",
                    "movie_id": movie.movie_id,
                    "details": f"URL: {movie.poster_url}"
                })

        # 6. Average rating
        if not isfinite(movie.average_rating) or not 0 <= movie.average_rating <= 5:
            issues.append({
                "type": "Invalid average rating",
                "movie_id": movie.movie_id,
                "details": f"Rating: {movie.average_rating}"
            })

        # 7. Rating count
        if movie.rating_count < 0:
            issues.append({
                "type": "Invalid rating count",
                "movie_id": movie.movie_id,
                "details": f"Count: {movie.rating_count}"
            })

    return issues


def validate_users():
    """Vérifie la qualité des profils utilisateurs."""

    issues = []

    for user in UserProfile.objects.all():

        # 1. User ID
        if user.user_id <= 0:
            issues.append({
                "type": "Invalid user ID",
                "user_id": user.user_id,
                "details": f"ID: {user.user_id}"
            })

        # 2. Age
        if user.age <= 0 or user.age > 120:
            issues.append({
                "type": "Invalid age",
                "user_id": user.user_id,
                "details": f"Age: {user.age}"
            })

        # 3. Gender
        if user.gender not in ["M", "F"]:
            issues.append({
                "type": "Invalid gender",
                "user_id": user.user_id,
                "details": f"Gender: {user.gender}"
            })

        # 4. Occupation
        if not user.occupation or not user.occupation.strip():
            issues.append({
                "type": "Missing occupation",
                "user_id": user.user_id,
                "details": "Occupation is empty"
            })

        # 5. Zipcode
        if not user.zipcode or not user.zipcode.strip():
            issues.append({
                "type": "Missing zipcode",
                "user_id": user.user_id,
                "details": "Zipcode is empty"
            })

    return issues


def validate_ratings():
    """Vérifie la qualité des évaluations."""

    issues = []

    ratings = Rating.objects.select_related("user", "movie")

    for rating in ratings:

        # 1. Rating value
        if rating.rating < 1 or rating.rating > 5:
            issues.append({
                "type": "Invalid rating",
                "user_id": rating.user.user_id,
                "movie_id": rating.movie.movie_id,
                "details": f"Rating: {rating.rating}"
            })

        # 2. Timestamp
        if rating.timestamp <= 0:
            issues.append({
                "type": "Invalid timestamp",
                "user_id": rating.user.user_id,
                "movie_id": rating.movie.movie_id,
                "details": f"Timestamp: {rating.timestamp}"
            })

    return issues


def validate_all_data():
    """Lance toutes les vérifications."""

    movie_issues = validate_movies()
    user_issues = validate_users()
    rating_issues = validate_ratings()

    return {
        "movies": movie_issues,
        "users": user_issues,
        "ratings": rating_issues,
        "total_issues": (
            len(movie_issues)
            + len(user_issues)
            + len(rating_issues)
        )
    }


from urllib.parse import urlsplit

from django.db import transaction

from movies.models import Movie, UserProfile
from movies.services.data_validation import validate_all_data


def is_valid_poster_url(url):
    """Vérifie qu'une URL d'affiche utilise HTTP ou HTTPS."""

    try:
        parsed = urlsplit(url)

        return (
            parsed.scheme in ["http", "https"]
            and bool(parsed.netloc)
        )

    except ValueError:
        return False


def clean_movies(dry_run=True):
    """Nettoie les champs des films lorsque la correction est sûre."""

    changes = []

    for movie in Movie.objects.all():

        updates = {}

        # Remove unnecessary spaces from titles
        if movie.title and movie.title != movie.title.strip():
            updates["title"] = movie.title.strip()

        # Normalize surrounding spaces in genres
        if movie.genres and movie.genres != movie.genres.strip():
            updates["genres"] = movie.genres.strip()

        # Normalize poster URL
        poster_url = (movie.poster_url or "").strip()

        if poster_url != movie.poster_url:
            updates["poster_url"] = poster_url

        # Remove unusable poster URLs
        if poster_url and not is_valid_poster_url(poster_url):
            updates["poster_url"] = ""

        if updates:

            changes.append({
                "movie_id": movie.movie_id,
                "fields": list(updates.keys())
            })

            if not dry_run:
                for field, value in updates.items():
                    setattr(movie, field, value)

                movie.save(update_fields=list(updates.keys()))

    return changes


def clean_users(dry_run=True):
    """Nettoie les espaces inutiles dans les profils utilisateurs."""

    changes = []

    for user in UserProfile.objects.all():

        updates = {}

        if user.occupation != user.occupation.strip():
            updates["occupation"] = user.occupation.strip()

        if user.zipcode != user.zipcode.strip():
            updates["zipcode"] = user.zipcode.strip()

        if updates:

            changes.append({
                "user_id": user.user_id,
                "fields": list(updates.keys())
            })

            if not dry_run:
                for field, value in updates.items():
                    setattr(user, field, value)

                user.save(update_fields=list(updates.keys()))

    return changes


def clean_all_data(dry_run=True):
    """
    Lance le nettoyage global.

    dry_run=True  : simule les modifications.
    dry_run=False : applique les modifications à la base.
    """

    with transaction.atomic():

        # Identify existing anomalies
        validation = validate_all_data()

        # Clean movies and users
        movie_changes = clean_movies(dry_run)
        user_changes = clean_users(dry_run)

        return {
            "mode": "Simulation" if dry_run else "Application",
            "movies": {
                "changes_count": len(movie_changes),
                "changes": movie_changes
            },
            "users": {
                "changes_count": len(user_changes),
                "changes": user_changes
            },
            "manual_review": {
                "movies": validation["movies"],
                "users": validation["users"],
                "ratings": validation["ratings"]
            },
            "total_changes": (
                len(movie_changes) + len(user_changes)
            )
        }


import time

from movies.models import Movie
from movies.services.tmdb_service import search_movie_poster


def import_movie_posters(limit=None):
    """
    Récupère les affiches TMDB des films
    qui n'ont pas encore de poster_url.

    limit permet de limiter le nombre de films
    pendant les tests.
    """

    movies = Movie.objects.filter(
        poster_url=""
    ).order_by("movie_id")

    if limit is not None:
        movies = movies[:limit]

    total = movies.count()
    updated = 0
    not_found = 0

    print(f"Début de l'import : {total} films à traiter.")

    for index, movie in enumerate(movies, start=1):

        poster_url = search_movie_poster(
            movie.title,
            movie.release_year
        )

        if poster_url:
            movie.poster_url = poster_url
            movie.save(update_fields=["poster_url"])
            updated += 1
            status = "Affiche trouvée"
        else:
            not_found += 1
            status = "Affiche introuvable"

        print(
            f"[{index}/{total}] {movie.title} : {status}"
        )

        # Petite pause pour limiter la fréquence des requêtes.
        time.sleep(0.25)

    print("\nImport terminé !")
    print(f"Affiches récupérées : {updated}")
    print(f"Affiches introuvables : {not_found}")

    return {
        "total": total,
        "updated": updated,
        "not_found": not_found
    }

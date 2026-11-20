
import re
import requests

from django.conf import settings


TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_URL = "https://image.tmdb.org/t/p/w500"


def search_movie_poster(title, release_year=None):
    """
    Recherche une affiche de film sur TMDB.

    Effectue plusieurs tentatives :
    - Recherche en français avec l'année.
    - Recherche en anglais avec l'année.
    - Recherche en anglais sans l'année.
    - Recherche en français sans l'année.
    """

    api_key = settings.TMDB_API_KEY

    if not api_key:
        print("Erreur : clé API TMDB introuvable.")
        return None

    # Supprimer l'année entre parenthèses du titre.
    clean_title = re.sub(
        r"\s*\(\d{4}\)\s*$",
        "",
        title
    ).strip()

    url = f"{TMDB_BASE_URL}/search/movie"

    # Différentes stratégies de recherche.
    search_attempts = [
        {"language": "fr-FR", "use_year": True},
        {"language": "en-US", "use_year": True},
        {"language": "en-US", "use_year": False},
        {"language": "fr-FR", "use_year": False},
    ]

    for attempt in search_attempts:

        params = {
            "api_key": api_key,
            "query": clean_title,
            "language": attempt["language"],
            "include_adult": False,
        }

        if release_year and attempt["use_year"]:
            params["primary_release_year"] = release_year

        try:
            response = requests.get(
                url,
                params=params,
                timeout=10
            )

            response.raise_for_status()

            results = response.json().get("results", [])

            # Ne conserver que les résultats avec une affiche.
            results_with_posters = [
                movie for movie in results
                if movie.get("poster_path")
            ]

            if not results_with_posters:
                continue

            # Privilégier un résultat dont l'année correspond.
            if release_year:
                matching_year = [
                    movie for movie in results_with_posters
                    if movie.get("release_date", "").startswith(
                        str(release_year)
                    )
                ]

                if matching_year:
                    selected_movie = matching_year[0]
                elif attempt["use_year"]:
                    continue
                else:
                    selected_movie = results_with_posters[0]
            else:
                selected_movie = results_with_posters[0]

            poster_path = selected_movie["poster_path"]

            return f"{TMDB_IMAGE_URL}{poster_path}"

        except requests.RequestException as error:
            print(f"Erreur TMDB : {error}")
            continue

    return None

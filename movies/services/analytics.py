
from django.db.models import Avg, Count

from movies.models import UserProfile, Rating


# ==========================================
# 1. STATISTIQUES GENERALES
# ==========================================

def get_general_statistics():

    return {
        "total_users": UserProfile.objects.count(),
        "total_ratings": Rating.objects.count(),
        "average_rating": Rating.objects.aggregate(
            average=Avg("rating")
        )["average"],
    }


# ==========================================
# 2. REPARTITION PAR GENRE
# ==========================================

def get_gender_distribution():

    return list(
        UserProfile.objects
        .values("gender")
        .annotate(total=Count("id"))
        .order_by("-total")
    )


# ==========================================
# 3. REPARTITION PAR AGE
# ==========================================

def get_age_distribution():

    age_groups = [
        ("Moins de 18 ans", 0, 17),
        ("18 - 24 ans", 18, 24),
        ("25 - 34 ans", 25, 34),
        ("35 - 44 ans", 35, 44),
        ("45 - 54 ans", 45, 54),
        ("55 ans et plus", 55, 150),
    ]

    results = []

    for label, min_age, max_age in age_groups:

        total = UserProfile.objects.filter(
            age__gte=min_age,
            age__lte=max_age
        ).count()

        results.append({
            "age_group": label,
            "total": total
        })

    return results


# ==========================================
# 4. REPARTITION PAR PROFESSION
# ==========================================

def get_occupation_distribution():

    return list(
        UserProfile.objects
        .values("occupation")
        .annotate(total=Count("id"))
        .order_by("-total")
    )


# ==========================================
# 5. NOTES MOYENNES PAR GENRE
# ==========================================

def get_average_rating_by_gender():

    return list(
        Rating.objects
        .values("user__gender")
        .annotate(
            average_rating=Avg("rating"),
            total_ratings=Count("id")
        )
        .order_by("-average_rating")
    )


# ==========================================
# 6. NOTES MOYENNES PAR TRANCHE D'AGE
# ==========================================

def get_average_rating_by_age():

    age_groups = [
        ("Moins de 18 ans", 0, 17),
        ("18 - 24 ans", 18, 24),
        ("25 - 34 ans", 25, 34),
        ("35 - 44 ans", 35, 44),
        ("45 - 54 ans", 45, 54),
        ("55 ans et plus", 55, 150),
    ]

    results = []

    for label, min_age, max_age in age_groups:

        ratings = Rating.objects.filter(
            user__age__gte=min_age,
            user__age__lte=max_age
        )

        statistics = ratings.aggregate(
            average_rating=Avg("rating"),
            total_ratings=Count("id")
        )

        results.append({
            "age_group": label,
            "average_rating": statistics["average_rating"],
            "total_ratings": statistics["total_ratings"]
        })

    return results


def get_filtered_rating_statistics(
    gender=None,
    min_age=None,
    max_age=None,
    occupation=None
):
    """
    Calcule les statistiques des évaluations
    selon les caractéristiques des utilisateurs.
    """

    ratings = Rating.objects.select_related("user")

    if gender in ["M", "F"]:
        ratings = ratings.filter(user__gender=gender)

    if min_age is not None:
        ratings = ratings.filter(user__age__gte=min_age)

    if max_age is not None:
        ratings = ratings.filter(user__age__lte=max_age)

    if occupation:
        ratings = ratings.filter(user__occupation=occupation)

    statistics = ratings.aggregate(
        average_rating=Avg("rating"),
        total_ratings=Count("id"),
        unique_users=Count("user", distinct=True)
    )

    return statistics


def get_genre_preferences():
    """
    Calcule les préférences des utilisateurs pour chaque genre
    cinématographique à partir des notes attribuées.
    """

    ratings = Rating.objects.select_related("movie")

    genre_statistics = {}

    for rating in ratings:

        genres = rating.movie.genres.split(",")

        for genre in genres:

            genre = genre.strip()

            if not genre:
                continue

            if genre not in genre_statistics:
                genre_statistics[genre] = {
                    "total_ratings": 0,
                    "total_score": 0
                }

            genre_statistics[genre]["total_ratings"] += 1
            genre_statistics[genre]["total_score"] += rating.rating

    results = []

    for genre, statistics in genre_statistics.items():

        total = statistics["total_ratings"]

        results.append({
            "genre": genre,
            "total_ratings": total,
            "average_rating": round(
                statistics["total_score"] / total, 2
            )
        })

    return sorted(
        results,
        key=lambda item: item["average_rating"],
        reverse=True
    )


def get_genre_preferences_by_gender():
    """
    Analyse les préférences cinématographiques
    selon le genre des utilisateurs.
    """

    ratings = Rating.objects.select_related("user", "movie")

    statistics = {}

    for rating in ratings:

        gender = rating.user.gender
        genres = rating.movie.genres.split(",")

        for genre in genres:

            genre = genre.strip()

            if not genre or genre.lower() == "unknown":
                continue

            key = (gender, genre)

            if key not in statistics:
                statistics[key] = {
                    "total_ratings": 0,
                    "total_score": 0
                }

            statistics[key]["total_ratings"] += 1
            statistics[key]["total_score"] += rating.rating

    results = []

    for (gender, genre), values in statistics.items():

        total = values["total_ratings"]

        results.append({
            "gender": gender,
            "genre": genre,
            "total_ratings": total,
            "average_rating": round(
                values["total_score"] / total, 2
            )
        })

    return sorted(
        results,
        key=lambda item: (item["genre"], item["gender"])
    )


def get_genre_preferences_by_age():
    """
    Analyse les préférences cinématographiques
    selon les tranches d'âge des utilisateurs.
    """

    age_groups = [
        ("Moins de 18 ans", 0, 17),
        ("18 - 24 ans", 18, 24),
        ("25 - 34 ans", 25, 34),
        ("35 - 44 ans", 35, 44),
        ("45 - 54 ans", 45, 54),
        ("55 ans et plus", 55, 150),
    ]

    ratings = Rating.objects.select_related("user", "movie")

    statistics = {}

    for rating in ratings:

        age = rating.user.age
        genres = rating.movie.genres.split(",")

        # Identifier la tranche d'âge
        age_group = None

        for label, min_age, max_age in age_groups:
            if min_age <= age <= max_age:
                age_group = label
                break

        if age_group is None:
            continue

        for genre in genres:

            genre = genre.strip()

            if not genre or genre.lower() == "unknown":
                continue

            key = (age_group, genre)

            if key not in statistics:
                statistics[key] = {
                    "total_ratings": 0,
                    "total_score": 0
                }

            statistics[key]["total_ratings"] += 1
            statistics[key]["total_score"] += rating.rating

    results = []

    for (age_group, genre), values in statistics.items():

        total = values["total_ratings"]

        results.append({
            "age_group": age_group,
            "genre": genre,
            "total_ratings": total,
            "average_rating": round(
                values["total_score"] / total, 2
            )
        })

    return sorted(
        results,
        key=lambda item: (item["age_group"], item["genre"])
    )


def get_user_activity_statistics():
    """
    Calcule les statistiques générales
    concernant l'activité des utilisateurs.
    """

    user_activity = (
        UserProfile.objects
        .annotate(
            total_ratings=Count("ratings"),
            average_rating=Avg("ratings__rating")
        )
    )

    statistics = user_activity.aggregate(
        average_ratings_per_user=Avg("total_ratings")
    )

    return {
        "average_ratings_per_user": round(
            statistics["average_ratings_per_user"] or 0, 2
        ),
        "total_active_users": user_activity.filter(
            total_ratings__gt=0
        ).count(),
        "total_inactive_users": user_activity.filter(
            total_ratings=0
        ).count(),
    }


def get_most_active_users(limit=10):
    """
    Retourne les utilisateurs qui ont attribué
    le plus grand nombre de notes.
    """

    return list(
        UserProfile.objects
        .annotate(
            total_ratings=Count("ratings")
        )
        .filter(total_ratings__gt=0)
        .order_by("-total_ratings")[:limit]
        .values(
            "user_id",
            "age",
            "gender",
            "occupation",
            "total_ratings"
        )
    )


def get_least_active_users(limit=10):
    """
    Retourne les utilisateurs actifs ayant attribué
    le plus petit nombre de notes.
    """

    return list(
        UserProfile.objects
        .annotate(
            total_ratings=Count("ratings")
        )
        .filter(total_ratings__gt=0)
        .order_by("total_ratings")[:limit]
        .values(
            "user_id",
            "age",
            "gender",
            "occupation",
            "total_ratings"
        )
    )


def get_user_activity_distribution():
    """
    Répartit les utilisateurs selon leur nombre
    d'évaluations.
    """

    user_activity = (
        UserProfile.objects
        .annotate(total_ratings=Count("ratings"))
    )

    activity_groups = [
        ("Peu actifs", 1, 50),
        ("Activité modérée", 51, 100),
        ("Actifs", 101, 200),
        ("Très actifs", 201, 400),
        ("Extrêmement actifs", 401, None),
    ]

    results = []

    for label, min_ratings, max_ratings in activity_groups:

        users = user_activity.filter(
            total_ratings__gte=min_ratings
        )

        if max_ratings is not None:
            users = users.filter(
                total_ratings__lte=max_ratings
            )

        results.append({
            "activity_level": label,
            "total_users": users.count()
        })

    return results

import pandas as pd
from movies.models import Movie, Rating
from sklearn.metrics.pairwise import cosine_similarity

def build_user_item_matrix():
    """
    Construit une matrice :
    lignes = utilisateurs
    colonnes = films
    valeurs = notes attribuées.
    """

    ratings = Rating.objects.values(
        "user__user_id",
        "movie__movie_id",
        "rating"
    )

    df = pd.DataFrame(list(ratings))

    if df.empty:
        return pd.DataFrame()

    matrix = df.pivot(
        index="user__user_id",
        columns="movie__movie_id",
        values="rating"
    )

    return matrix


def calculate_user_similarity(matrix):
    """
    Calcule la similarité cosinus entre tous les utilisateurs.
    """

    # Remplacer les notes manquantes par 0
    filled_matrix = matrix.fillna(0)

    # Calculer les similarités entre utilisateurs
    similarity = cosine_similarity(filled_matrix)

    # Transformer le résultat en DataFrame
    similarity_df = pd.DataFrame(
        similarity,
        index=matrix.index,
        columns=matrix.index
    )

    return similarity_df


def get_similar_users(similarity_df, user_id, k=10):
    """
    Retourne les k utilisateurs les plus similaires
    à l'utilisateur donné.
    """

    if user_id not in similarity_df.index:
        return pd.Series(dtype=float)

    similarities = similarity_df.loc[user_id]

    # Exclure l'utilisateur lui-même
    similarities = similarities.drop(user_id)

    # Récupérer les k utilisateurs les plus similaires
    similar_users = similarities.sort_values(
        ascending=False
    ).head(k)

    return similar_users


def recommend_movies_collaborative(
    matrix,
    similarity_df,
    user_id,
    k=10,
    n=10,
    min_support=5
):
    """
    Recommande des films avec User-Based Collaborative Filtering.
    """

    if user_id not in matrix.index:
        return pd.DataFrame()

    # 1. Récupérer les utilisateurs similaires
    similar_users = get_similar_users(
        similarity_df,
        user_id,
        k
    )

    if similar_users.empty:
        return pd.DataFrame()

    # 2. Récupérer leurs évaluations
    neighbor_ratings = matrix.loc[similar_users.index]

    # 3. Calculer le nombre d'utilisateurs ayant noté chaque film
    support = neighbor_ratings.notna().sum(axis=0)

    # 4. Calculer la somme pondérée des notes
    weighted_sum = (
        neighbor_ratings.fillna(0).T.dot(similar_users)
    )

    # 5. Calculer la somme des similarités
    similarity_sum = (
        neighbor_ratings.notna().T.dot(similar_users)
    )

    # 6. Éviter les divisions par zéro
    similarity_sum = similarity_sum.replace(
        0, float("nan")
    )

    # 7. Calculer les notes prédites
    predicted_ratings = weighted_sum.div(similarity_sum)

    # 8. Construire le tableau des résultats
    results = pd.DataFrame({
        "predicted_rating": predicted_ratings,
        "neighbors_who_rated": support
    })

    # 9. Exclure les films déjà notés par l'utilisateur
    already_rated = matrix.loc[user_id].dropna().index

    results = results.drop(index=already_rated, errors="ignore")

    # 10. Garder uniquement les films suffisamment évalués
    results = results[
        (results["neighbors_who_rated"] >= min_support)
        & (results["predicted_rating"].notna())
    ]

    # 11. Trier par note prédite puis par nombre d'évaluations
    results = results.sort_values(
        by=["predicted_rating", "neighbors_who_rated"],
        ascending=[False, False]
    ).head(n)

    # 12. Ajouter les titres des films
    results = results.reset_index()
    results = results.rename(
        columns={"movie__movie_id": "movie_id"}
    )

    titles = dict(
        Movie.objects.filter(
            movie_id__in=results["movie_id"]
        ).values_list("movie_id", "title")
    )

    results["title"] = results["movie_id"].map(titles)

    return results[
        ["movie_id", "title", "predicted_rating", "neighbors_who_rated"]
    ]


import pandas as pd
import numpy as np
from movies.services.collaborative_filtering import calculate_user_similarity, get_similar_users
from movies.models import Rating


def prepare_evaluation_data(test_size=0.2, random_state=42):
    """
    Sépare les évaluations de chaque utilisateur
    en données d'entraînement et données de test.
    """

    # Récupérer toutes les évaluations
    ratings = Rating.objects.values(
        "user__user_id",
        "movie__movie_id",
        "rating"
    )

    df = pd.DataFrame(list(ratings))

    train_parts = []
    test_parts = []

    # Séparer les évaluations utilisateur par utilisateur
    for user_id, group in df.groupby("user__user_id"):

        group = group.sample(
            frac=1,
            random_state=random_state
        )

        # Garder au moins une évaluation pour l'entraînement
        if len(group) < 2:
            train_parts.append(group)
            continue

        test_count = max(
            1,
            round(len(group) * test_size)
        )

        test_count = min(test_count, len(group) - 1)

        test_parts.append(group.iloc[:test_count])
        train_parts.append(group.iloc[test_count:])

    # Fusionner les résultats
    train_df = pd.concat(train_parts)
    test_df = pd.concat(test_parts)

    # Construire la matrice d'entraînement
    train_matrix = train_df.pivot(
        index="user__user_id",
        columns="movie__movie_id",
        values="rating"
    )

    return train_matrix, test_df


def predict_rating(train_matrix, similarity_df, user_id, movie_id, k=30):
    """
    Prédit la note d'un utilisateur pour un film
    en utilisant ses k utilisateurs les plus similaires.
    """

    # Vérifier que l'utilisateur et le film existent
    if user_id not in train_matrix.index:
        return None

    if movie_id not in train_matrix.columns:
        return None

    # Récupérer les utilisateurs ayant noté ce film
    movie_ratings = train_matrix[movie_id].dropna()

    # Exclure l'utilisateur cible
    movie_ratings = movie_ratings.drop(
        index=user_id,
        errors="ignore"
    )

    if movie_ratings.empty:
        return None

    # Récupérer leur similarité avec l'utilisateur cible
    similarities = similarity_df.loc[user_id].loc[
        movie_ratings.index
    ]

    # Garder les k utilisateurs les plus similaires
    top_neighbors = similarities.sort_values(
        ascending=False
    ).head(k)

    # Calculer la moyenne pondérée
    ratings = movie_ratings.loc[top_neighbors.index]

    denominator = top_neighbors.sum()

    if denominator == 0:
        return None

    prediction = (ratings * top_neighbors).sum() / denominator

    return prediction


def evaluate_rmse(train_matrix, test_df, k=30):
    """
    Évalue le modèle avec RMSE sur les données de test.
    """

    # Calculer les similarités uniquement sur l'entraînement
    similarity_df = calculate_user_similarity(train_matrix)

    actual_ratings = []
    predicted_ratings = []

    # Parcourir les évaluations de test
    for _, row in test_df.iterrows():

        prediction = predict_rating(
            train_matrix,
            similarity_df,
            row["user__user_id"],
            row["movie__movie_id"],
            k
        )

        # Ignorer les évaluations impossibles à prédire
        if prediction is not None:
            actual_ratings.append(row["rating"])
            predicted_ratings.append(prediction)

    # Calculer le RMSE
    if not actual_ratings:
        return {
            "rmse": None,
            "predictions_count": 0,
            "total_test": len(test_df),
            "coverage": 0
        }

    rmse = np.sqrt(
        np.mean(
            (np.array(actual_ratings) -
             np.array(predicted_ratings)) ** 2
        )
    )

    coverage = len(actual_ratings) / len(test_df) * 100

    return {
        "rmse": round(float(rmse), 4),
        "predictions_count": len(actual_ratings),
        "total_test": len(test_df),
        "coverage": round(coverage, 2)
    }


def recommend_top_n_for_user(
    train_matrix,
    similarity_df,
    user_id,
    k=30,
    n=10,
    min_support=3
):
    if user_id not in train_matrix.index:
        return []

    # Trouver les utilisateurs similaires
    similar_users = get_similar_users(
        similarity_df,
        user_id,
        k
    )

    if similar_users.empty:
        return []

    # Récupérer les notes des utilisateurs similaires
    neighbor_ratings = train_matrix.loc[similar_users.index]

    # Nombre de voisins ayant noté chaque film
    support = neighbor_ratings.notna().sum(axis=0)

    # Calcul des notes prédites
    weighted_sum = (
        neighbor_ratings.fillna(0).T.dot(similar_users)
    )

    similarity_sum = (
        neighbor_ratings.notna().T.dot(similar_users)
    )

    similarity_sum = similarity_sum.replace(0, float("nan"))

    predicted_ratings = weighted_sum.div(similarity_sum)

    # Construire les résultats
    results = pd.DataFrame({
        "predicted_rating": predicted_ratings,
        "support": support
    })

    # Exclure les films déjà vus
    already_rated = train_matrix.loc[user_id].dropna().index

    results = results.drop(
        index=already_rated,
        errors="ignore"
    )

    # Garder les films suffisamment soutenus
    results = results[
        (results["support"] >= min_support)
        & (results["predicted_rating"].notna())
    ]

    # Sélectionner les N meilleurs films
    results = results.sort_values(
        by=["predicted_rating", "support"],
        ascending=[False, False]
    ).head(n)

    return results.index.tolist()


def evaluate_precision_recall(
    train_matrix,
    test_df,
    k=30,
    n=10,
    relevance_threshold=4,
    min_support=3
):
    similarity_df = calculate_user_similarity(train_matrix)

    precisions = []
    recalls = []

    # Évaluer chaque utilisateur
    for user_id, user_test in test_df.groupby("user__user_id"):

        # Films réellement appréciés dans le test
        relevant_movies = set(
            user_test[
                user_test["rating"] >= relevance_threshold
            ]["movie__movie_id"]
        )

        # On ignore les utilisateurs sans film pertinent
        if not relevant_movies:
            continue

        # Générer les recommandations
        recommended_movies = set(
            recommend_top_n_for_user(
                train_matrix,
                similarity_df,
                user_id,
                k=k,
                n=n,
                min_support=min_support
            )
        )

        # Films recommandés qui sont réellement appréciés
        hits = len(recommended_movies.intersection(relevant_movies))

        precision = hits / n
        recall = hits / len(relevant_movies)

        precisions.append(precision)
        recalls.append(recall)

    if not precisions:
        return {
            "precision_at_10": 0,
            "recall_at_10": 0,
            "evaluated_users": 0
        }

    return {
        "precision_at_10": round(
            sum(precisions) / len(precisions), 4
        ),
        "recall_at_10": round(
            sum(recalls) / len(recalls), 4
        ),
        "evaluated_users": len(precisions)
    }


def recommend_top_n_baseline(
    train_matrix,
    user_id,
    n=10,
    min_support=3
):
    if user_id not in train_matrix.index:
        return []

    # Calculer la note moyenne de chaque film
    movie_means = train_matrix.mean(axis=0)

    # Nombre d'utilisateurs ayant noté chaque film
    movie_support = train_matrix.notna().sum(axis=0)

    # Construire le classement
    results = pd.DataFrame({
        "average_rating": movie_means,
        "support": movie_support
    })

    # Exclure les films déjà vus par l'utilisateur
    already_rated = train_matrix.loc[user_id].dropna().index

    results = results.drop(
        index=already_rated,
        errors="ignore"
    )

    # Garder les films avec suffisamment de notes
    results = results[
        results["support"] >= min_support
    ]

    # Trier par note moyenne puis popularité
    results = results.sort_values(
        by=["average_rating", "support"],
        ascending=[False, False]
    )

    return results.head(n).index.tolist()


def evaluate_baseline(
    train_matrix,
    test_df,
    n=10,
    relevance_threshold=4,
    min_support=3
):
    precisions = []
    recalls = []

    for user_id, user_test in test_df.groupby("user__user_id"):

        # Films réellement appréciés
        relevant_movies = set(
            user_test[
                user_test["rating"] >= relevance_threshold
            ]["movie__movie_id"]
        )

        if not relevant_movies:
            continue

        # Recommandations du modèle Baseline
        recommended_movies = set(
            recommend_top_n_baseline(
                train_matrix,
                user_id,
                n=n,
                min_support=min_support
            )
        )

        # Nombre de bonnes recommandations
        hits = len(recommended_movies.intersection(relevant_movies))

        precisions.append(hits / n)
        recalls.append(hits / len(relevant_movies))

    if not precisions:
        return {
            "precision_at_10": 0,
            "recall_at_10": 0,
            "evaluated_users": 0
        }

    return {
        "precision_at_10": round(
            sum(precisions) / len(precisions), 4
        ),
        "recall_at_10": round(
            sum(recalls) / len(recalls), 4
        ),
        "evaluated_users": len(precisions)
    }


def compare_k_values(
    train_matrix,
    test_df,
    k_values=(10, 20, 30, 50, 100),
    n=10,
    relevance_threshold=4,
    min_support=3
):
    results = []

    for k in k_values:
        print(f"Testing k={k}...")

        metrics = evaluate_precision_recall(
            train_matrix=train_matrix,
            test_df=test_df,
            k=k,
            n=n,
            relevance_threshold=relevance_threshold,
            min_support=min_support
        )

        results.append({
            "k": k,
            "precision_at_10": metrics["precision_at_10"],
            "recall_at_10": metrics["recall_at_10"],
            "evaluated_users": metrics["evaluated_users"]
        })

    results_df = pd.DataFrame(results)

    return results_df.sort_values(
        by="precision_at_10",
        ascending=False
    )


def compare_min_support_values(
    train_matrix,
    test_df,
    support_values=(1, 2, 3, 5, 8),
    k=10,
    n=10,
    relevance_threshold=4
):
    results = []

    for support in support_values:
        print(f"Testing min_support={support}...")

        metrics = evaluate_precision_recall(
            train_matrix=train_matrix,
            test_df=test_df,
            k=k,
            n=n,
            relevance_threshold=relevance_threshold,
            min_support=support
        )

        results.append({
            "min_support": support,
            "precision_at_10": metrics["precision_at_10"],
            "recall_at_10": metrics["recall_at_10"],
            "evaluated_users": metrics["evaluated_users"]
        })

    results_df = pd.DataFrame(results)

    return results_df.sort_values(
        by="precision_at_10",
        ascending=False
    )

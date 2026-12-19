
import pandas as pd
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity

from movies.models import Rating
from movies.services.data_loader import load_movies_data
from movies.services.preprocessing import preprocess_movies
from movies.services.recommender import recommend_movies
from movies.services.dbscan_engine import apply_dbscan


# ==========================================
# CONFIGURATION
# ==========================================

RANDOM_STATE = 42
TOP_N = 10
K_NEIGHBORS = 10
MIN_SUPPORT = 5
MIN_USER_RATING = 4
CANDIDATE_POOL = 50

ALPHAS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]

# ==========================================
# 1. CHARGEMENT ET SEPARATION DES DONNEES
# ==========================================

def prepare_data():

    print("\nChargement des ratings...")

    ratings = pd.DataFrame(
        list(
            Rating.objects.values(
                "user__user_id",
                "movie__movie_id",
                "rating"
            )
        )
    )

    ratings = ratings.rename(columns={
        "user__user_id": "user_id",
        "movie__movie_id": "movie_id"
    })

    # On conserve les utilisateurs ayant au moins 5 notes
    user_counts = ratings.groupby("user_id").size()
    valid_users = user_counts[user_counts >= 5].index

    ratings = ratings[ratings["user_id"].isin(valid_users)]

    # Séparation individuelle : 80% train / 20% test
    test = ratings.groupby("user_id", group_keys=False).sample(
        frac=0.2,
        random_state=RANDOM_STATE
    )

    train = ratings.drop(index=test.index)

    print("Ratings train :", len(train))
    print("Ratings test :", len(test))
    print("Utilisateurs :", train["user_id"].nunique())

    return train, test


# ==========================================
# 2. PREPARATION CONTENT-BASED
# ==========================================

def prepare_content_data(train):

    movies = load_movies_data()

    # Recalcul des statistiques avec les données TRAIN uniquement
    rating_stats = train.groupby("movie_id").agg(
        average_rating=("rating", "mean"),
        rating_count=("rating", "count")
    ).reset_index()

    movies = movies.drop(
        columns=["average_rating", "rating_count"],
        errors="ignore"
    )

    movies = movies.merge(
        rating_stats,
        on="movie_id",
        how="left"
    )

    movies["average_rating"] = movies["average_rating"].fillna(0)
    movies["rating_count"] = movies["rating_count"].fillna(0)

    # Prétraitement
    movies, scaled_features, scaler = preprocess_movies(movies)

    # DBSCAN recalculé à partir des statistiques TRAIN
    labels, _ = apply_dbscan(scaled_features)

    movies["cluster_id"] = labels

    return movies, scaled_features


# ==========================================
# 3. MATRICE COLLABORATIVE
# ==========================================

def prepare_collaborative_data(train):

    matrix = train.pivot(
        index="user_id",
        columns="movie_id",
        values="rating"
    )

    similarity = cosine_similarity(matrix.fillna(0))

    similarity_df = pd.DataFrame(
        similarity,
        index=matrix.index,
        columns=matrix.index
    )

    return matrix, similarity_df


# ==========================================
# 4. SCORES CONTENT-BASED
# ==========================================


def get_content_scores(
    user_id,
    train,
    movies,
    scaled_features,
    content_cache
):

    user_ratings = train[train["user_id"] == user_id]

    liked_movies = user_ratings[
        user_ratings["rating"] >= MIN_USER_RATING
    ]

    already_rated = set(
        user_ratings["movie_id"].astype(int)
    )

    scores = {}

    for _, row in liked_movies.iterrows():

        movie_id = int(row["movie_id"])

        # Calculer les recommandations seulement si
        # elles ne sont pas déjà dans le cache
        if movie_id not in content_cache:

            recommendations = recommend_movies(
                movie_id=movie_id,
                movies=movies,
                scaled_features=scaled_features,
                n_recommendations=CANDIDATE_POOL
            )

            content_cache[movie_id] = recommendations

        else:
            recommendations = content_cache[movie_id]

        if recommendations is None or recommendations.empty:
            continue

        preference_weight = float(row["rating"]) / 5.0

        for _, candidate in recommendations.iterrows():

            candidate_id = int(candidate["movie_id"])

            if candidate_id in already_rated:
                continue

            if "similarity" in candidate.index:
                score = float(candidate["similarity"])

            elif "distance" in candidate.index:
                distance = float(candidate["distance"])
                score = 1 / (1 + distance)

            else:
                continue

            if candidate_id not in scores:
                scores[candidate_id] = {
                    "weighted_score": 0,
                    "total_weight": 0
                }

            scores[candidate_id]["weighted_score"] += (
                score * preference_weight
            )

            scores[candidate_id]["total_weight"] += preference_weight

    final_scores = {}

    for movie_id, data in scores.items():

        if data["total_weight"] > 0:
            final_scores[movie_id] = (
                data["weighted_score"] / data["total_weight"]
            )

    return final_scores


# ==========================================
# 5. SCORES COLLABORATIVE
# ==========================================

def get_collaborative_scores(
    user_id,
    matrix,
    similarity_df
):

    if user_id not in matrix.index:
        return {}

    similarities = similarity_df.loc[user_id].drop(user_id)

    neighbors = similarities.sort_values(
        ascending=False
    ).head(K_NEIGHBORS)

    if neighbors.empty:
        return {}

    neighbor_ratings = matrix.loc[neighbors.index]

    support = neighbor_ratings.notna().sum(axis=0)

    weighted_sum = (
        neighbor_ratings.fillna(0).T.dot(neighbors)
    )

    similarity_sum = (
        neighbor_ratings.notna().T.dot(neighbors)
    )

    similarity_sum = similarity_sum.replace(
        0,
        np.nan
    )

    predicted = weighted_sum / similarity_sum

    results = pd.DataFrame({
        "predicted_rating": predicted,
        "support": support
    })

    already_rated = matrix.loc[user_id].dropna().index

    results = results.drop(
        index=already_rated,
        errors="ignore"
    )

    results = results[
        (results["support"] >= MIN_SUPPORT)
        & results["predicted_rating"].notna()
    ]

    # Normalisation entre 0 et 1
    results["score"] = (
        (results["predicted_rating"] - 1) / 4
    ).clip(0, 1)

    return results["score"].to_dict()


# ==========================================
# 6. METRIQUES D'EVALUATION
# ==========================================

def calculate_metrics(recommendations, relevant_movies):

    recommended = set(
        list(recommendations)[:TOP_N]
    )

    relevant = set(relevant_movies)

    hits = len(recommended.intersection(relevant))

    precision = hits / TOP_N if TOP_N else 0

    recall = (
        hits / len(relevant)
        if len(relevant) > 0 else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    return precision, recall, f1


# ==========================================
# 7. EVALUATION DES MODELES
# ==========================================

def evaluate_models():

    train, test = prepare_data()

    movies, scaled_features = prepare_content_data(train)

    matrix, similarity_df = prepare_collaborative_data(train)

    results = []

    content_cache = {}
    print("\nDébut de l'évaluation...")

    users = test["user_id"].unique()

    for user_index, user_id in enumerate(users, start=1):

        if user_index % 25 == 0:
            print(
                f"Progression : {user_index}/{len(users)} utilisateurs "
                f"| Films calculés : {len(content_cache)}",
                flush=True
            )

        user_test = test[test["user_id"] == user_id]

        relevant_movies = user_test[
            user_test["rating"] >= MIN_USER_RATING
        ]["movie_id"].astype(int).tolist()

        # On évalue uniquement les utilisateurs
        # ayant au moins un film pertinent dans le test
        if not relevant_movies:
            continue

        # Scores des deux approches
        cb_scores = get_content_scores(
            user_id,
            train,
            movies,
            scaled_features,
            content_cache
        )

        cf_scores = get_collaborative_scores(
            user_id,
            matrix,
            similarity_df
        )

        # Classements individuels
        cb_ranking = sorted(
            cb_scores,
            key=cb_scores.get,
            reverse=True
        )

        cf_ranking = sorted(
            cf_scores,
            key=cf_scores.get,
            reverse=True
        )

        rankings = {
            "Content-Based": cb_ranking,
            "Collaborative": cf_ranking
        }

        # Classements hybrides
        candidate_ids = set(cb_scores) | set(cf_scores)

        for alpha in ALPHAS:

            hybrid_scores = {}

            for movie_id in candidate_ids:

                cb = cb_scores.get(movie_id, 0)
                cf = cf_scores.get(movie_id, 0)

                hybrid_scores[movie_id] = (
                    alpha * cb + (1 - alpha) * cf
                )

            rankings[f"Hybrid alpha={alpha}"] = sorted(
                hybrid_scores,
                key=hybrid_scores.get,
                reverse=True
            )

        # Calcul des métriques
        for model_name, ranking in rankings.items():

            precision, recall, f1 = calculate_metrics(
                ranking,
                relevant_movies
            )

            results.append({
                "user_id": user_id,
                "model": model_name,
                "precision": precision,
                "recall": recall,
                "f1": f1
            })

    results_df = pd.DataFrame(results)

    if results_df.empty:
        print("Aucun résultat à évaluer.")
        return results_df

    summary = results_df.groupby("model").agg(
        precision_at_10=("precision", "mean"),
        recall_at_10=("recall", "mean"),
        f1_at_10=("f1", "mean")
    ).reset_index()

    summary = summary.sort_values(
        by="f1_at_10",
        ascending=False
    )

    print("\n========== RESULTATS DE L'EVALUATION ==========\n")

    print(
        summary.to_string(
            index=False,
            formatters={
                "precision_at_10": "{:.4f}".format,
                "recall_at_10": "{:.4f}".format,
                "f1_at_10": "{:.4f}".format
            }
        )
    )

    summary.to_csv(
        "hybrid_evaluation_results.csv",
        index=False
    )

    print("\nRésultats sauvegardés dans hybrid_evaluation_results.csv")

    return summary


# ==========================================
# 8. EXECUTION
# ==========================================

if __name__ == "__main__":
    evaluate_models()

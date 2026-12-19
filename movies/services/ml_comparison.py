
import time

import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN, KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

from movies.services.data_loader import load_movies_data
from movies.services.preprocessing import preprocess_movies


def calculate_clustering_metrics(features, labels, execution_time):
    """
    Calcule les métriques permettant d'évaluer un clustering.
    Pour DBSCAN, les points considérés comme du bruit (-1)
    sont exclus du calcul des métriques internes.
    """

    labels = np.asarray(labels)

    noise_mask = labels == -1
    valid_mask = ~noise_mask

    valid_features = features[valid_mask]
    valid_labels = labels[valid_mask]

    n_clusters = len(set(valid_labels))
    total_points = len(labels)

    noise_count = int(noise_mask.sum())
    noise_percentage = round(
        (noise_count / total_points) * 100, 2
    )

    # Valeurs par défaut si les métriques ne sont pas calculables
    silhouette = None
    davies_bouldin = None
    calinski_harabasz = None

    if n_clusters >= 2 and len(valid_features) > n_clusters:

        silhouette = round(
            silhouette_score(valid_features, valid_labels), 4
        )

        davies_bouldin = round(
            davies_bouldin_score(valid_features, valid_labels), 4
        )

        calinski_harabasz = round(
            calinski_harabasz_score(valid_features, valid_labels), 4
        )

    return {
        "n_clusters": n_clusters,
        "noise_count": noise_count,
        "noise_percentage": noise_percentage,
        "silhouette_score": silhouette,
        "davies_bouldin_score": davies_bouldin,
        "calinski_harabasz_score": calinski_harabasz,
        "execution_time": round(execution_time, 4),
    }


def run_model_comparison(
    eps=1.5,
    min_samples=10,
    n_clusters=23
):
    """
    Compare DBSCAN, K-Means et Agglomerative Clustering
    sur les caractéristiques prétraitées des films.
    """

    # 1. Chargement des données
    movies = load_movies_data()

    # 2. Prétraitement
    movies, scaled_features, scaler = preprocess_movies(movies)

    results = []

    # --------------------------------
    # 3. DBSCAN
    # --------------------------------

    start_time = time.perf_counter()

    dbscan = DBSCAN(
        eps=eps,
        min_samples=min_samples
    )

    dbscan_labels = dbscan.fit_predict(scaled_features)

    dbscan_time = time.perf_counter() - start_time

    dbscan_metrics = calculate_clustering_metrics(
        scaled_features,
        dbscan_labels,
        dbscan_time
    )

    results.append({
        "model": "DBSCAN",
        "parameters": {
            "eps": eps,
            "min_samples": min_samples
        },
        **dbscan_metrics
    })

    # --------------------------------
    # 4. K-Means
    # --------------------------------

    start_time = time.perf_counter()

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    kmeans_labels = kmeans.fit_predict(scaled_features)

    kmeans_time = time.perf_counter() - start_time

    kmeans_metrics = calculate_clustering_metrics(
        scaled_features,
        kmeans_labels,
        kmeans_time
    )

    kmeans_metrics["inertia"] = round(
        float(kmeans.inertia_), 4
    )

    results.append({
        "model": "K-Means",
        "parameters": {
            "n_clusters": n_clusters
        },
        **kmeans_metrics
    })

    # --------------------------------
    # 5. Agglomerative Clustering
    # --------------------------------

    start_time = time.perf_counter()

    agglomerative = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward"
    )

    agglomerative_labels = agglomerative.fit_predict(
        scaled_features
    )

    agglomerative_time = time.perf_counter() - start_time

    agglomerative_metrics = calculate_clustering_metrics(
        scaled_features,
        agglomerative_labels,
        agglomerative_time
    )

    results.append({
        "model": "Agglomerative",
        "parameters": {
            "n_clusters": n_clusters,
            "linkage": "ward"
        },
        **agglomerative_metrics
    })

    return {
        "results": results,
        "total_movies": len(movies)
    }


def compare_cluster_counts(k_values=(5, 10, 15, 20, 23, 25, 30)):
    """
    Compare K-Means et Agglomerative pour plusieurs
    nombres de clusters.
    """

    movies = load_movies_data()
    movies, scaled_features, scaler = preprocess_movies(movies)

    results = []

    for k in k_values:

        # K-Means
        start_time = time.perf_counter()

        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        kmeans_labels = kmeans.fit_predict(scaled_features)

        kmeans_time = time.perf_counter() - start_time

        kmeans_metrics = calculate_clustering_metrics(
            scaled_features,
            kmeans_labels,
            kmeans_time
        )

        results.append({
            "model": "K-Means",
            "n_clusters_requested": k,
            **kmeans_metrics
        })

        # Agglomerative
        start_time = time.perf_counter()

        agglomerative = AgglomerativeClustering(
            n_clusters=k,
            linkage="ward"
        )

        agglomerative_labels = agglomerative.fit_predict(
            scaled_features
        )

        agglomerative_time = time.perf_counter() - start_time

        agglomerative_metrics = calculate_clustering_metrics(
            scaled_features,
            agglomerative_labels,
            agglomerative_time
        )

        results.append({
            "model": "Agglomerative",
            "n_clusters_requested": k,
            **agglomerative_metrics
        })

    return results


def find_best_cluster_count(
    model_name="KMeans",
    k_values=range(2, 41)
):
    """
    Recherche le meilleur nombre de clusters
    selon trois métriques de validation.
    """

    movies = load_movies_data()
    movies, scaled_features, scaler = preprocess_movies(movies)

    results = []

    for k in k_values:

        start_time = time.perf_counter()

        if model_name == "KMeans":
            model = KMeans(
                n_clusters=k,
                random_state=42,
                n_init=10
            )

        elif model_name == "Agglomerative":
            model = AgglomerativeClustering(
                n_clusters=k,
                linkage="ward"
            )

        else:
            raise ValueError(
                "Modèle non supporté. Utilisez KMeans ou Agglomerative."
            )

        labels = model.fit_predict(scaled_features)

        execution_time = time.perf_counter() - start_time

        metrics = calculate_clustering_metrics(
            scaled_features,
            labels,
            execution_time
        )

        results.append({
            "model": model_name,
            "n_clusters_requested": k,
            **metrics
        })

    valid_results = [
        result for result in results
        if result["silhouette_score"] is not None
    ]

    if not valid_results:
        return {
            "results": results,
            "best_silhouette": None,
            "best_davies_bouldin": None,
            "best_calinski_harabasz": None
        }

    best_silhouette = max(
        valid_results,
        key=lambda x: x["silhouette_score"]
    )

    best_davies_bouldin = min(
        valid_results,
        key=lambda x: x["davies_bouldin_score"]
    )

    best_calinski_harabasz = max(
        valid_results,
        key=lambda x: x["calinski_harabasz_score"]
    )

    return {
        "results": results,
        "best_silhouette": best_silhouette,
        "best_davies_bouldin": best_davies_bouldin,
        "best_calinski_harabasz": best_calinski_harabasz
    }

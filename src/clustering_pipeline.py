"""Concern Embedding PCA + Mini-Batch K-Means Stratification Pipeline."""
from __future__ import annotations

from typing import Dict, List, Set, Tuple

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score


def stratify_concern_embeddings(
    embeddings: np.ndarray,
    n_clusters: int = 200,
    pca_dim: int = 50,
    min_cluster_size: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project L2-normalized embeddings to PCA space and assign Mini-Batch K-Means clusters."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    x_norm = embeddings / np.maximum(norms, 1e-12)
    pca = PCA(n_components=pca_dim, random_state=seed)
    x_pca = pca.fit_transform(x_norm)

    km = MiniBatchKMeans(n_clusters=n_clusters, batch_size=2048, random_state=seed, n_init=10)
    labels = km.fit_predict(x_pca)
    counts = np.bincount(labels, minlength=n_clusters)
    retained_ids = np.where(counts >= min_cluster_size)[0]
    return labels, retained_ids, km.cluster_centers_, x_pca


def evaluate_clustering_metrics(
    features: np.ndarray,
    labels: np.ndarray,
    sample_size: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute Silhouette, Davies-Bouldin, and Calinski-Harabasz cluster separability metrics."""
    n = features.shape[0]
    sil = float(silhouette_score(features, labels, sample_size=min(sample_size, n), random_state=seed))
    db = float(davies_bouldin_score(features, labels))
    ch = float(calinski_harabasz_score(features, labels))
    return {"silhouette": round(sil, 4), "davies_bouldin": round(db, 4), "calinski_harabasz": round(ch, 2)}


def build_disjoint_splits(
    retained_cluster_ids: List[int],
    quarantined_test_ids: Set[int],
    n_test: int = 50,
    n_dev: int = 15,
    seed: int = 42,
) -> Dict[str, List[int]]:
    """Partition retained cluster IDs into strictly disjoint train, dev, and test splits."""
    rng = np.random.default_rng(seed)
    pool = [cid for cid in retained_cluster_ids if cid not in quarantined_test_ids]
    rng.shuffle(pool)

    extra_test = max(0, n_test - len(quarantined_test_ids))
    test_clusters = sorted(list(quarantined_test_ids) + pool[:extra_test])
    dev_clusters = sorted(pool[extra_test : extra_test + n_dev])
    train_clusters = sorted(pool[extra_test + n_dev :])

    assert len(set(train_clusters) & set(dev_clusters)) == 0
    assert len(set(train_clusters) & set(test_clusters)) == 0
    assert len(set(dev_clusters) & set(test_clusters)) == 0
    return {"train_clusters": train_clusters, "dev_clusters": dev_clusters, "test_clusters": test_clusters}

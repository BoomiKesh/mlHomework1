import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


class KMeans:
    def __init__(self, n_clusters=3, max_iters=100, tol=0.0001):
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.tol = tol
        self.centroids = None
        self.labels = None
        self.inertia_ = None

    def fit(self, X):
        np.random.seed(42)
        indices = np.random.choice(X.shape[0], self.n_clusters, replace=False)
        self.centroids = X[indices].copy()

        for i in range(self.max_iters):
            old_labels = self.labels
            self.labels = self._assign_clusters(X)

            new_centroids = self._update_centroids(X)

            shift = np.linalg.norm(new_centroids - self.centroids)
            if shift < self.tol:
                break

            self.centroids = new_centroids

        self.inertia_ = self._compute_inertia(X)
        return self.labels


    def _assign_clusters(self, X):
        distances = np.zeros((X.shape[0], self.n_clusters))
        for k in range(self.n_clusters):
            distances[:, k] = np.linalg.norm(X - self.centroids[k], axis=1)
        return np.argmin(distances, axis=1)

    def _update_centroids(self, X):
        new_centroids = np.zeros((self.n_clusters, X.shape[1]))
        for k in range(self.n_clusters):
            points = X[self.labels == k]
            if len(points) > 0:
                new_centroids[k] = points.mean(axis=0)
            else:
                new_centroids[k] = X[np.random.choice(X.shape[0])]
        return new_centroids

    def _compute_inertia(self, X):
        inertia = 0
        for i, point in enumerate(X):
            centroid = self.centroids[self.labels[i]]
            inertia += np.linalg.norm(point - centroid) ** 2
        return inertia


def elbow_method(X, max_k=10):
    inertias = []
    k_values = range(1, max_k + 1)

    for k in k_values:
        kmeans = KMeans(n_clusters=k)
        labels = kmeans.fit(X)
        inertias.append(kmeans.inertia_)


    def find_elbow(inertias):

        n = len(inertias)
        if n < 3:
            return 2


        x_coords = np.arange(1, n + 1)
        y_coords = np.array(inertias)


        x1, y1 = 1, inertias[0]
        x2, y2 = n, inertias[-1]


        base_length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

        max_dist = 0
        elbow_k = 2

        for i in range(1, n - 1):
            x, y = i + 1, inertias[i]

            distance = abs((x2 - x1) * (y1 - y) - (x1 - x) * (y2 - y1)) / base_length

            if distance > max_dist:
                max_dist = distance
                elbow_k = i + 1

        return elbow_k

    optimal_k = find_elbow(inertias)

    kmeans = KMeans(n_clusters=optimal_k)
    labels = kmeans.fit(X)
    print(labels)

    plt.plot(k_values, inertias, 'bo-')
    plt.axvline(x=optimal_k, color='red', linestyle='-')
    plt.xlabel('Число кластеров')
    plt.ylabel('Инерция')

    plt.legend()
    plt.show()

    return optimal_k

df = pd.read_csv('data.csv')
feature_cols = [f'x{i}' for i in range(1, 11)]
X = df[feature_cols].values
X_mean = X.mean(axis=0)
X_std = X.std(axis=0)
X_norm = (X - X_mean) / X_std

inertias = elbow_method(X_norm, max_k=10)
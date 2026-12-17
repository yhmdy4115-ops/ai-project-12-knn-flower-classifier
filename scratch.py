import numpy as np


class KNN:
    def __init__(self, k=5, metric='euclidean'):
        if metric not in ('euclidean', 'manhattan'):
            raise ValueError('Choose euclidean or manhattan.')
        self.k = k
        self.metric = metric

    def fit(self, features, labels):
        self.features = np.asarray(features, dtype=float)
        self.labels = np.asarray(labels, dtype=int)
        if not 1 <= self.k <= len(self.features):
            raise ValueError('K must be between 1 and the number of training samples.')
        return self

    def neighbors(self, observations, k=None):
        k = self.k if k is None else k
        if not 1 <= k <= len(self.features):
            raise ValueError('Invalid K.')
        diff = np.atleast_2d(observations)[:, None, :] - self.features[None, :, :]
        if self.metric == 'euclidean':
            distances = np.sqrt(np.sum(diff ** 2, axis=2))
        else:
            distances = np.sum(np.abs(diff), axis=2)
        indices = np.argsort(distances, axis=1, kind='stable')[:, :k]
        return indices, np.take_along_axis(distances, indices, axis=1)

    def predict(self, observations):
        indices, _ = self.neighbors(observations)
        votes = self.labels[indices]
        return np.array([np.argmax(np.bincount(row)) for row in votes])

    def explain(self, observation):
        indices, distances = self.neighbors(observation)
        indices, distances = indices[0], distances[0]
        votes = np.bincount(self.labels[indices], minlength=int(self.labels.max()) + 1)
        return int(np.argmax(votes)), votes, indices, distances

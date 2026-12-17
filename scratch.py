import numpy as np


def vote_counts(labels, size=None):
    """How many votes each class got, as a list of counts by class number."""
    counts = {}
    for label in labels:
        label = int(label)
        counts[label] = counts.get(label, 0) + 1
    if size is None:
        size = int(max(labels)) + 1 if len(labels) else 0
    return np.array([counts.get(index, 0) for index in range(size)])


def best_class(votes):
    """The class with the most votes. On a tie the smaller class number wins."""
    best = 0
    for index in range(len(votes)):
        if votes[index] > votes[best]:
            best = index
    return best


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

    def class_count(self):
        """How many classes the training labels use."""
        return int(self.labels.max()) + 1

    def distance(self, point, row):
        """Distance from one point to one training row."""
        if self.metric == 'euclidean':
            return float(np.sqrt(np.sum((point - row) ** 2)))
        return float(np.sum(np.abs(point - row)))

    def neighbors(self, observations, k=None):
        """The k nearest training rows for each observation."""
        k = self.k if k is None else k
        if not 1 <= k <= len(self.features):
            raise ValueError('Invalid K.')
        if np.ndim(observations) == 1:
            observations = [observations]
        all_indices = []
        all_distances = []
        for observation in observations:
            pairs = []
            for index in range(len(self.features)):
                pairs.append((self.distance(observation, self.features[index]), index))
            pairs.sort()
            nearest = pairs[:k]
            all_indices.append([index for _, index in nearest])
            all_distances.append([distance for distance, _ in nearest])
        return all_indices, all_distances

    def predict(self, observations):
        indices, _ = self.neighbors(observations)
        answers = []
        for row in indices:
            votes = vote_counts([self.labels[index] for index in row], self.class_count())
            answers.append(best_class(votes))
        return answers

    def explain(self, observation):
        indices, distances = self.neighbors(observation)
        indices, distances = indices[0], distances[0]
        votes = vote_counts([self.labels[index] for index in indices], self.class_count())
        return best_class(votes), votes, indices, distances

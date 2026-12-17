import math
from collections import Counter


def distance(a, b):
    """Euclidean distance between two points with any number of features."""
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def manhattan(a, b):
    """Manhattan distance: sum of the absolute differences."""
    return sum(abs(ai - bi) for ai, bi in zip(a, b))


def nearest_neighbours(X, y, new_point, k, metric=distance):
    """The first two steps of knn_predict, keeping the row number as well.

    Same order as knn_predict: sorted by distance only, so two rows at exactly
    the same distance stay in the order they sit in the training set.
    """
    dists = [(metric(x, new_point), label, index) for index, (x, label) in enumerate(zip(X, y))]
    dists.sort(key=lambda item: item[0])
    return dists[:k]


def most_voted(votes):
    """The label with the most votes. On a tie the smaller label wins."""
    best = max(votes.values())
    for label in sorted(votes):
        if votes[label] == best:
            return label


def knn_predict(X, y, new_point, k, metric=distance, verbose=False):
    # Step 1: distance to every training point
    dists = [(metric(x, new_point), label) for x, label in zip(X, y)]
    # Step 2: sort nearest first and keep the first k.
    # Sorted by distance only, so equal distances keep the training row order.
    dists.sort(key=lambda item: item[0])
    nearest = dists[:k]
    # Step 3: count the votes and return the label with the most of them
    votes = Counter(label for d, label in nearest)
    if verbose:
        print(f'k={k}  nearest:', [(round(d, 2), l) for d, l in nearest])
        print('     votes:', dict(votes))
    return most_voted(votes)


class KNN:
    """The same three steps, kept together so the app can reuse one fitted model."""

    def __init__(self, k=5, metric='euclidean'):
        if metric not in ('euclidean', 'manhattan'):
            raise ValueError('Choose euclidean or manhattan.')
        self.k = k
        self.metric = metric
        self.measure = distance if metric == 'euclidean' else manhattan

    def fit(self, X, y):
        self.X = [list(row) for row in X]
        self.y = [int(label) for label in y]
        if not 1 <= self.k <= len(self.X):
            raise ValueError('K must be between 1 and the number of training samples.')
        return self

    def predict(self, points):
        return [knn_predict(self.X, self.y, point, self.k, self.measure) for point in points]

    def explain(self, point):
        """The prediction, the votes per class, and the neighbours behind them."""
        nearest = nearest_neighbours(self.X, self.y, point, self.k, self.measure)
        votes = Counter(label for d, label, index in nearest)
        counts = [votes.get(index, 0) for index in range(max(self.y) + 1)]
        return most_voted(votes), counts, [i for d, l, i in nearest], [d for d, l, i in nearest]

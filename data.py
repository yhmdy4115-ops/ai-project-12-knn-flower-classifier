import numpy as np
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split


class Dataset:
    """One dataset, already split into training rows and test rows."""

    def __init__(self, name, features, classes, axes, train, test, y_train, y_test):
        self.name = name
        self.features = features
        self.classes = classes
        self.axes = axes
        self.train = train
        self.test = test
        self.y_train = y_train
        self.y_test = y_test

    def overview(self):
        """All rows together, their labels, the range of each feature and the class counts."""
        rows = np.vstack([self.train, self.test])
        labels = list(self.y_train) + list(self.y_test)
        lowest = rows.min(axis=0)
        highest = rows.max(axis=0)
        counts = [0] * len(self.classes)
        for label in labels:
            counts[int(label)] += 1
        return rows, labels, lowest, highest, counts


def load(name):
    source, axes = {'Iris': (load_iris, (2, 3)), 'Wine': (load_wine, (0, 9))}[name]
    bunch = source()
    x_train, x_test, y_train, y_test = train_test_split(
        bunch.data, bunch.target, test_size=0.30, random_state=42, stratify=bunch.target
    )
    if name == 'Iris':
        classes = tuple(bunch.target_names)
    else:
        classes = ('Class 0', 'Class 1', 'Class 2')
    return Dataset(name, tuple(bunch.feature_names), classes, axes, x_train, x_test, y_train, y_test)


class Normalizer:
    """Subtract the mean and divide by the standard deviation of the training rows."""

    def __init__(self, mean, scale):
        self.mean = mean
        self.scale = scale

    @staticmethod
    def fit(train):
        mean = train.mean(axis=0)
        scale = train.std(axis=0).copy()
        for index in range(len(scale)):
            if scale[index] == 0:
                scale[index] = 1.0
        return Normalizer(mean, scale)

    def transform(self, values):
        return (values - self.mean) / self.scale

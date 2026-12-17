from dataclasses import dataclass
import numpy as np
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split


@dataclass
class Dataset:
    name: str
    features: tuple
    classes: tuple
    axes: tuple
    train: np.ndarray
    test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray


    def overview(self):
        rows = np.concatenate([self.train, self.test])
        labels = np.concatenate([self.y_train, self.y_test])
        return rows, labels, rows.min(axis=0), rows.max(axis=0), np.bincount(labels)


def load(name):
    source, axes = {'Iris': (load_iris, (2, 3)), 'Wine': (load_wine, (0, 9))}[name]
    bunch = source()
    x_train, x_test, y_train, y_test = train_test_split(
        bunch.data, bunch.target, test_size=0.30, random_state=42, stratify=bunch.target
    )
    classes = tuple(bunch.target_names) if name == 'Iris' else ('Class 0', 'Class 1', 'Class 2')
    return Dataset(name, tuple(bunch.feature_names), classes, axes, x_train, x_test, y_train, y_test)


@dataclass
class Normalizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, train):
        scale = train.std(axis=0)
        return cls(train.mean(axis=0), np.where(scale > 0, scale, 1.0))

    def transform(self, values):
        return (values - self.mean) / self.scale

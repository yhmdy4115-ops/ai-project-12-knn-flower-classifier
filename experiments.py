import csv
from functools import lru_cache
from pathlib import Path
import numpy as np
from data import load, Normalizer
from scratch import KNN
from baseline import fit_baseline

CONFIGS = ('Scratch · Euclidean', 'Scratch · Manhattan', 'sklearn · Euclidean')


def accuracy(actual, predicted):
    return float(np.mean(actual == predicted))


def confusion(actual, predicted, classes):
    matrix = np.zeros((classes, classes), dtype=int)
    for a, p in zip(actual, predicted):
        matrix[a, p] += 1
    return matrix


@lru_cache(maxsize=8)
def evaluate(name, selected_k):
    ds = load(name)
    n = len(ds.train)
    ks = sorted(set([1, 3, 5, 7, 9, 11, 13, 15, 25, 41, 61, 81, n, selected_k]))
    ks = [k for k in ks if 1 <= k <= n]
    results = {}
    normalizer = Normalizer.fit(ds.train)
    for scaled in (False, True):
        train = normalizer.transform(ds.train) if scaled else ds.train
        test = normalizer.transform(ds.test) if scaled else ds.test
        for index, label in enumerate(CONFIGS):
            metric = 'manhattan' if index == 1 else 'euclidean'
            curves = []
            for k in ks:
                model = (fit_baseline(train, ds.y_train, k, metric) if index == 2 else
                         KNN(k, metric).fit(train, ds.y_train))
                predicted = model.predict(test)
                curves.append((k, accuracy(ds.y_train, model.predict(train)), accuracy(ds.y_test, predicted)))
                if k == selected_k:
                    matrix = confusion(ds.y_test, predicted, len(ds.classes))
            results[label, scaled] = (curves, matrix)
    return ds, results


def export(name, k, folder='reports'):
    ds, results = evaluate(name, k)
    root = Path(folder) / name.lower()
    root.mkdir(parents=True, exist_ok=True)
    header = ['Method', 'Normalization', 'K', 'Train accuracy', 'Test accuracy']
    for filename, selected_only in (('accuracy_vs_k.csv', False), ('comparison.csv', True)):
        with (root / filename).open('w', newline='', encoding='utf-8-sig') as file:
            out = csv.writer(file)
            out.writerow(header)
            for (label, scaled), (curve, _) in results.items():
                out.writerows((label, scaled, val, tr, te) for val, tr, te in curve if not selected_only or val == k)
    for (label, scaled), (_, matrix) in results.items():
        stem = label.lower().replace(' · ', '-')
        with (root / f'confusion-{stem}-{scaled}.csv').open('w', newline='', encoding='utf-8-sig') as file:
            out = csv.writer(file)
            out.writerow(['Actual / predicted', *ds.classes])
            out.writerows((cls, *row) for cls, row in zip(ds.classes, matrix))
    return root

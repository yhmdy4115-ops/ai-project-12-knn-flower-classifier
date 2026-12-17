import csv
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from data import load
from scratch import KNN
from baseline import fit_baseline

CONFIGS = ('Scratch · Euclidean', 'Scratch · Manhattan', 'sklearn · Euclidean')
_CACHE = {}


def accuracy(actual, predicted):
    """Share of rows whose predicted class is the right one."""
    correct = 0
    for true_label, guess in zip(actual, predicted):
        if true_label == guess:
            correct += 1
    return correct / len(actual)


def confusion(actual, predicted, classes):
    """Count how often each real class was predicted as each class.

    The notebook counts the two-class case as TP, FP, FN, TN; with three
    classes the same counts are kept in a small table instead.
    """
    matrix = [[0] * classes for _ in range(classes)]
    for true_label, guess in zip(actual, predicted):
        matrix[int(true_label)][int(guess)] += 1
    return matrix


def evaluate(name, selected_k):
    """Accuracy curve and confusion matrix for every method, raw and normalized."""
    if (name, selected_k) in _CACHE:
        return _CACHE[name, selected_k]
    ds = load(name)
    n = len(ds.train)
    ks = sorted(set([1, 3, 5, 7, 9, 11, 13, 15, 25, 41, 61, 81, n, selected_k]))
    ks = [k for k in ks if 1 <= k <= n]
    results = {}
    scaler = StandardScaler().fit(ds.train)
    for scaled in (False, True):
        if scaled:
            train = scaler.transform(ds.train)
            test = scaler.transform(ds.test)
        else:
            train = ds.train
            test = ds.test
        for index, label in enumerate(CONFIGS):
            metric = 'manhattan' if index == 1 else 'euclidean'
            curves = []
            matrix = None
            for k in ks:
                if index == 2:
                    model = fit_baseline(train, ds.y_train, k, metric)
                else:
                    model = KNN(k, metric).fit(train, ds.y_train)
                predicted = model.predict(test)
                train_accuracy = accuracy(ds.y_train, model.predict(train))
                test_accuracy = accuracy(ds.y_test, predicted)
                curves.append((k, train_accuracy, test_accuracy))
                if k == selected_k:
                    matrix = confusion(ds.y_test, predicted, len(ds.classes))
            results[label, scaled] = (curves, matrix)
    _CACHE[name, selected_k] = (ds, results)
    return ds, results


def export(name, k, folder='reports'):
    """Write the accuracy tables and the confusion matrices as CSV files."""
    ds, results = evaluate(name, k)
    root = Path(folder) / name.lower()
    root.mkdir(parents=True, exist_ok=True)
    header = ['Method', 'Normalization', 'K', 'Train accuracy', 'Test accuracy']
    for filename, selected_only in (('accuracy_vs_k.csv', False), ('comparison.csv', True)):
        with (root / filename).open('w', newline='', encoding='utf-8-sig') as file:
            out = csv.writer(file)
            out.writerow(header)
            for (label, scaled), (curve, _) in results.items():
                for value, train_accuracy, test_accuracy in curve:
                    if selected_only and value != k:
                        continue
                    out.writerow((label, scaled, value, train_accuracy, test_accuracy))
    for (label, scaled), (_, matrix) in results.items():
        stem = label.lower().replace(' · ', '-')
        with (root / f'confusion-{stem}-{scaled}.csv').open('w', newline='', encoding='utf-8-sig') as file:
            out = csv.writer(file)
            out.writerow(['Actual / predicted', *ds.classes])
            for cls, row in zip(ds.classes, matrix):
                out.writerow((cls, *row))
    return root

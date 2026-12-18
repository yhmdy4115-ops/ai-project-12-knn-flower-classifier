import os
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse
import numpy as np
from sklearn.preprocessing import StandardScaler
from data import load
from scratch import KNN
from experiments import export


def console(ds, k, metric, scaled):
    values = []
    for feature in ds.features:
        while True:
            try:
                typed = input(f'{feature}: ')
            except EOFError:
                print()
                print('No more input.')
                raise SystemExit(1)
            try:
                value = float(typed.replace(',', '.').strip())
                if not np.isfinite(value) or abs(value) > 1e12:
                    raise ValueError
                values.append(value)
                break
            except ValueError:
                print('Enter a finite number.')
    if scaled:
        scaler = StandardScaler().fit(ds.train)
        train = scaler.transform(ds.train)
        point = scaler.transform(np.atleast_2d(values))[0]
    else:
        train = ds.train
        point = np.asarray(values)
    model = KNN(k, metric).fit(train, ds.y_train)
    prediction, votes, indices, distances = model.explain(point)
    print(f'Prediction: {ds.classes[prediction]} | vote share: {votes[prediction]}/{k}')
    for index, distance in zip(indices, distances):
        print(f'  Row {index+1:3} {ds.classes[ds.y_train[index]]:12} distance {distance:.4f}')


def main():
    parser = argparse.ArgumentParser(description='KNN flower classifier and comparison lab')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--console', action='store_true')
    mode.add_argument('--report', action='store_true')
    parser.add_argument('--dataset', choices=('Iris', 'Wine'), default='Iris')
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--metric', choices=('euclidean','manhattan'), default='euclidean')
    parser.add_argument('--normalize', action='store_true')
    args = parser.parse_args()
    ds = load(args.dataset)
    if not 1 <= args.k <= len(ds.train):
        parser.error(f'K must be 1 to {len(ds.train)} for {ds.name}.')
    if args.console:
        console(ds, args.k, args.metric, args.normalize)
    elif args.report:
        print(export(args.dataset, args.k))
    else:
        from gui import App
        App(args.dataset, args.k, args.metric, args.normalize).run()


if __name__ == '__main__':
    main()

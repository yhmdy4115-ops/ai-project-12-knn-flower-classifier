from sklearn.neighbors import KNeighborsClassifier


def fit_baseline(train, labels, k, metric='euclidean'):
    return KNeighborsClassifier(
        n_neighbors=k, metric=metric, weights='uniform', algorithm='brute', n_jobs=1
    ).fit(train, labels)

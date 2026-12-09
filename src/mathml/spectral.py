import numpy as np
from scipy.sparse import csr_matrix


def power_iteration(A, tol=1e-8, max_iter=1000):
    if A.ndim != 2:
        raise ValueError("Matrix must be two-dimensional")
    if A.shape[0] != A.shape[1]:
        raise ValueError("Matrix must be square")
    if A.shape[0] == 0:
        raise ValueError("Matrix must not be empty")
    if tol <= 0:
        raise ValueError("tol must be greater than 0")
    if not isinstance(max_iter, int) or max_iter <= 0:
        raise ValueError("max_iter must be integer and greater than 0")

    n = A.shape[1]
    rng = np.random.default_rng(42)
    x = rng.normal(size=n)
    x = x / np.linalg.norm(x)
    
    for iteration in range(1, max_iter+1):
        y = A @ x
        length = np.linalg.norm(y)
        if length == 0:
            raise ValueError("Cannot normalize a zero vector")
        x_new = y / length

        change = min(np.linalg.norm(x_new + x), np.linalg.norm(x_new - x))

        if change < tol:
            eigenvalue = x_new @ (A @ x_new)
            return eigenvalue, x_new, iteration 
        
        x = x_new

    raise RuntimeError(f"Power iteration did not converge in {max_iter} iterations")


def pagerank(A, alpha=0.85, tol=1e-10, max_iter=1000): 
    n = A.shape[0]
    out_degree = np.asarray(A.sum(axis=1)).ravel()
    dangling = out_degree == 0

    ranks = np.full(n, 1 / n)
    history = []

    for iteration in range(1, max_iter+1):
        dangling_mass = ranks[dangling].sum()
        base = ((1 - alpha) + alpha * dangling_mass) / n
        share = np.zeros_like(ranks)
        share[~dangling] = alpha * ranks[~dangling] / out_degree[~dangling]
        ranks_new = A.T @ share + base
        change = np.abs(ranks_new - ranks).sum()
        history.append(change)

        if change < tol:
            return ranks_new, history

        ranks = ranks_new

    raise RuntimeError(f"PageRank did not converge in {max_iter} iterations")


def pca_svd(X, k):
    """Вернуть k главных направлений, проекции и доли объяснённой дисперсии."""
    X = np.asarray(X, dtype=float)

    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("X must be a matrix with at least two rows")
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= min(X.shape):
        raise ValueError("k must be an integer between 1 and min(X.shape)")

    X_centered = X - X.mean(axis=0)
    _, s, Vt = np.linalg.svd(X_centered, full_matrices=False)

    components = Vt[:k]
    scores = X_centered @ components.T

    squared = s ** 2
    total = squared.sum()
    if total == 0:
        raise ValueError("All samples are identical: explained variance ratio is undefined")

    explained_variance_ratio = squared[:k] / total
    return components, scores, explained_variance_ratio

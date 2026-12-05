import numpy as np


def lstsq_normal(X, y):
    A = X.T @ X
    b = X.T @ y
    return np.linalg.solve(A, b)

def lstsq_qr(X, y):
    Q, R = np.linalg.qr(X)
    b = Q.T @ y
    return np.linalg.solve(R, b)

def lstsq_svd(X, y):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    tol = np.finfo(s.dtype).eps * max(X.shape) * s[0]
    b = U.T @ y
    mask = s > tol
    z = np.zeros_like(s)
    z[mask] = b[mask] / s[mask]
    return Vt.T @ z


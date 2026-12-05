import numpy as np
import pytest

from mathml.lstsq import lstsq_normal, lstsq_qr, lstsq_svd


@pytest.mark.parametrize("solver", [lstsq_normal, lstsq_qr, lstsq_svd])
def test_lstsq(solver):
    x = np.linspace(0, 1, 20) 
    X = np.stack(arrays=[np.ones_like(x), x, x ** 2, x ** 3], axis=1)
    w_true = np.array([1, 2, -1, 3])
    y = X @ w_true
    y[0] += 0.1

    actual = solver(X, y)
    expected = np.linalg.lstsq(X, y, rcond=None)[0]

    assert np.allclose(actual, expected)

import networkx as nx
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA

from mathml.spectral import pagerank, pca_svd, power_iteration


# Степенной метод

@pytest.mark.parametrize("sign", [1, -1], ids=["positive", "negative"])
def test_power_iteration_matches_numpy(sign):
    # Ведущий собственный вектор не совпадает с координатной осью.
    A = sign * np.array([[4.0, 1.0],
                         [1.0, 2.0]])

    eigenvalue, eigenvector, iterations = power_iteration(
        A, tol=1e-10, max_iter=1000
    )

    values, vectors = np.linalg.eigh(A)
    idx = np.argmax(np.abs(values))

    assert eigenvalue == pytest.approx(values[idx], abs=1e-8)
    assert np.linalg.norm(eigenvector) == pytest.approx(1.0)
    # v и -v задают одно и то же собственное направление.
    assert abs(eigenvector @ vectors[:, idx]) == pytest.approx(1.0, abs=1e-8)
    assert np.linalg.norm(A @ eigenvector - eigenvalue * eigenvector) < 1e-8
    assert 1 <= iterations <= 1000


def test_power_iteration_rejects_non_square_matrix():
    with pytest.raises(ValueError):
        power_iteration(np.ones((3, 2)))


def test_power_iteration_reports_nonconvergence():
    # Поворот на 90°: очередной вектор перпендикулярен предыдущему.
    A = np.array([[0.0, -1.0],
                  [1.0,  0.0]])

    with pytest.raises(RuntimeError):
        power_iteration(A, tol=1e-10, max_iter=10)


# PageRank

@pytest.mark.parametrize("alpha", [0.50, 0.85, 0.95])
def test_pagerank_matches_networkx(alpha):
    # Вершина 3 получает голоса, но сама не голосует.
    # Вершина 4 изолирована: она тоже должна получить рейтинг.
    edges = [(0, 1), (0, 2), (1, 2), (2, 0), (2, 3)]
    n = 5
    rows, cols = zip(*edges)
    A = csr_matrix((np.ones(len(edges)), (rows, cols)), shape=(n, n))

    tol = 1e-12
    ranks, history = pagerank(A, alpha=alpha, tol=tol, max_iter=1000)

    graph = nx.DiGraph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    # NetworkX останавливается при изменении меньше n * tol.
    reference = nx.pagerank(graph, alpha=alpha, tol=tol / n, max_iter=1000)
    expected = np.array([reference[i] for i in range(n)])

    np.testing.assert_allclose(ranks, expected, rtol=0, atol=1e-10)
    assert ranks.sum() == pytest.approx(1.0)
    assert np.all(ranks > 0)
    assert 0 <= history[-1] < tol


def test_pagerank_without_edges_is_uniform():
    # Если никто не голосует, все вершины равноправны.
    A = csr_matrix((4, 4), dtype=float)

    ranks, _ = pagerank(A)

    np.testing.assert_allclose(ranks, [0.25, 0.25, 0.25, 0.25])


# PCA через SVD

@pytest.mark.parametrize("k", [1, 2, 3])
def test_pca_svd_matches_sklearn(k):
    # Разные средние у столбцов позволяют обнаружить пропуск центрирования.
    X = np.array([
        [10.0, 100.0, -4.0],
        [12.0, 101.0, -1.0],
        [ 9.0, 105.0, -3.0],
        [15.0,  98.0, -2.0],
        [11.0, 102.0,  1.0],
        [14.0, 104.0, -5.0],
    ])

    components, scores, ratios = pca_svd(X, k)

    reference = PCA(n_components=k, svd_solver="full")
    expected_scores = reference.fit_transform(X)

    assert components.shape == (k, X.shape[1])
    assert scores.shape == (X.shape[0], k)
    np.testing.assert_allclose(ratios, reference.explained_variance_ratio_,
                               rtol=1e-9, atol=1e-10)

    # Выбираем знак отдельно для каждой оси. Тот же знак нужен её проекциям.
    dots = np.sum(components * reference.components_, axis=1)
    signs = np.where(dots < 0, -1.0, 1.0)

    np.testing.assert_allclose(components * signs[:, None],
                               reference.components_, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(scores * signs, expected_scores,
                               rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("k", [0, 4])
def test_pca_svd_rejects_invalid_k(k):
    X = np.eye(3)

    with pytest.raises(ValueError):
        pca_svd(X, k)
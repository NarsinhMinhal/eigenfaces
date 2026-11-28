import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from math_engine.eigenfaces import *
from ds.knn import k_nearest, predict


def toy(n=30, d=40, seed=1):
    r = np.random.default_rng(seed)
    return r.standard_normal((n, 5)) @ r.standard_normal((5, d)) + 0.01 * r.standard_normal((n, d))


def test_mean_normal():
    X = toy(); assert np.allclose(mean_face(X), X.mean(0))
def test_mean_edge_single_row():
    X = np.arange(4.).reshape(1, 4); assert np.allclose(mean_face(X), X[0])
def test_centered_mean_zero():
    X = toy(); assert np.allclose(center(X, mean_face(X)).mean(0), 0)

def test_power_normal():
    lam, v = power_iteration(np.diag([5., 2., 1.])); assert np.isclose(lam, 5)
def test_power_edge_zero_matrix():
    lam, v = power_iteration(np.zeros((3, 3))); assert lam == 0
def test_power_vs_library():
    L = gram_covariance(center(toy(), mean_face(toy())))
    lam, _ = power_iteration(L, iters=5000); assert np.isclose(lam, np.linalg.eigvalsh(L).max(), rtol=1e-6)

def test_topk_vs_eigh():
    L = gram_covariance(center(toy(), mean_face(toy())))
    a, _ = top_k_eigen(L, 3, iters=5000); b, _ = top_k_eigh(L, 3)
    assert np.allclose(a, b, rtol=1e-4)
def test_topk_orthogonal():
    L = gram_covariance(center(toy(), mean_face(toy())))
    _, V = top_k_eigen(L, 3, iters=5000); assert np.allclose(V.T @ V, np.eye(3), atol=1e-4)
def test_topk_k1_edge():
    a, V = top_k_eigen(np.diag([3., 1.]), 1); assert np.isclose(a[0], 3)

def test_eigenfaces_orthonormal():
    _, W, _ = fit_eigenfaces(toy(), 4); assert np.allclose(W.T @ W, np.eye(4), atol=1e-8)
def test_gram_trick_matches_full_covariance():
    X = toy(); w, _ = np.linalg.eigh(covariance(center(X, mean_face(X))))
    _, _, vals = fit_eigenfaces(X, 5); assert np.allclose(vals, np.sort(w)[::-1][:5])
def test_reconstruction_error_decreases():
    X = toy(); mu, W, _ = fit_eigenfaces(X, 10)
    e = [np.linalg.norm(X[0] - reconstruct(project(X[0], mu, W), mu, W, k)) for k in (1, 3, 5, 10)]
    assert all(e[i] >= e[i + 1] - 1e-9 for i in range(3))
def test_full_rank_reconstruction():
    X = toy(); mu, W, _ = fit_eigenfaces(X, 5)
    assert np.linalg.norm(X[0] - reconstruct(project(X[0], mu, W), mu, W)) < 0.5
def test_power_matches_eigh_subspace():
    X = toy(); _, Wa, _ = fit_eigenfaces(X, 3, "eigh"); _, Wb, _ = fit_eigenfaces(X, 3, "power")
    assert np.allclose(np.abs(np.sum(Wa * Wb, 0)), 1, atol=1e-3)

def test_knn_normal():
    bank = np.array([[0, 0], [1, 1], [5, 5.]]); assert k_nearest(np.array([0.9, 1]), bank, 1)[0][1] == 1
def test_knn_edge_k_larger_than_n():
    assert len(k_nearest(np.zeros(2), np.array([[0, 0], [1, 1.]]), 5)) == 2
def test_knn_vs_sklearn():
    from sklearn.neighbors import KNeighborsClassifier
    r = np.random.default_rng(0); Xb = r.standard_normal((40, 6)); yb = r.integers(0, 4, 40); q = r.standard_normal((10, 6))
    sk = KNeighborsClassifier(1).fit(Xb, yb).predict(q)
    assert [predict(x, Xb, list(yb), 1)[0] for x in q] == list(sk)

def test_db_roundtrip(tmp_path):
    from db import store
    con = store.connect(str(tmp_path / "t.db")); r = np.random.default_rng(0)
    store.load_faces(con, r.random((12, 64, 64)), np.repeat([0, 1, 2], 4), 1)
    _, Xtr, _ = store.get_split(con, "train"); _, Xte, _ = store.get_split(con, "test")
    assert Xtr.shape == (9, 4096) and Xte.shape == (3, 4096)

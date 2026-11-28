"""From-scratch linear algebra for eigenfaces (numpy used for array storage only)."""
import numpy as np


def mean_face(X):
    """X: (n, d) rows are flattened images. Returns (d,) average face."""
    return X.sum(axis=0) / X.shape[0]


def center(X, mu):
    return X - mu


def covariance(Xc):
    """Full d x d covariance (use only for small d / tests)."""
    return (Xc.T @ Xc) / (Xc.shape[0] - 1)


def gram_covariance(Xc):
    """Small n x n matrix L = Xc Xc^T/(n-1). Same nonzero eigenvalues as the
    d x d covariance; eigenvectors map back via v = Xc^T u (Turk-Pentland trick)."""
    return (Xc @ Xc.T) / (Xc.shape[0] - 1)


def power_iteration(A, iters=1000, tol=1e-10, seed=0):
    """Dominant eigenpair of a symmetric matrix."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(A.shape[0])
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(iters):
        w = A @ v
        nw = np.linalg.norm(w)
        if nw == 0:
            return 0.0, v
        w /= nw
        new_lam = w @ (A @ w)
        done = abs(new_lam - lam) < tol * max(1.0, abs(new_lam))
        v, lam = w, new_lam
        if done:
            break
    return lam, v


def top_k_eigen(A, k, **kw):
    """Top-k eigenpairs of symmetric PSD A by power iteration + deflation
    A <- A - lambda v v^T."""
    A = A.copy()
    vals, vecs = [], []
    for _ in range(k):
        lam, v = power_iteration(A, **kw)
        vals.append(lam)
        vecs.append(v)
        A -= lam * np.outer(v, v)
    return np.array(vals), np.array(vecs).T  # (k,), (n,k)


def top_k_eigh(A, k):
    """Library route (numpy eigh) for speed and for validation."""
    w, V = np.linalg.eigh(A)
    idx = np.argsort(w)[::-1][:k]
    return w[idx], V[:, idx]


def fit_eigenfaces(X, k, method="eigh"):
    """Returns mu, eigenfaces W (d,k) orthonormal columns, eigenvalues (k,).
    method: 'eigh' (library) or 'power' (from scratch)."""
    mu = mean_face(X)
    Xc = center(X, mu)
    L = gram_covariance(Xc)
    vals, U = top_k_eigh(L, k) if method == "eigh" else top_k_eigen(L, k, iters=3000)
    W = Xc.T @ U                          # map back to pixel space
    W /= np.linalg.norm(W, axis=0)        # orthonormalise columns
    return mu, W, vals


def project(x, mu, W):
    """Coordinates of face(s) along eigenfaces: plain dot products."""
    return (x - mu) @ W


def reconstruct(coords, mu, W, k=None):
    """Rebuild a face from the first k coordinates."""
    k = W.shape[1] if k is None else k
    return mu + coords[..., :k] @ W[:, :k].T

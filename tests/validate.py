"""Compare from-scratch results with numpy/sklearn. Run: python tests/validate.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.decomposition import PCA
from math_engine.eigenfaces import *

r = np.random.default_rng(1)
X = r.standard_normal((40, 8)) @ r.standard_normal((8, 100)) + 0.05 * r.standard_normal((40, 100))
mu, Wp, vp = fit_eigenfaces(X, 5, "power")
_, We, ve = fit_eigenfaces(X, 5, "eigh")
pca = PCA(5).fit(X)
print("| Check | From scratch | Library | Max abs difference |")
print("|---|---|---|---|")
print(f"| Mean face | mean_face | numpy mean | {np.abs(mean_face(X)-X.mean(0)).max():.2e} |")
print(f"| Top-5 eigenvalues (power iteration) | {np.round(vp,3)} | numpy eigh | {np.abs(vp-ve).max():.2e} |")
print(f"| Top-5 eigenvalues vs sklearn PCA | {np.round(ve,3)} | PCA.explained_variance_ | {np.abs(ve-pca.explained_variance_).max():.2e} |")
cos = np.abs(np.sum(Wp * pca.components_.T, 0))
print(f"| Eigenface directions (abs cosine with PCA) | {np.round(cos,6)} | 1.0 | {np.abs(1-cos).max():.2e} |")
print(f"| Orthonormality W^T W = I | power iteration | identity | {np.abs(Wp.T@Wp-np.eye(5)).max():.2e} |")

| Check | From scratch | Library | Max abs difference |
|---|---|---|---|
| Mean face | mean_face | numpy mean | 0.00e+00 |
| Top-5 eigenvalues (power iteration) | [164.631 115.512  92.849  85.965  69.41 ] | numpy eigh | 4.24e-08 |
| Top-5 eigenvalues vs sklearn PCA | [164.631 115.512  92.849  85.965  69.41 ] | PCA.explained_variance_ | 1.71e-13 |
| Eigenface directions (abs cosine with PCA) | [1. 1. 1. 1. 1.] | 1.0 | 4.83e-09 |
| Orthonormality W^T W = I | power iteration | identity | 1.50e-05 |

# Project 7: Face Recognition with Eigenfaces

## Problem statement
A 64x64 face photo is a point in a 4,096-dimensional space, but faces share many features, so they fill a small
corner of it. Turk and Pentland (1991) showed that the main directions of variation (eigenvectors of the
covariance matrix) describe and recognise faces with far fewer numbers. This project builds that system on the
Olivetti faces (40 people x 10 images): mean face, centering, covariance, top-k eigenfaces, projection,
nearest-neighbour recognition, with a Streamlit app, SQLite database and heap-based k-NN.

## Setup
```
pip install -r requirements.txt
python -m pytest tests            # 18 tests (normal, edge, library comparison)
python tests/validate.py          # from-scratch vs numpy / sklearn table
streamlit run app/app.py          # first run downloads Olivetti through scikit-learn
```

## Screenshots
Eigen solver = numpy eigh:

![numpy eigh](docs/screenshots/app_numpy_eigh.png)

Eigen solver = power iteration with deflation (from scratch), same accuracy curve:

![power iteration](docs/screenshots/app_power_iteration.png)

## Repository structure (handbook C3)
| Folder | Contents |
|---|---|
| `math_engine/` | `eigenfaces.py` mean, centering, covariance, power iteration + deflation, projection, reconstruction; `pipeline.py` train, project, classify, log |
| `db/` | `schema.sql`, `sample_data.sql`, `queries.sql`, `store.py` (SQLite: persons, face_images, feature_vectors, predictions) |
| `ds/` | `knn.py` k-nearest neighbour with a bounded max-heap, sorted top matches |
| `app/` | `app.py` Streamlit UI |
| `tests/` | `test_eigenfaces.py`, `validate.py`, `validation_results.md` |
| `docs/` | screenshots used in this README |

The final report (PDF) is submitted separately.

## Required outputs
- Top eigenfaces: section 1 of the app
- Reconstruction from 5, 20 and 50 components: section 2
- Accuracy against k: section 3 (computed from the `predictions` table)
- Recognise a face: section 4

## Math in one paragraph
Flatten each image to a vector, subtract the mean face, and find the directions of largest variance: the
eigenvectors of the covariance matrix. We use the small n x n matrix A A^T (same non-zero eigenvalues; eigenvector
v = A^T u). Eigenvectors of a symmetric matrix are orthogonal, so a face's coordinates are plain dot products and
reconstruction is the orthogonal projection onto the eigenface subspace. Recognition is the nearest stored face in
k-dimensional coordinate space. Power iteration with deflation (from scratch) is validated against numpy `eigh` and sklearn PCA.

## Declaration
AI tools helped draft the code, tests and report. The team reviewed the code and can explain it. numpy.linalg, scipy
and sklearn are used only for validation (and sklearn to download the dataset).

## Team
[Name 1] Math Lead · [Name 2] Data Lead · [Name 3] Systems Lead · [Name 4] Documentation and QA Lead

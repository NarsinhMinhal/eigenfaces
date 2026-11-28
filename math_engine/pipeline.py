from math_engine.eigenfaces import fit_eigenfaces, project
from ds.knn import predict
from db import store


def load_olivetti():
    from sklearn.datasets import fetch_olivetti_faces
    d = fetch_olivetti_faces()
    return d.images, d.target


def evaluate(con, ks=(1, 2, 5, 10, 20, 30, 40, 50, 80, 100), method="eigh", knn=1):
    """Fit on train, project everything, classify test faces for each k, log to DB."""
    tr_ids, Xtr, ytr = store.get_split(con, "train")
    te_ids, Xte, yte = store.get_split(con, "test")
    kmax = min(max(ks), Xtr.shape[0] - 1)
    mu, W, vals = fit_eigenfaces(Xtr, kmax, method)
    Ctr, Cte = project(Xtr, mu, W), project(Xte, mu, W)
    store.save_features(con, tr_ids, Ctr, kmax)
    store.save_features(con, te_ids, Cte, kmax)
    con.execute("DELETE FROM predictions")
    accs = {}
    for k in [k for k in ks if k <= kmax]:
        ok = 0
        for iid, c, y in zip(te_ids, Cte, yte):
            pred, nn = predict(c[:k], Ctr[:, :k], ytr, knn)
            store.save_prediction(con, iid, k, pred, nn[0][0], pred == y)
            ok += pred == y
        accs[k] = ok / len(yte)
    con.commit()
    return mu, W, vals, accs
